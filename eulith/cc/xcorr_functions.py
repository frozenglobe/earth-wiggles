import time, os, h5py
import numpy as np
import pandas as pd
from scipy.signal import windows
from scipy.signal import butter, filtfilt, detrend, correlate, fftconvolve
from obspy import read, Stream

"""
Python implementation of the EQCC routines originally developed by Thomas Meier
Meier et al. (2004), GJI, 156, 45-58
Adapted from the original MATLAB scripts (e.g., pvtas.m, pvts62a.m) 
"""

wrap_phase = lambda phi: (phi + np.pi) % (2 * np.pi) - np.pi

CORRUPT_MARKERS = (
    "bad object header version number",
    "truncated file",
    "unable to synchronously open file",
)

def open_h5_safe(path:str, mode:str="a"):
    try:
        return h5py.File(path, mode)
    except OSError as e:
        msg = str(e).lower()
        if any(marker in msg for marker in CORRUPT_MARKERS) and os.path.exists(path):
            print(f"Removing corrupted HDF5 file: {path} ({e})")
            os.remove(path)
            return h5py.File(path, mode)
        raise

def generate_paev_path(master_dir:str,
                       pair:str,
                       wt:str='Ra') -> str:
    """
    >>> master_dir = "/space/jhyl3/prod/cc/pairs_z10/"
    """
    master_dir = master_dir.rstrip('/')
    out = f"{master_dir}/{pair.split('_')[0]}/{pair}/{pair}.{wt}.lst"
    return out

def read_pair_evs(pair_evs_path:str,
                  output_full:bool=False) -> tuple[pd.DataFrame, float]:
    header_names = ['s1', 'nw1', 's2', 'nw2', 
                    'evid', 
                    's1_s2', 's2_s1', 's1_s2_dist', 
                    's1_ev', 's2_ev', 's1_ev_dist', 's2_ev_dist', 
                    's1_lat', 's1_lon', 
                    's2_lat', 's2_lon', 
                    'ev_lat', 'ev_lon', 
                    'direction', 'cmp', 'path1', 'path2']
    full = pd.read_csv(pair_evs_path, sep='\s+', header=None, names=header_names)
    intrstn_dist_km = full['s1_s2_dist'].iloc[0] * np.pi / 180 * 6371 # convert degrees to km
    epidist_km = full['s1_ev_dist'].iloc[0] * np.pi / 180 * 6371 # convert degrees to km
    condensed = full[['evid', 'direction', 'path1', 'path2']]
    if output_full: return full
    else: return condensed, intrstn_dist_km, epidist_km

def butter3(lcp:float=800., 
            hcp:float=4., 
            dt:float=1.) -> tuple:
    """
    Returns the coefficients of a 3rd order Butterworth bandpass filter
    given the low and high corner periods (lcp, hcp) and the sampling interval (dt).
    Uses scipy.signal.butter
    """
    f_ny = 1/(2*dt) # Nyquist frequency
    b, a = butter(3, [f/f_ny for f in [1/lcp, 1/hcp]], btype='bandpass')
    return (b, a)

def _preprocess_trace(tr:np.ndarray, butter_filt:tuple) -> np.ndarray:
    """
    scipy routines - demean, bandpass filter, detrend
    
    :type tr: np.ndarray
    :param tr: input trace to be preprocessed; usually call Trace.data
    :type butter_filt: tuple
    :param butter_filt: tuple of (b, a) coefficients for the bandpass; generate using butter3()
    """
    tr -= np.mean(tr)
    tr = filtfilt(*butter_filt, tr)
    tr = detrend(tr, type='linear')
    return tr

def _preprocess_traces(st: Stream,
                       butter_filt:tuple,
                       dt:float=1.,
                       b_new:float=-120.) -> tuple[list, int, float]:
    """
    pass in a Stream of (two) traces. resample to dt. trim traces to common 
    start time and end time (determined by the shortest trace) and filter & 
    detrend using _preprocess_trace(). outputs a list of processed traces, the 
    trace length, and common start time (b_new; relative to event origin time)

    :type st: obspy.Stream
    :param st: input Stream of traces
    :type butter_filt: tuple
    :param butter_filt: tuple of (b, a) coefficients for the bandpass; generate using butter3()
    :type dt: float
    :param dt: sampling interval
    :type b_new: float
    :param b_new: common start time (relative to event origin time)

    :raise ValueError: if processed traces have length < 1

    :return tr_data: list of processed traces (np.ndarray)
    :return tr_len: length of the processed traces (all traces are the same length)
    :return b_new: common start time of the processed traces (relative to event origin time)
    """
    tr_data = []
    b_new = np.max([*[tr.stats.sac.b for tr in st], b_new])
    for tr in st:
        if tr.stats.delta not in [int(dt), float(dt)]: tr.resample(dt)
        b_loc = tr.stats.sac.b
        tr_data.append(tr.data[int((b_new - b_loc)/dt):])
    tr_len = min([len(tr) for tr in tr_data])
    tr_data = [tr[:tr_len] for tr in tr_data]
    tr_data = [_preprocess_trace(tr=tr, butter_filt=butter_filt) for tr in tr_data]

    if tr_len < 1: raise ValueError(f"Processed traces have length < 1.")

    return tr_data, tr_len, b_new

def preprocess_traces(path1:str, path2:str, 
                      dt:float=1., 
                      b_new:float=-120.) -> tuple[list, int, float, float]:
    """
    wrapper for _process_traces(). Reads in two SAC files and returns the 
    processed traces. 

    :type path1: str
    :param path1: path to first SAC file
    :type path2: str
    :param path2: path to second SAC file
    :type dt: float
    :param dt: sampling interval
    :type b_new: float
    :param b_new: common start time (relative to event origin time)
    """
    st = read(path1) + read(path2)
    butter_filt = butter3(dt=dt)
    trs, npts, b = _preprocess_traces(st, butter_filt, dt=dt, b_new=b_new)
    return trs, npts, b, dt

def calculate_maxlag(npts:int, 
                     intrstn_dist_km:float, 
                     maxlag_ref:list[float], 
                     maxlag_ref_idkm:list[float],
                     maxlag_min:int=500) -> int:
    """
    Calculate the maximum lag for cross-correlation based on the distance between the stations and reference values.

    :param npts: number of points in the traces
    :type npts: int
    :param intrstn_dist_km: distance between the stations in kilometers
    :type intrstn_dist_km: float
    :param maxlag_ref: reference maximum lag values
    :type maxlag_ref: list[float]
    :param maxlag_ref_idkm: reference distances in kilometers
    :type maxlag_ref_idkm: list[float]
    :param maxlag_min: minimum allowed maximum lag
    :type maxlag_min: int
    :return: calculated maximum lag
    :rtype: int
    """

    maxlag_calc = lambda id_km: round((maxlag_ref[1] - maxlag_ref[0]) / (maxlag_ref_idkm[1] - maxlag_ref_idkm[0]) * (id_km - maxlag_ref_idkm[0]) + maxlag_ref[0])
    maxlag = maxlag_calc(intrstn_dist_km)
    maxlag = np.ceil(np.max([maxlag, maxlag_min]))
    maxlag = int(np.min([maxlag, npts-1]))

    return maxlag

def xc_hann(trs:list|tuple, 
            npts:int,
            maxlag:int,
            dt:float=1.) -> tuple[np.ndarray, int, float, np.ndarray]:
    """
    Cross-correlate two traces and apply a Hann window; scipy routines

    :type trs: list | tuple
    :param trs: list or tuple of two traces to be cross-correlated
    :type npts: int
    :param npts: number of points in the traces
    :type dt: float
    :param dt: sampling interval in seconds
    :type maxlag: int
    :param maxlag: maximum lag for the cross-correlation

    :return xc: CCF
    :return nxc: number of points
    :return zl_ts: time of zero lag
    """
    tr1, tr2 = trs
    # perform the cross correlation and truncate to desired lag range
    xc = correlate(tr2, tr1)
    zl_pos = npts - 1 # position of zero lag
    start_idx = zl_pos - maxlag
    end_idx = zl_pos + maxlag + 1
    xc = xc[start_idx:end_idx]
    xc -= np.mean(xc) # remove mean
    nxc = len(xc) # length of CCF
    zl_ts = maxlag * dt # time of zero lag in seconds

    # xcorr temporal hann windowing - pre-frequency filter
    hw_n = int(np.min([maxlag/4, 300/dt]))
    xc[:hw_n] *= windows.hann(2*hw_n)[:hw_n]
    xc[-hw_n:] *= windows.hann(2*hw_n)[-hw_n:]

    return xc, nxc, zl_ts

def generate_xcf(nxc:int, dt:float, fmax:float, nfmax:int):
    """
    Generate the frequency list to sample the CCF. Returns the frequency spacing for the CCF/FFT

    :type nxc: int
    :param nxc: number of points in (length of) the cross-correlation function
    :type dt: float
    :param dt: sampling interval in seconds
    :type fmax: float
    :param fmax: maximum frequency to consider in Hz
    :type nfmax: int
    :param nfmax: maximum number of frequencies to consider
    """
    df = 1 / (nxc * dt)
    fmax = np.min([fmax, df*(nxc/2 + 1)])

    dfmft = int(np.ceil(fmax/df/nfmax))
    nf = int(fmax/df/dfmft)
    f_list = np.arange(1,nf+1) * df * dfmft

    return f_list, nf, dfmft

def generate_pvref(f_list:np.ndarray,
                   pvref_read:np.ndarray):
    """
    output `reference` into `ev_xcorr()` in `xcorr_routines.py`; 
    output `bounds` into `calculate_idx_fw()`
    
    Usage: 
    >>> mineos_outpath = "/space/jhyl3/script_tests/cc/mineos/test/pv_AK135_50"
    # Generate a reference curve using MINEOS 

    :type mineos_outpath: str
    :param mineos_outpath: path to the output file from Mineos (AK135 model)
    :type f_list: np.ndarray
    :param f_list: array of frequencies for which to generate the reference bounds
    
    :return reference: list (np.ndarray) of reference phase velocities corresponding to f_list
    :return bounds: shape `(2, len(f_list))` array of lower and upper bounds for the reference phase velocities
    """
    pvfreq = 1.0 / pvref_read[::-1, 0]
    pvref = pvref_read[::-1, 1] / 1000.0

    buffer = 0.5  # km/s
    offsets = np.array([-buffer, 0.0, buffer])[:, None]  # lower, ref, upper

    left_mask = f_list < pvfreq[0]
    right_mask = f_list > pvfreq[-1]
    mid_mask = ~(left_mask | right_mask)

    f_mid = f_list[mid_mask]
    pv_mid = np.interp(f_mid, pvfreq, pvref)

    curves = np.empty((3, f_list.size), dtype=float)
    curves[:, mid_mask] = pv_mid + offsets

    if np.any(right_mask):
        grad_r = (pv_mid[-1] - pv_mid[-2]) / (f_mid[-1] - f_mid[-2])
        mod_r = np.array([0.6, 1.0, 1.4])[:, None]
        curves[:, right_mask] = (
            grad_r * mod_r * (f_list[right_mask] - f_mid[-1]) + pv_mid[-1] + offsets
        )

    if np.any(left_mask):
        log_f_l = np.log10(f_mid[:2])
        grad_l = (pv_mid[1] - pv_mid[0]) / (log_f_l[1] - log_f_l[0])
        mod_l = np.array([0.4, 1.0, 1.2])[:, None]
        curves[:, left_mask] = (
            grad_l * mod_l * (np.log10(f_list[left_mask]) - log_f_l[0]) + pv_mid[0] + offsets
        )

    reference = curves[1]
    bounds = curves[[0, 2]]
    return reference, bounds

def calculate_idx_fw(bounds:tuple|np.ndarray,
                     zl_ts:float, 
                     dt:float, 
                     intrstn_dist_km:float, 
                     nxc:int) -> tuple[np.ndarray, np.ndarray]:
    """
    calculate the index of the filter window for the CCF; 
    we only consider positive time lags because of causality;
    fixed or sliding window depending on the bounds input;
    output into `max_in_window()`; 
    mod short for modification; 
    type tracking. 

    Usage:
    >>> bounds:tuple = (1.5, 99999.) # lower and upper bounds for the velocity in km/s
    >>> bounds:np.ndarray = generate_pvref(f_list, mineos_outpath)[1] # use computed reference bounds
    
    :param bounds: either a tuple of (lower_bound, upper_bound) or a 2D array of reference bounds;
        the latter output from `generate_pvref()`
    :type bounds: tuple[float, float] | np.ndarray
    :param zl_ts: time of zero lag in seconds
    :type zl_ts: float
    :param dt: sampling interval in seconds
    :type dt: float
    :param intrstn_dist_km: interstation distance in km
    :type intrstn_dist_km: float
    :param nxc: number of points in the CCF
    :type nxc: int

    :return idx_fw: tuple of two arrays, each containing the start and end indices of the filter window
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    idx_fw_0:int = int(np.floor(zl_ts/dt))
    mod_1:np.int64|np.ndarray = np.floor(intrstn_dist_km / bounds[1] / dt).astype(int)
    mod_2:np.int64|np.ndarray = np.ceil(intrstn_dist_km / bounds[0] / dt).astype(int)
    idx_fw_1:np.ndarray = np.broadcast_to(idx_fw_0 + mod_1, nxc)
    idx_fw_2:np.ndarray = np.broadcast_to(np.minimum((idx_fw_0 + mod_2), nxc), nxc)
        # minimum so xcorr length not exceeded
    return (idx_fw_1, idx_fw_2)

def max_in_window(xc_conv_grid:np.ndarray,
                  idx_fw_lists:tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """
    find the centering time lag index by finding the xcorr maximum within a window defined by `idx_fw_lists`.


    :param xc_conv_grid: 2D array of convolved CCFs for each frequency in f_list. 
        size is `(len(f_list), nxc)`. output from `xc_mft()`
    :type xc_conv_grid: np.ndarray
    :param idx_fw_lists: tuple of two arrays, each containing the start and end indices. 
        output from `calculate_idx_fw()`
    :type idx_fw_lists: tuple[np.ndarray, np.ndarray]
    :return: list of indices of the maximum cross-correlation for each frequency
    :rtype: np.ndarray
    """
    idx_fw_1, idx_fw_2 = idx_fw_lists
    cols = np.arange(xc_conv_grid.shape[1])
    mask = (cols >= idx_fw_1) & (cols < idx_fw_2)
    masked_abs = np.where(mask, np.abs(xc_conv_grid), -np.inf)
    idx_xc_max = np.argmax(masked_abs, axis=1)
    return idx_xc_max

def xc_mft(f_list:np.ndarray, 
           xc:np.ndarray, 
           nxc:int, 
           dt:float, 
           gamma:float) -> tuple[np.ndarray, np.ndarray]:
    """
    Perform the multiple filter technique (MFT) on the CCF.
    Feed output into `idx_xc_max()`, `xc_extract()`

    :type f_list: np.ndarray
    :param f_list: array of frequencies for which to perform the MFT
    :type xc: np.ndarray
    :param xc: cross-correlation function (CCF)
    :type nxc: int
    :param nxc: number of points in the CCF
    :type dt: float
    :param dt: sampling interval in seconds
    :type gamma: float
    :param gamma: parameter for the Gaussian filter in the MFT
    :return omega_col: array of angular frequencies corresponding to f_list
    :rtype: np.ndarray
    :return xc_conv_grid: 2D array of convolved CCFs for each frequency in f_list. size is `(len(f_list), nxc)`
    :rtype: np.ndarray
    """
    # mft_start = time.process_time_ns()
    
    f_col = f_list[:, None]
    # each row is now a frequency
    omega_col = 2 * np.pi * f_col
    alpha_col = gamma**2 * omega_col
    emin = 7
    t0_col = np.sqrt(emin * np.log(10) * 4 * alpha_col) / omega_col
    it0_col = (t0_col / dt / 2).astype(int) * 2 # ensures that the number of points in the filter is odd
    nfil_col = it0_col * 2 - 1 # length of filter
    tfil_grid = dt * (np.arange(1, nfil_col.max() + 1) - it0_col)
    yfil_grid = 0.5 * omega_col / np.sqrt(np.pi * alpha_col) * np.exp(-(omega_col * tfil_grid)**2 / (4*alpha_col))
    yfil_grid *= np.cos(omega_col * tfil_grid)

    col_indices = np.arange(nfil_col.max())[None, :]
    mask = col_indices < nfil_col
    yfil_grid = np.where(mask, yfil_grid, 0.0)

    xc_grid = np.broadcast_to(xc, (len(f_list), nxc))
    xc_conv_full = fftconvolve(xc_grid, yfil_grid, mode='full', axes=1)

    row_indices = np.arange(len(f_list))[:, None]
    col_slice_indices = it0_col + np.arange(nxc)[None, :]
    xc_conv_grid = xc_conv_full[row_indices, col_slice_indices]
    xc_conv_grid -= np.mean(xc_conv_grid, axis=1, keepdims=True)

    # print(f"mft cpu time: {(time.process_time_ns() - mft_start)} ns")

    return omega_col, xc_conv_grid

def xc_extract(omega_col:np.ndarray, 
               idx_xc_max:np.ndarray, 
               xc_conv_grid:np.ndarray, 
               nxc:int, 
               dt:float, 
               zl_ts:np.ndarray, 
               dfmft:float, 
               nf:int, 
               gammaw:float) -> np.ndarray:
    """
    Window the convolved CCFs and extract the phase information for each frequency

    :type omega_col: np.ndarray
    :param omega_col: array of angular frequencies corresponding to f_list
    :type idx_xc_max: np.ndarray
    :param idx_xc_max: array of indices of the maximum cross-correlation for each frequency
    :type xc_conv_grid: np.ndarray
    :param xc_conv_grid: 2D array of convolved CCFs for each frequency in f_list. 
        size is `(len(f_list), nxc)`. output from `xc_mft()`
    :return: arg_list: array of extracted phase information for each frequency
    :rtype: np.ndarray
    """
    # extract_time = time.process_time_ns()
    new_t_grid = (np.arange(nxc) - idx_xc_max[:, None]) * dt
    alphaw = gammaw**2 * omega_col
    xc_window_grid = xc_conv_grid * np.exp(-(new_t_grid**2 * omega_col**2) / (4 * alphaw))
    i_col = np.arange(1, nf+1)[:, None]
    n_grid = np.broadcast_to(np.arange(nxc), (nf, nxc))
    z_list = (np.cos(omega_col * zl_ts) + 1j * np.sin(omega_col * zl_ts)).T[0]
    fft_list = np.sum(xc_window_grid * np.exp(-1j * 2 * np.pi * (i_col*dfmft) * n_grid/nxc), axis=1)
    z_list *= fft_list
    arg_list = np.arctan2(z_list.imag, z_list.real)

    # print(f"extract cpu time: {(time.process_time_ns() - extract_time)} ns")

    return arg_list