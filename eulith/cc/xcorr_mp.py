import time, os
import multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
from eulith import pair_xcorr

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"

#---PATHS---#
# this is the csv containing a summary of the pairs to be processed
pairs_df_path = "/space/jhyl3/prod/cc/pairs_df_50ev.csv"
# this is the directory where all the pairs information is stored
pairs_dir = "/space/jhyl3/prod/cc/pairs_z10"
# what directory do you want to write the output h5 files to?
write_dir = "/space/jhyl3/script_tests/cc/rewrite/pvtas_prod_out_t7"
# this is the path to the reference phase velocity file. currently configured to use one only
mineos_outpath = "/space/jhyl3/script_tests/cc/mineos/test/pv_AK135_50"

#---SCRIPT OPTIONS---#
njob_xc = 8
verbose = False
overwrite_existing = False
wt = "Ra"

#---XCORR OPTIONS---#
fmax = 0.5
nfmax = 2400

# calculate the maxlag subject to the interstation distance
maxlag_ref = (1000, 2000)
maxlag_ref_idkm = (400, 3000)

# calculate the gamma windowing factor
gammaw_ref = (20, 70)
gammaw_ref_idkm = (400, 3000)

gamma = 6

# window centering
    # 1: use supplied reference (give in `mineos_outpath`, line 18)
    # 2: find the xc maximum in given velocity bounds, either supplied as is, 
    #    or if None, creates variable bounds around the supplied reference.
    #    The original method uses `bounds = (1.5, 99999.)`. 
guide_type = 1
bounds = (1.5, 99999.) # in km/s

#---MP FUNCTION DEFINITIONS---#
def read_pairs(buffer_out:mp.Queue, 
               njob_xc:int, 
               pairs_df:pd.DataFrame):
    """
    read pairs from pairs_df and put them into the buffer_out queue
    
    """
    print(f"    >> reader start :: {os.getpid()}")
    for pair in pairs_df.pair: buffer_out.put(pair)
    for _ in range(njob_xc): buffer_out.put(None)
    print(f"    >> reader done :: {os.getpid()}")
    return

def pair_xcorr_mp(buffer_in:mp.Queue,
                  nus:int,
                  wt:str, pairs_dir:str, write_dir:str,
                  gamma:int, 
                  gammaw_ref:tuple[float, float], gammaw_ref_idkm:tuple[float, float],
                  maxlag_ref:tuple[float, float], maxlag_ref_idkm:tuple[float, float],
                  fmax:float, nfmax:int,
                  mineos_outpath:str,
                  guide_type:int,
                  bounds:tuple[float, float]|np.ndarray,
                  verbose:bool,
                  overwrite_existing:bool):
    """
    multiprocessing wrapper function for pair_xcorr
    
    """
    print(f"    >> xcorr start :: {os.getpid()}")
    none_count = 0
    pairs_count = 0
    ev_count = 0
    start_time_cpu = time.process_time()
    while True:
        item = buffer_in.get()
        if item is None:
            none_count += 1
            if none_count == nus: break
        
        else: 
            pair = item
            n_ev = pair_xcorr(pair=pair,
                              wt=wt,
                              pairs_dir=pairs_dir,
                              write_dir=write_dir, 
                              mineos_outpath=mineos_outpath,
                              gamma=gamma,
                              gammaw_ref=gammaw_ref, gammaw_ref_idkm=gammaw_ref_idkm,
                              maxlag_ref=maxlag_ref, maxlag_ref_idkm=maxlag_ref_idkm, 
                              fmax=fmax, nfmax=nfmax, 
                              guide_type=guide_type,
                              bounds=bounds,
                              verbose=verbose,
                              timeit=True,
                              overwrite_existing=overwrite_existing)
            ev_count += n_ev
            pairs_count += 1
    elapsed_time_cpu = time.process_time() - start_time_cpu
    print(f"    >> xcorr done :: {os.getpid()} :: processed {pairs_count} pairs with {ev_count} events in {elapsed_time_cpu:.2f} s")
        

if __name__ == "__main__":
    print(f"Running xcorr in multiprocessing mode: {njob_xc} jobs")
    print(f"Overwriting existing files: {overwrite_existing}")

    pairs_df = pd.read_csv(pairs_df_path)
    Path(write_dir).mkdir(parents=True, exist_ok=True) # make sure the write directory exists
    
    buffer_pairs = mp.Queue(maxsize=10)

    reader = mp.Process(target=read_pairs, args=(buffer_pairs, njob_xc, pairs_df))
    processor_pair = [mp.Process(target=pair_xcorr_mp, args=(buffer_pairs,
                                                             1,
                                                             wt, pairs_dir, write_dir,
                                                             gamma, gammaw_ref, gammaw_ref_idkm,
                                                             maxlag_ref, maxlag_ref_idkm,
                                                             fmax, nfmax,
                                                             mineos_outpath,
                                                             guide_type,
                                                             bounds,
                                                             verbose,
                                                             overwrite_existing))
                    for _ in range(njob_xc)]

    reader.start()
    for p in processor_pair: p.start()

    for p in processor_pair: p.join()
    reader.join()