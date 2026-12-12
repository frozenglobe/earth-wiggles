from pathlib import Path
import numpy as np
import pandas as pd
import duckdb

from eulith import read_evst, azbaz, azdif, delta

def __remove_single_station_events(evst:pd.DataFrame) -> pd.DataFrame:
    stct = evst.groupby('evid', as_index=False).agg({'stcode': 'count'})
    to_remove = stct.loc[stct['stcode'] < 2, 'evid'].to_list()
    evst = evst.loc[~evst['evid'].isin(to_remove)]
    return evst

def __summarise_pairs(paev_df:pd.DataFrame) -> pd.DataFrame:
    pairs_agg_dict = {col: (col, 'first') for col in ['s1net', 's1sta', 
                                                      's2net', 's2sta', 
                                                      's1lon', 's1lat', 
                                                      's2lon', 's2lat', 
                                                      's1_s2_dist', 'intrstn_dist_km']}
    
    pairs_df = paev_df.groupby('pair', as_index=False) \
                      .agg(**pairs_agg_dict, 
                           nev=('evid', 'nunique'),
                           min_mag=('evmag', 'min'),
                           max_mag=('evmag', 'max'),
                           min_az=('az_min', 'min'),
                           max_az=('az_min', 'max'),
                           min_s1_ev=('s1_ev', 'min'),
                           max_s1_ev=('s1_ev', 'max'),)
    return pairs_df

def _generate_pair_combinations(evst:pd.DataFrame):
    evst = __remove_single_station_events(evst)
    query = f"""
    SELECT
        a.network AS s1net, a.station AS s1sta, a.stcode AS s1stc,
        a.stlon AS s1lon, a.stlat AS s1lat,
        b.network AS s2net, b.station AS s2sta, b.stcode AS s2stc,
        b.stlon AS s2lon, b.stlat AS s2lat,
        a.evid AS evid,
        a.evlat AS evlat, a.evlon AS evlon,
        a.moment_magnitude AS evmag,
        a.data_path AS s1path, b.data_path AS s2path
    FROM evst a
    JOIN evst b
    ON a.evid = b.evid
    AND a.stcode < b.stcode
    """
    paev_df = duckdb.query(query).to_df()
    paev_df['pair'] = paev_df['s1stc'] + '_' + paev_df['s2stc']
    return paev_df

def _filter_pairs(paev_df:pd.DataFrame,
                 azimuth:float,
                 pairdist_min:float,
                 pairdist_max:float,
                 return_paev:bool=False,
                 check_files:bool=False) -> pd.DataFrame:
    # 1. filter by interstation distance first
    paev_df['s1_s2_dist'] = delta(paev_df['s1lat'], paev_df['s1lon'], paev_df['s2lat'], paev_df['s2lon'])
    paev_df['intrstn_dist_km'] = paev_df['s1_s2_dist'].abs() * np.pi / 180 * 6371. # abs just in case; this is the ONLY THING IN KM
    dist_accept = ~(paev_df['intrstn_dist_km'] == 0) & (paev_df['intrstn_dist_km'].between(pairdist_min, pairdist_max)) 
    paev_df = paev_df.loc[dist_accept]

    if paev_df.empty:
        raise ValueError("No pair-event combinations found after filtering by interstation distance.")

    # 2. filter by azimuth
    paev_df['s1_ev'] = azbaz(paev_df['s1lat'], paev_df['s1lon'], paev_df['evlat'], paev_df['evlon'])[0]
    paev_df['s2_ev'] = azbaz(paev_df['s2lat'], paev_df['s2lon'], paev_df['evlat'], paev_df['evlon'])[0]
    paev_df['s1_s2'], paev_df['s2_s1'] = azbaz(paev_df['s1lat'], paev_df['s1lon'], paev_df['s2lat'], paev_df['s2lon'])[:2]
    paev_df['az_min'] = np.minimum(azdif(paev_df['s1_ev'], paev_df['s1_s2'], deg=True), azdif(paev_df['s2_ev'], paev_df['s2_s1'], deg=True))
    az_accept = (paev_df['az_min'] <= azimuth)
    paev_df = paev_df.loc[az_accept]

    if paev_df.empty:
        raise ValueError("No pair-event combinations found after filtering by azimuth.")

    paev_df['s1_ev_dist'] = delta(paev_df['s1lat'], paev_df['s1lon'], paev_df['evlat'], paev_df['evlon'])
    paev_df['s2_ev_dist'] = delta(paev_df['s2lat'], paev_df['s2lon'], paev_df['evlat'], paev_df['evlon'])
    paev_df["direction"] = np.where(paev_df['s1_ev_dist'] > paev_df['s2_ev_dist'], 2, 1)
    paev_df['direction'] = paev_df['direction'].astype(int) # in case

    paev_df = paev_df[['pair', 
                       's1net', 's1sta', 's1stc', 's1lon', 's1lat',
                       's2net', 's2sta', 's2stc', 's2lon', 's2lat', 
                       'evid', 'evlat', 'evlon', 'evmag',
                       's1_ev', 's2_ev', 's1_s2', 's2_s1', 
                       's1_s2_dist', 'intrstn_dist_km', 'az_min', 
                       's1path', 's2path', 'direction']]


    if return_paev: return paev_df
    else: return __summarise_pairs(paev_df)

def _iter_evid_batches(evst:pd.DataFrame, 
                       target_rows:int=100000):
    """Yield ~target_rows slices of evst without ever splitting an evid."""
    evst_sorted = evst.sort_values("evid", kind="mergesort").reset_index(drop=True)
    ev_sizes = evst_sorted.groupby("evid", sort=False).size().to_numpy()

    start = 0
    batch_rows = 0
    for size in ev_sizes:
        if batch_rows > 0 and batch_rows + size > target_rows:
            yield evst_sorted.iloc[start : start + batch_rows]
            start += batch_rows
            batch_rows = 0
        batch_rows += size

    if batch_rows > 0:
        yield evst_sorted.iloc[start : start + batch_rows]

def generate_pairs_batch(evst:pd.DataFrame,
                         pairs_outpath:str="./pairs_summary.csv",
                         parquet_dir:str="./paev_parquet",
                         azimuth:float=7.,
                         pairdist_min:float=1.,
                         pairdist_max:float=9999999.,
                         batch_rows:int=100000) -> pd.DataFrame:
    # filter out single-station events
    evst = __remove_single_station_events(evst)
    Path(parquet_dir).mkdir(parents=True, exist_ok=True)

    partial_pairs = []

    for i, evst_batch in enumerate(_iter_evid_batches(evst, target_rows=batch_rows)):
        paev_batch = _generate_pair_combinations(evst_batch)
        # result of filtering by distance and azimuth
        res = _filter_pairs(paev_df=paev_batch,
                            azimuth=azimuth,
                            pairdist_min=pairdist_min,
                            pairdist_max=pairdist_max,
                            return_paev=True)
        if res.empty: continue

        # write filtered event-pair rows incrementally to disk (save on RAM)
        res.to_parquet(f"{parquet_dir}/paev_part_{i:03d}.parquet", index=False)
        # recompute batch pair summary from the filtered paev_batch
        # (this gives a pairs summary table)
        pairs_batch = __summarise_pairs(res)
        partial_pairs.append(pairs_batch)

    if not partial_pairs:
        raise ValueError("No pair-event combinations found after filtering by distance and azimuth.")

    # combine partial pair summaries across all batches
    first_cols = ["s1net", "s1sta", "s2net", "s2sta",
                  "s1lon", "s1lat", "s2lon", "s2lat",
                  "s1_s2_dist", "intrstn_dist_km"]
    final_agg_dict = {col: (col, "first") for col in first_cols}

    pairs_df = (pd.concat(partial_pairs, ignore_index=True)
                  .groupby("pair", as_index=False)
                  .agg(**final_agg_dict,
                       nev=("nev", "sum"),
                       min_mag=("min_mag", "min"),
                       max_mag=("max_mag", "max"),
                       min_az=("min_az", "min"),
                       max_az=("max_az", "max"),
                       min_s1_ev=("min_s1_ev", "min"),
                       max_s1_ev=("max_s1_ev", "max")))
    pairs_df.to_csv(pairs_outpath, index=False)
    return pairs_df

def _generate_paev_from_parquet(pair:str, 
                                parquet_dir:str, 
                                master_dir:str, 
                                cmp:str|None=None):
    selection = duckdb.query(f"SELECT * FROM '{parquet_dir}/*.parquet' WHERE pair='{pair}'").to_df()
    if selection.empty: raise ValueError(f"No events found for pair {pair} in parquet directory {parquet_dir}.")
    s1sta, s2sta = selection['s1sta'].iloc[0].lower(), selection['s2sta'].iloc[0].lower()
    cols_keep = ['pair', 'intrstn_dist_km', 'evid', 'direction', 'evlat', 'evlon', 'evmag', 's1_ev', 's2_ev', 'az_min', 's1path', 's2path']
    selection = selection[cols_keep]
    selection['s1path'] = master_dir + '/' + selection['s1path'].astype(str)
    selection['s2path'] = master_dir + '/' + selection['s2path'].astype(str)
    if cmp:
        selection['s1path'] = selection['s1path'] + "/" + selection['evid'] + f"_{s1sta}.d{cmp}"
        selection['s2path'] = selection['s2path'] + "/" + selection['evid'] + f"_{s2sta}.d{cmp}"
    return selection

def generate_paev_from_parquet(pairs_list:list|pd.Series,
                               parquet_dir:str="./paev_parquet",
                               master_dir:str="/space/jhyl3/data_retrieval/europe",
                               wt:str|None=None,
                               write:bool=True,
                               paev_dir:str="./paev_out"):
    if isinstance(pairs_list, pd.Series): pairs_list = pairs_list.to_list()
    if not Path(parquet_dir).exists():
        raise ValueError(f"check your parquet directory--{parquet_dir} does not exist")
    if write: 
        paev_dir = paev_dir.rstrip("/")
        Path(paev_dir).mkdir(parents=True, exist_ok=True)

    if isinstance(wt, str):
        if wt.lower() == 'ra': cmp = 'z'
        elif wt.lower() == 'lo': cmp = 't'
    else: cmp = None

    for pair in pairs_list:
        try: 
            selection = _generate_paev_from_parquet(pair=pair, 
                                                    parquet_dir=parquet_dir, 
                                                    master_dir=master_dir, 
                                                    cmp=cmp)
            if write: selection.to_csv(f"{paev_dir}/{pair.lower()}.csv", index=False)
        except ValueError as e:
            print(e); continue
        
    return

