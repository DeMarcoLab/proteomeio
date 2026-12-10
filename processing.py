"""
proteomeio.processing
=====================
Data loading and processing: DIA-NN report parsing, filtering, normalization,
batch correction, imputation, and limma wrappers.
"""

import os
import subprocess
import shutil
import tempfile
import math

import pandas as pd
import numpy as np
import scipy.optimize
import scanpy as sc
import anndata as ad


# ---------------------------------------------------------------------------
## Data loading and processing
# ---------------------------------------------------------------------------

# DIA-NN report parsing
def fromreport(report,
               contamkw=None,
               dropcontam=False):
    """Load a DIA-NN report from .parquet or .tsv and optionally drop
    contaminant rows / runs whose names contain given keywords.

    Parameters
    ----------
    report : str
        Path to report file (.parquet or .tsv/.csv).
    contamkw : list[str] or None
        Keywords in Run names to exclude (e.g. blanks, washes).
        Default ``['Buffer', 'Chromacare', 'HeLa']``.
    dropcontam : bool
        If True, also drop rows whose Protein.Group contains 'cRAP'.
    """
    if contamkw is None:
        contamkw = ['Buffer', 'Chromacare', 'HeLa']
    if report.endswith('.parquet'):
        df = pd.read_parquet(report)
    else:
        df = pd.read_csv(report, sep='\t')
    if dropcontam:
        df = df.loc[~df['Protein.Group'].str.contains('cRAP', na=False)]
    for kw in contamkw:
        df = df[~df['Run'].str.contains(kw, na=False)]
    return df


# Several reports analysed together
def strip_source(acc):
    """An accession without the "label:" prefix that combine_reports gives
    the protein groups found by more than one search."""
    acc = str(acc)
    head, sep, tail = acc.partition(':')
    return tail if sep and head and '(' not in head and '|' not in head else acc


def combine_reports(frames, mode='merge'):
    """One report from several, given as ``[(label, df)]``.

    One frame is returned unchanged. Otherwise every row gets ``Source`` (its
    report's label) and:

    - ``mode='distinct'``: different runs; ``Run`` becomes ``label/run``.
    - ``mode='merge'``: the same runs searched separately (e.g. one FASTA per
      organism), matched by run name. A protein group found by more than one
      search is renamed per search, each accession prefixed ``label:``, so the
      searches' groups stay apart. A precursor id found by more than one
      search is renamed ``label:id`` in each (anywhere in the report), and
      ``Shared.Sources`` lists, per row, the searches that found that
      precursor in that run when more than one did (else ''). Every row keeps
      its id in ``Precursor.Original``.

    Returns ``(df, info)``; info has per-source runs and the counts of shared
    protein groups and precursors.
    """
    if len(frames) == 1:
        label, df = frames[0]
        return df, {'sources': [label]}
    dfs = []
    for label, df in frames:
        df = df.copy()
        df['Run'] = df['Run'].astype(str)
        df['Source'] = label
        dfs.append(df)
    labels = [lab for lab, _ in frames]
    info = {'sources': labels, 'mode': mode,
            'runs_per_source': {lab: int(d['Run'].nunique()) for lab, d in zip(labels, dfs)}}
    if mode == 'distinct':
        for lab, d in zip(labels, dfs):
            d['Run'] = lab + '/' + d['Run']
        return pd.concat(dfs, ignore_index=True), info
    if mode != 'merge':
        raise ValueError(f'unknown combine mode {mode!r}')
    run_sets = [set(d['Run'].unique()) for d in dfs]
    every = set.intersection(*run_sets)
    info['runs_in_every_source'] = len(every)
    info['runs_in_some_sources'] = {lab: sorted(rs - every) for lab, rs in zip(labels, run_sets)
                                   if rs - every}

    def _in_several(col):
        u = pd.concat([d[[col, 'Source']].drop_duplicates() for d in dfs])
        n = u.groupby(col)['Source'].nunique()
        return set(n.index[n > 1])
    groups = _in_several('Protein.Group')
    precs = _in_several('Precursor.Id')
    key = ['Run', 'Precursor.Id'] + (['Channel'] if all('Channel' in d for d in dfs) else [])
    trip = pd.concat([d.loc[d['Precursor.Id'].isin(precs), key + ['Source']].drop_duplicates()
                      for d in dfs])
    trip['Source'] = pd.Categorical(trip['Source'], categories=labels)
    shared = (trip.sort_values('Source').groupby(key, observed=True)['Source']
              .agg(lambda x: ','.join(x.astype(str)) if len(x) > 1 else ''))
    shared = shared[shared != ''].rename('Shared.Sources').reset_index()
    for k in key:
        shared[k] = shared[k].astype(object)
    out = []
    for lab, d in zip(labels, dfs):
        d['Precursor.Original'] = d['Precursor.Id']
        if 'Channel' in key:
            d['Channel'] = d['Channel'].astype(object)
        d = d.merge(shared, on=key, how='left')
        d['Shared.Sources'] = d['Shared.Sources'].fillna('')
        m = d['Precursor.Id'].isin(precs)
        d.loc[m, 'Precursor.Id'] = lab + ':' + d.loc[m, 'Precursor.Id'].astype(str)
        m = d['Protein.Group'].isin(groups)
        for col in ('Protein.Group', 'Protein.Ids'):
            if col in d and m.any():
                d.loc[m, col] = d.loc[m, col].astype(str).map(
                    lambda g: ';'.join(f'{lab}:{a}' for a in g.split(';') if a))
        out.append(d)
    df = pd.concat(out, ignore_index=True)
    info['shared_protein_groups'] = len(groups)
    info['shared_precursor_ids'] = len(precs)
    info['shared_precursor_rows'] = int((df['Shared.Sources'] != '').sum())
    return df, info


# Clean DIA-NN report
def cleanreport(df,
                lib_pg_qval=0.01,
                qval=0.05,
                quan_cols=None):
    """Apply Q-value filtering & log-transform to quantity columns.

    Parameters
    ----------
    df : DataFrame
        Raw (or keyword-filtered) DIA-NN report.
    lib_pg_qval : float
        Threshold for `Lib.PG.Q.Value`.
    qval : float
        Threshold for `Q.Value`.
    quan_cols : list[str] or None
        Quantity columns to log-transform.  Defaults to
        ``['PG.MaxLFQ', 'Precursor.Quantity', 'Precursor.Normalised']``.

    Returns
    -------
    DataFrame
        Filtered & log-transformed copy of the report.
    """
    if quan_cols is None:
        quan_cols = ['PG.MaxLFQ', 'Precursor.Quantity', 'Precursor.Normalised']

    clean = df[(df['Lib.PG.Q.Value'] <= lib_pg_qval) &
               (df['Q.Value'] <= qval)].copy()

    for col in quan_cols:
        if col not in clean.columns:
            continue
        clean.loc[clean[col] == 0, col] = np.nan
        clean[col] = np.log(clean[col].astype('float'))
        clean.loc[clean[col].isna(), col] = 0
        clean = clean[clean[col] != 0]

    if 'Q.Value' in clean.columns:
        clean['log.Q.Value'] = np.log10(clean['Q.Value'])

    return clean


# Remove duplicate hits to contam precursors
def remove_contam_precursors(clean, contam_tag='cRAP',
                             merge_cols=None, decimals=None):
    """Remove protein groups that share precursor features with contaminant
    (cRAP) entries, then drop the cRAP rows themselves.

    Parameters
    ----------
    clean : DataFrame
        Cleaned DIA-NN report (output of ``cleanreport``).
    contam_tag : str
        Substring identifying contaminant Protein.Group entries.
    merge_cols : list[str] or None
        Columns used to detect overlapping precursors.  Defaults to
        ``['Precursor.Mz', 'RT.Start', 'RT.Stop']``.
    decimals : int or None
        If set, round merge_cols to this many decimals before matching.

    Returns
    -------
    DataFrame
        ``clean`` with contaminated protein groups and cRAP rows removed.
    """
    if merge_cols is None:
        merge_cols = ['Precursor.Mz', 'RT.Start', 'RT.Stop']

    mask_crap = clean['Protein.Group'].str.contains(contam_tag, na=False)
    crap = clean.loc[mask_crap].copy()
    noncrap = clean.loc[~mask_crap].copy()

    # Rows of non-contaminant groups whose precursor key (m/z, RT window)
    # matches a contaminant row exactly.
    def _keys(df):
        k = df[merge_cols].copy()
        return k.round(decimals) if decimals is not None else k

    crap_keys = _keys(crap.dropna(subset=merge_cols)).drop_duplicates()
    hit = _keys(noncrap).merge(crap_keys.assign(_hit=True), on=merge_cols, how='left')['_hit']
    match_mask = pd.Series(hit.notna().to_numpy(), index=noncrap.index)
    exclude_groups = set(noncrap.loc[match_mask, 'Protein.Group'].dropna().unique())

    out = clean.loc[~clean['Protein.Group'].isin(exclude_groups)].copy()
    out = out.loc[~out['Protein.Group'].str.contains(contam_tag, na=False)]
    return out


# Assign batch / condition metadata
def assign_metadata(df, run_meta,
                    run_col='Run', batch_col='Batch', cond_col='Condition'):
    """Assign Batch and Condition columns from a metadata mapping.

    Parameters
    ----------
    df : DataFrame
        DIA-NN report (any stage).
    run_meta : dict or DataFrame
        If a dict: ``{run_value: {'batch': str, 'condition': str}}``.
        If a DataFrame: must have columns ``[run_col, batch_col, cond_col]``;
        ``run_col`` values are matched by equality against the report
        Run column (comparison is type-agnostic via string normalization).
    run_col, batch_col, cond_col : str
        Column names.

    Returns
    -------
    DataFrame
        Copy of *df* with ``Batch``, ``Condition``, and
        ``Batch_Condition`` columns added, plus a numeric ``Time`` column when
        the metadata carries one (dict key ``'time'``, or a ``time``/``Time``
        DataFrame column — e.g. pulse duration for a SILAC turnover series).
    """
    df = df.copy()
    df['Batch'] = pd.array([pd.NA] * len(df), dtype=object)
    df['Condition'] = pd.array([pd.NA] * len(df), dtype=object)

    run_values = df[run_col].astype(str)

    if isinstance(run_meta, dict):
        has_time = any('time' in meta for meta in run_meta.values())
        if has_time:
            df['Time'] = np.nan
        for key, meta in run_meta.items():
            mask = run_values.eq(str(key))
            df.loc[mask, 'Batch'] = meta.get('batch', np.nan)
            df.loc[mask, 'Condition'] = meta.get('condition', np.nan)
            if has_time:
                df.loc[mask, 'Time'] = float(meta.get('time', np.nan))
    elif isinstance(run_meta, pd.DataFrame):
        time_col = next((c for c in ('time', 'Time') if c in run_meta.columns), None)
        if time_col is not None:
            df['Time'] = np.nan
        for _, row in run_meta.iterrows():
            mask = run_values.eq(str(row[run_col]))
            df.loc[mask, 'Batch'] = row[batch_col]
            df.loc[mask, 'Condition'] = row[cond_col]
            if time_col is not None:
                df.loc[mask, 'Time'] = float(row[time_col])
    else:
        raise TypeError("run_meta must be a dict or DataFrame")

    df['Batch_Condition'] = df['Batch'].astype(str) + '|' + df['Condition'].astype(str)
    return df


# MaxLFQ-style protein-level normalization
def maxlfq_normalize(pcadf):
    """Compute pairwise median-of-differences normalization and solve for
    an additive correction vector via least-squares.

    .. deprecated::
        No longer used by :func:`proteomeio.process.run_pipeline`, which
        quantifies via :func:`run_limpa_pipeline` — limpa's ``dpc``/
        ``dpcQuant`` consume DIA-NN's already between-run-normalized
        ``Precursor.Normalised`` values directly, so there is no separate
        post-hoc protein-level normalization step in that flow. Kept for
        manual/direct use on ``PG.MaxLFQ``-based matrices.

    Parameters
    ----------
    pcadf : DataFrame
        Run × Protein matrix (0 = missing).

    Returns
    -------
    correction : np.ndarray
        Per-run additive correction (same order as ``pcadf.index``).
    normdf : DataFrame
        Pairwise mean-of-differences matrix.
    """
    n = len(pcadf)
    normdf = pd.DataFrame(np.nan, index=pcadf.index, columns=pcadf.index)
    for i in range(n):
        for j in range(n):
            common = (pcadf.iloc[i] != 0) & (pcadf.iloc[j] != 0)
            diffs = common * (pcadf.iloc[i] - pcadf.iloc[j])
            nz = diffs[diffs != 0]
            normdf.iloc[i, j] = np.mean(nz) if len(nz) > 0 else 0.0

    normarr = normdf.values.astype('float').T
    normvec = np.nanmean(normdf.values.astype('float'), axis=0)

    def loss(vec):
        return np.nansum((np.subtract.outer(vec, vec) - normarr) ** 2)

    result = scipy.optimize.minimize(loss, normvec)
    return result.x, normdf


def median_normalize(pcadf):
    """Compute per-run median normalization correction.

    .. deprecated::
        No longer used by :func:`proteomeio.process.run_pipeline` — see the
        deprecation note on :func:`maxlfq_normalize`. Kept for manual/direct
        use.

    Parameters
    ----------
    pcadf : DataFrame
        Run × Protein matrix (0 = missing).

    Returns
    -------
    correction : np.ndarray
        Per-run additive correction (same order as ``pcadf.index``). Each
        correction is computed as ``global_median - run_median`` so that
        adding the correction aligns run medians to the global median.
    medians : pandas.Series
        Per-run medians (index = ``pcadf.index``). Runs with no non-missing
        values will have ``NaN`` in this Series.
    """
    # Treat zeros as missing
    vals = pcadf.replace(0, np.nan)

    # per-run median (skip NaNs)
    medians = vals.median(axis=1, skipna=True)

    # global median of run medians (ignore NaNs)
    global_med = np.nanmedian(medians.values)

    # fill NaN medians with global median so fully-missing runs receive
    # zero correction
    medians_filled = medians.fillna(global_med)

    correction = (global_med - medians_filled).values
    return correction, medians


def apply_normalization(fullprotdf, pcadf, correction):
    """Apply additive per-run correction to ``PG.MaxLFQ`` in *fullprotdf*.

    Parameters
    ----------
    fullprotdf : DataFrame
        Long-format table with ``Run``, ``RunID``, ``PG.MaxLFQ``.
    pcadf : DataFrame
        Run × Protein matrix whose index corresponds to RunID.
    correction : array-like
        Additive correction per run (from ``maxlfq_normalize``).

    Returns
    -------
    DataFrame
        Copy with corrected ``PG.MaxLFQ``.
    """
    out = fullprotdf.copy()
    for i, run_id in enumerate(pcadf.index):
        run_name = '-'.join(run_id.split('-')[:-1])
        mask = out['Run'] == run_name
        out.loc[mask, 'PG.MaxLFQ'] = out.loc[mask, 'PG.MaxLFQ'].astype('float') + correction[i]
    return out


# "Clean" -> "PCAdf"
def build_pcadf(clean, min_runs=0, quan_col='PG.MaxLFQ'):
    """Pivot cleaned long-form report into a Run × Protein matrix.

    Parameters
    ----------
    clean : DataFrame
        Cleaned report with ``Run``, ``Protein.Group``, ``Batch_Condition``,
        and the quantity column.
    min_runs : int
        Keep only proteins detected in at least this many runs.
    quan_col : str
        Column to use as the quantity value.

    Returns
    -------
    fullprotdf : DataFrame
        De-duplicated long-form table with ``RunID`` added.
    pcadf : DataFrame
        Wide Run × Protein matrix (NaN = missing).
    """
    prot_runs = clean.groupby('Protein.Group')['Run'].nunique()
    keep_prots = prot_runs[prot_runs >= min_runs].index
    sub = clean[clean['Protein.Group'].isin(keep_prots)].copy()

    sub['RunID'] = sub['Run'] + '-' + sub['Batch_Condition']
    cols = ['Run', 'Run.Index', 'Protein.Group', quan_col,
            'Batch', 'Condition', 'Batch_Condition', 'RunID']
    # Per-channel (multiplexed) tables: Run is a channel-sample
    # "{MS.Run}#{Channel}"; carry both through (1:1 with Run). Label-free
    # reports also have an (empty) Channel column, so key on MS.Run.
    if 'MS.Run' in sub.columns:
        cols += ['MS.Run', 'Channel']
    cols = [c for c in cols if c in sub.columns]
    if 'log.Q.Value' in sub.columns:
        cols.append('log.Q.Value')
    fullprotdf = sub[cols].drop_duplicates()
    fullprotdf = fullprotdf.groupby(
        [c for c in cols if c != 'log.Q.Value']
    ).mean().reset_index()

    pcadf = fullprotdf.pivot_table(index='RunID', columns='Protein.Group',
                                   values=quan_col, aggfunc='first', dropna=False)
    pcadf = pcadf.reindex(index=sorted(fullprotdf['RunID'].unique()),
                          columns=sorted(fullprotdf['Protein.Group'].unique())).astype(float)
    pcadf.index.name = None
    pcadf.columns.name = None
    pcadf[pcadf == 0] = np.nan

    return fullprotdf, pcadf


# Run-level QC (filter runs with < min_proteins)
def filter_runs(fullprotdf, clean, min_proteins=2000, quan_col='PG.MaxLFQ',
                group_col=None):
    """Drop runs with fewer than *min_proteins* quantified protein groups.

    Parameters
    ----------
    group_col : str or None
        Column grouping several rows of *fullprotdf*'s ``Run`` into one unit
        that passes or fails together (``'MS.Run'`` for multiplexed data, where
        each ``Run`` is one channel of an MS run). A group passes when its
        best member reaches *min_proteins*, so a channel that is sparse by
        design (e.g. the heavy channel early in a SILAC pulse) does not drop
        its run. ``None`` (default) filters each ``Run`` on its own.

    Returns
    -------
    fullprotdf, clean : filtered copies
    counts : DataFrame with per-run protein counts
    """
    keys = ['Run', 'Batch_Condition', 'Batch'] + ([group_col] if group_col else [])
    counts = (
        fullprotdf[fullprotdf[quan_col] > 0]
        .groupby(keys)
        .size()
        .reset_index(name='n_proteins')
    )
    if group_col:
        passing = counts.groupby(group_col)['n_proteins'].transform('max') >= min_proteins
    else:
        passing = counts['n_proteins'] >= min_proteins
    to_keep = counts[passing][['Run', 'Batch_Condition']]
    fullprotdf = fullprotdf.merge(to_keep, on=['Run', 'Batch_Condition'], how='inner')
    clean = clean.merge(to_keep, on=['Run', 'Batch_Condition'], how='inner')
    return fullprotdf, clean, counts


# Break up PCAdf by batch and condition
def split_by_group(pcadf, clean, batches, conditions):
    """Split *pcadf* and *clean* into dicts keyed by batch / condition.

    Returns
    -------
    pca_bybatch, pca_bycondition, clean_bybatch, clean_bycondition
    """
    pca_bybatch = {b: pcadf[pcadf.index.to_series().str.contains(b)]
                   for b in batches}
    pca_bycondition = {c: pcadf[pcadf.index.to_series().str.contains(c)]
                       for c in conditions}
    clean_bybatch = {b: clean[clean['Batch'] == b] for b in batches}
    clean_bycondition = {c: clean[clean['Condition'] == c] for c in conditions}
    return pca_bybatch, pca_bycondition, clean_bybatch, clean_bycondition


# Harmony batch correction
def harmony_correct(pcadf, batch_key='Batch', n_comps=50):
    """Run Harmony batch correction on PCA of *pcadf*.

    Parameters
    ----------
    pcadf : DataFrame
        Run × Protein matrix (NaN should be filled to 0 beforehand or
        the function will fill them).
    batch_key : str or list[str]
        Obs column(s) to correct for.  By default the batch label is
        extracted from the last token of each index entry
        (``RunID.split('-')[-1].split('|')[0]``).
    n_comps : int
        PCA components before Harmony.

    Returns
    -------
    harmony_df : np.ndarray
        Corrected PCA embedding (n_obs × n_comps).
    """
    import harmonypy as hm

    zerodf = pcadf.fillna(0)
    annd = ad.AnnData(zerodf)
    sc.pp.pca(annd, n_comps=n_comps)

    if isinstance(batch_key, str) and batch_key not in annd.obs.columns:
        annd.obs[batch_key] = [
            idx.split('-')[-1].split('|')[0] for idx in pcadf.index
        ]
    harmony_obj = hm.run_harmony(annd.obsm['X_pca'], annd.obs, batch_key)
    return harmony_obj.result()


# Iterative imputation (scikit-learn ExtraTrees)
def iterative_impute(pcadf, estimator=None, n_estimators=50, max_depth=10,
                     max_iter=5, tol=1e-3, random_state=42):
    """Impute missing values with sklearn IterativeImputer.

    By default this uses an ExtraTreesRegressor as the internal estimator,
    but a custom estimator instance may be provided via the *estimator*
    parameter.

    .. deprecated::
        No longer used by :func:`proteomeio.process.run_pipeline`, which
        quantifies via :func:`run_limpa_pipeline` (limpa's ``dpcQuant``
        produces a complete protein matrix directly from precursor data,
        with per-cell standard errors, so there is no separate impute step
        or missingness-blind imputed value). Kept for manual/direct use.

    Parameters
    ----------
    pcadf : DataFrame
        Run × Protein matrix (NaN = missing, will be treated as 0 for
        the imputer).
    estimator : estimator instance or None
        Scikit-learn estimator instance to use for IterativeImputer. If
        None, an ``ExtraTreesRegressor`` will be constructed using
        ``n_estimators``, ``max_depth`` and ``random_state``.

    Returns
    -------
    imputed : DataFrame
        Imputed matrix, same shape/index/columns as input.
    """
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    zerodf = pcadf.fillna(0)

    # Drop columns that are entirely zero (all-missing); IterativeImputer
    # cannot impute them and many estimators would raise an error.
    all_zero_cols = zerodf.columns[(zerodf == 0).all(axis=0)]
    valid_cols = zerodf.columns.difference(all_zero_cols)
    zerodf_valid = zerodf[valid_cols]

    if estimator is None:
        from sklearn.ensemble import ExtraTreesRegressor

        base_estimator = ExtraTreesRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            n_jobs=-1, random_state=random_state,
        )
    else:
        base_estimator = estimator

    imputer = IterativeImputer(
        estimator=base_estimator, max_iter=max_iter, tol=tol,
        verbose=2, random_state=random_state, missing_values=0,
    )
    data = imputer.fit_transform(zerodf_valid)
    result = pd.DataFrame(data, index=zerodf.index, columns=valid_cols)

    # Re-attach all-zero columns as NaN (no imputation possible)
    if len(all_zero_cols) > 0:
        for col in all_zero_cols:
            result[col] = np.nan
        result = result[zerodf.columns]  # restore original column order

    return result


def knn_impute(pcadf, n_neighbors=5, weights='uniform', metric='correlation', missing_values=np.nan):
    """Impute missing values with sklearn.impute.KNNImputer.

    .. deprecated::
        No longer used by :func:`proteomeio.process.run_pipeline` — see the
        deprecation note on :func:`iterative_impute`. Kept for manual/direct
        use.

    Parameters
    ----------
    pcadf : DataFrame
        Run × Protein matrix (NaN = missing, will be treated as 0 for the
        imputer to match `iterative_impute` behavior).
    n_neighbors : int
        Number of neighboring samples to use.
    weights : str or callable
        Weighting function passed to KNNImputer (e.g. 'uniform' or 'distance').
    metric : str
        Distance metric passed to KNNImputer (default 'correlation', i.e.
        1 - Pearson correlation).
    missing_values : scalar, optional
        Value to treat as missing for the imputer and distance computation
        (default ``np.nan``). If ``np.nan``, missingness is detected with
        ``np.isnan``; otherwise exact equality to *missing_values* is used.

    Returns
    -------
    imputed : DataFrame
        Imputed matrix, same shape/index/columns as input.
    """
    from sklearn.impute import KNNImputer

    # Identify columns that are entirely missing (all-NaN)
    all_missing_cols = pcadf.columns[pcadf.isna().all(axis=0)]
    valid_cols = pcadf.columns.difference(all_missing_cols)

    # If no valid columns, return a DataFrame of NaNs with original shape
    if len(valid_cols) == 0:
        return pd.DataFrame(np.nan, index=pcadf.index, columns=pcadf.columns)

    data_valid = pcadf[valid_cols]

    # If correlation metric requested, build a callable that ignores NaNs
    if metric == 'correlation':
        # Build missingness tester depending on missing_values
        if isinstance(missing_values, float) and np.isnan(missing_values):
            def _is_missing(arr):
                return np.isnan(arr)
        else:
            def _is_missing(arr):
                return np.asarray(arr) == missing_values

        def _corr_dist(x, y, missing_values=np.nan):
            x = np.asarray(x, dtype=float)
            y = np.asarray(y, dtype=float)
            mask = ~(_is_missing(x) | _is_missing(y))
            if mask.sum() < 2:
                return 1.0
            x2 = x[mask]
            y2 = y[mask]
            xm = x2.mean()
            ym = y2.mean()
            num = np.sum((x2 - xm) * (y2 - ym))
            den = np.sqrt(np.sum((x2 - xm) ** 2) * np.sum((y2 - ym) ** 2))
            if den == 0:
                return 1.0
            r = num / den
            return 1.0 - r

        imputer = KNNImputer(n_neighbors=n_neighbors, weights=weights,
                             metric=_corr_dist, missing_values=missing_values)
        data = imputer.fit_transform(data_valid.values)
        result = pd.DataFrame(data, index=pcadf.index, columns=valid_cols)
    else:
        # Fallback behavior: treat zeros as missing to match iterative_impute
        zerodf = pcadf.fillna(0)
        all_zero_cols = zerodf.columns[(zerodf == 0).all(axis=0)]
        valid_cols_zero = zerodf.columns.difference(all_zero_cols)
        zerodf_valid = zerodf[valid_cols_zero]

        imputer = KNNImputer(n_neighbors=n_neighbors, weights=weights,
                     metric=metric, missing_values=missing_values)
        data = imputer.fit_transform(zerodf_valid)
        result = pd.DataFrame(data, index=zerodf.index, columns=valid_cols_zero)

        # Re-attach all-zero columns as NaN (no imputation possible)
        if len(all_zero_cols) > 0:
            for col in all_zero_cols:
                result[col] = np.nan
            result = result[zerodf.columns]

    # Ensure original column order
    result = result.reindex(columns=pcadf.columns)
    return result


def feature_cut_smooth_min(pcadf, cutoff=None, plot=True, sigma=10):
    """Select features whose NaN count is at or below the smoothed-minimum cutoff.

    For each feature (column) of *pcadf* computes the per-NaN-count maximum
    variance, smooths it with a Gaussian filter, and identifies the NaN count
    at the smoothed minimum.  Features with NaN count <= that threshold are
    returned as *proteins_to_keep*.

    Parameters
    ----------
    pcadf : pd.DataFrame
        Samples × features matrix (rows = samples, columns = proteins/features).
    cutoff : float, optional
        The maximum allowed NaN count for a feature to be selected. If None (default), the smoothed minimum is used.
    plot : bool, optional
        If True (default), display the 2-D variance/NaN-count heatmap with
        marginal histograms and the smoothed max-variance overlay.
    sigma : float, optional
        Gaussian smoothing of the per-NaN-count maximum variance (default 10).

    Returns
    -------
    proteins_to_keep : pd.Index
        Column labels of features whose NaN count is <= the cutoff.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from scipy.ndimage import gaussian_filter1d

    variances = pcadf.var(axis=0, skipna=True)
    nan_counts = pcadf.isna().sum(axis=0)

    mask = variances.notnull() & np.isfinite(variances)
    variances = variances[mask]
    nan_counts = nan_counts[mask]

    x = nan_counts.values
    y = variances.values

    # --- determine smoothed-minimum cutoff -----------------------------------
    if len(x) > 0 and len(y) > 0:
        if np.issubdtype(x.dtype, np.integer):
            bins_x = np.arange(x.min(), x.max() + 2) - 0.5
        else:
            bins_x = np.linspace(np.nanmin(x), np.nanmax(x), min(50, len(x)) + 1)
        bins_y = np.linspace(np.nanmin(y), np.nanmax(y), min(50, len(y)) + 1)

        df_xy = pd.DataFrame({'nan_count': x, 'variance': y})
        if np.issubdtype(df_xy['nan_count'].dtype, np.integer):
            maxs = df_xy.groupby('nan_count')['variance'].max().sort_index()
            xs_max = maxs.index.values
            ys_max = maxs.values
        else:
            df_xy['bin'] = pd.cut(df_xy['nan_count'], bins=bins_x, include_lowest=True)
            maxs = df_xy.groupby('bin')['variance'].max()
            xs_max = np.array([iv.mid for iv in maxs.index.astype('interval')])
            ys_max = maxs.values

        ys_smooth = gaussian_filter1d(ys_max.astype(float), sigma=sigma)
        idx_min = int(np.nanargmin(ys_smooth))
        x_min = xs_max[idx_min]
    else:
        x_min = 0
        bins_x = bins_y = np.array([])
        xs_max = ys_max = ys_smooth = np.array([])

    # --- optional plot -------------------------------------------------------
    if plot:
        fig = plt.figure(figsize=(8, 6))
        gs = fig.add_gridspec(2, 2, width_ratios=(4, 1), height_ratios=(1, 4),
                              wspace=0.05, hspace=0.05)
        ax_scatter = fig.add_subplot(gs[1, 0])
        ax_histx   = fig.add_subplot(gs[0, 0], sharex=ax_scatter)
        ax_histy   = fig.add_subplot(gs[1, 1], sharey=ax_scatter)

        if len(x) > 0 and len(y) > 0:
            H, xedges, yedges = np.histogram2d(x, y, bins=[bins_x, bins_y])
            H_mask = np.ma.masked_where(H == 0, H)
            vmin = H[H > 0].min() if (H > 0).any() else 1
            pcm = ax_scatter.pcolormesh(xedges, yedges, H_mask.T, cmap='viridis',
                                        norm=LogNorm(vmin=vmin, vmax=H.max()),
                                        shading='auto')
            cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
            cb = fig.colorbar(pcm, cax=cax)
            cb.set_label('Counts (log scale)')
            ax_scatter.set_xlim(xedges[0], xedges[-1])
            ax_scatter.set_ylim(yedges[0], yedges[-1])

            # mean variance overlay
            if np.issubdtype(df_xy['nan_count'].dtype, np.integer):
                med = df_xy.groupby('nan_count')['variance'].mean().sort_index()
                ax_scatter.plot(med.index.values, med.values, color='red',
                                marker='o', lw=2, ms=4, label='Mean variance')
            else:
                df_xy['bin'] = pd.cut(df_xy['nan_count'], bins=bins_x, include_lowest=True)
                med = df_xy.groupby('bin')['variance'].mean()
                centers = [iv.mid for iv in med.index.astype('interval')]
                ax_scatter.plot(centers, med.values, color='red',
                                marker='o', lw=2, ms=4, label='Mean variance')

            # smoothed max variance overlay + cutoff line
            ax_scatter.plot(xs_max, ys_smooth, color='orange', marker='.', lw=2,
                            ms=4, label='Smoothed max variance')
            ax_scatter.axvline((cutoff if cutoff is not None else x_min), color='black', linestyle=':', linewidth=1.5)
            y_text = yedges[-1]
            ax_scatter.text(x_min, y_text * 0.95, f'x={x_min:.2f}',
                            color='black', ha='left', va='top', fontsize=8,
                            bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))
            ax_scatter.legend(loc='upper right', fontsize=8)

            ax_histx.hist(x, bins=xedges, color='gray', edgecolor='black')
            ax_histx.set_xlim(ax_scatter.get_xlim())
            ax_histy.hist(y, bins=yedges, orientation='horizontal',
                          color='gray', edgecolor='black')
            ax_histy.set_ylim(ax_scatter.get_ylim())

        ax_scatter.set_xlabel('Number of NaNs (per feature)')
        ax_scatter.set_ylabel('Variance (skip NaNs)')
        ax_scatter.grid(True)
        ax_histx.tick_params(labelbottom=False, labelleft=False)
        ax_histx.set_ylabel('Count')
        ax_histy.tick_params(labelleft=False, labelbottom=False)
        ax_histy.set_xlabel('Count')
        plt.tight_layout()
        plt.show()

    # --- filter --------------------------------------------------------------
    if cutoff is not None:
        keep_mask = nan_counts <= cutoff
    else:
        keep_mask = nan_counts <= x_min
    proteins_to_keep = nan_counts[keep_mask].index
    print(f'NaN threshold (smoothed variance minimum): {x_min}')
    print(f'Keeping {keep_mask.sum()} / {len(keep_mask)} features')
    return proteins_to_keep


# Run-level identification depth and run cuts
def run_id_counts(clean, run_col='Run', qval=0.01, pg_qval=0.01):
    """Identified protein groups and peptides per run.

    Counts unique ``Protein.Group`` and ``Stripped.Sequence`` per *run_col*
    among precursors with ``Q.Value <= qval`` and ``PG.Q.Value <= pg_qval``
    (each filter applied only when its column is present). Contaminants are
    counted unless already removed from *clean*. Runs that lose every
    identification to the filters are kept with zero counts.

    Returns
    -------
    DataFrame indexed by *run_col* with ``n_protein_groups``, ``n_peptides``
    and, when present in *clean*, ``Batch`` and ``Condition``.
    """
    sub = clean
    if 'Q.Value' in sub.columns:
        sub = sub[sub['Q.Value'] <= qval]
    if 'PG.Q.Value' in sub.columns:
        sub = sub[sub['PG.Q.Value'] <= pg_qval]
    pep_col = 'Stripped.Sequence' if 'Stripped.Sequence' in sub.columns else 'Precursor.Id'
    counts = (sub.groupby(run_col)
                 .agg(n_protein_groups=('Protein.Group', 'nunique'),
                      n_peptides=(pep_col, 'nunique'))
                 .reindex(sorted(clean[run_col].unique()))
                 .fillna(0).astype(int))
    counts.index.name = run_col
    meta = [c for c in ('Batch', 'Condition') if c in clean.columns]
    if meta:
        counts = counts.join(clean.drop_duplicates(run_col).set_index(run_col)[meta])
    return counts


def id_incidence(clean, run_col='Run', feature='Protein.Group', qval=0.01, pg_qval=0.01):
    """Which run identifies which feature.

    A run identifies a feature (``Protein.Group``, ``Precursor.Id``, ...) when
    it has a precursor of it with ``Q.Value <= qval`` and ``PG.Q.Value <=
    pg_qval`` (as :func:`run_id_counts`).

    Returns ``(m, runs, features, protein)``: ``m`` a 0/1 sparse (CSC) matrix
    runs x features, the run and feature names (Index of str, runs: every
    run of *clean*, sorted), and each feature's ``Protein.Group`` (Series).
    """
    from scipy import sparse
    sub = clean
    if 'Q.Value' in sub.columns:
        sub = sub[sub['Q.Value'] <= qval]
    if 'PG.Q.Value' in sub.columns:
        sub = sub[sub['PG.Q.Value'] <= pg_qval]
    sub = sub[sub[run_col].notna() & sub[feature].notna()]
    runs = pd.Index(sorted(clean[run_col].dropna().astype(str).unique()))
    rcode, rnames = pd.factorize(sub[run_col])
    rows = runs.get_indexer(pd.Index(rnames).astype(str))[rcode]
    cols, fnames = pd.factorize(sub[feature])
    m = sparse.csc_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                          shape=(len(runs), len(fnames)))
    m.sum_duplicates()
    m.data[:] = 1
    features = pd.Index(fnames).astype(str)
    if feature == 'Protein.Group':
        protein = pd.Series(features, index=features)
    else:
        first = pd.Series(sub['Protein.Group'].to_numpy()).groupby(cols).first()
        protein = pd.Series(first.reindex(range(len(features))).astype(str).to_numpy(),
                            index=features)
    return m, runs, features, protein


def overlap_from_incidence(m, names, groups=None, chunk=8192):
    """``(fraction, shared, n)`` (see :func:`id_overlap`) of an incidence
    matrix with row *names*; *groups* ({name: group}) pools rows first."""
    from scipy import sparse
    names = pd.Index(names).astype(str)
    if groups is not None:
        g = pd.Series(groups).astype(str)
        gnames = pd.Index(sorted(set(g)))
        sel = np.flatnonzero(names.isin(g.index))
        pool = sparse.csr_matrix(
            (np.ones(len(sel), np.float32),
             (gnames.get_indexer(g.reindex(names[sel]).to_numpy()), sel)),
            shape=(len(gnames), len(names)))
        m = sparse.csc_matrix(pool @ m)
        m.data[:] = 1
        names = gnames
    # Most runs identify most features, so the incidence is dense: multiply it
    # densely, a block of features at a time (memory: runs x chunk floats).
    shared = np.zeros((len(names), len(names)))
    for start in range(0, m.shape[1], chunk):
        blk = m[:, start:start + chunk].toarray()
        shared += blk @ blk.T
    shared = shared.round().astype(np.int64)
    n = np.diag(shared).copy()
    with np.errstate(divide='ignore', invalid='ignore'):
        frac = np.where(n[None, :] > 0, shared / np.maximum(n[None, :], 1), np.nan)
    return (pd.DataFrame(frac, index=names, columns=names),
            pd.DataFrame(shared, index=names, columns=names),
            pd.Series(n, index=names))


def id_overlap(clean, groups=None, run_col='Run', feature='Protein.Group', qval=0.01,
               pg_qval=0.01):
    """Shared identifications between runs (or groups of runs).

    Identification as in :func:`id_incidence`. *groups* ({run: group}) pools
    runs: a group identifies a feature when any of its runs does; runs not in
    *groups* are left out.

    Returns ``(fraction, shared, n)``: ``shared`` (square DataFrame) counts
    the features identified in both its row and column, ``n`` (Series) the
    features of each, and ``fraction.loc[r, c] = shared.loc[r, c] / n[c]``
    is the fraction of column *c*'s features also identified in row *r* (NaN
    when *c* has none).
    """
    m, runs, _, _ = id_incidence(clean, run_col, feature, qval, pg_qval)
    return overlap_from_incidence(m, runs, groups)


def run_cut_smooth_min(values, bw_method=None, min_prominence=0.05, grid_size=512):
    """Run cut at the density valley above the lowest mode of a per-run metric.

    Run-level analogue of :func:`feature_cut_smooth_min`: the per-run metric
    (e.g. identified peptides) is smoothed with a Gaussian KDE (*bw_method*
    as in :class:`scipy.stats.gaussian_kde`; ``None`` = Scott's rule). Peaks
    with prominence below *min_prominence* x the highest density are ignored.
    With two or more peaks, the cutoff is the density minimum between the
    lowest peak (the low-identification mode) and the next one up. Runs below
    the cutoff are dropped.

    Returns
    -------
    dict with ``cutoff`` (NaN when the smoothed density is unimodal, i.e.
    nothing to cut), ``grid``, ``density`` and ``peaks`` (grid indices).
    """
    from scipy.stats import gaussian_kde
    from scipy.signal import find_peaks

    x = np.asarray(values, dtype=float)
    out = {'cutoff': np.nan, 'grid': np.array([]), 'density': np.array([]),
           'peaks': np.array([], dtype=int), 'reason': ''}
    if len(x) < 3 or np.ptp(x) == 0:
        out['reason'] = 'too few distinct runs to smooth'
        return out
    pad = 0.1 * np.ptp(x)
    grid = np.linspace(x.min() - pad, x.max() + pad, grid_size)
    dens = gaussian_kde(x, bw_method=bw_method)(grid)
    peaks, _ = find_peaks(np.r_[0, dens, 0], prominence=min_prominence * dens.max())
    peaks = peaks - 1
    out.update(grid=grid, density=dens, peaks=peaks)
    if len(peaks) < 2:
        out['reason'] = 'smoothed density is unimodal'
        return out
    lo, nxt = peaks[0], peaks[1]
    out['cutoff'] = float(grid[lo + np.argmin(dens[lo:nxt + 1])])
    return out


def run_cut_gmm(values, require_bimodal=True, random_state=0):
    """Run cut from a two-component Gaussian mixture on a per-run metric.

    Fits a 2-component :class:`sklearn.mixture.GaussianMixture` and cuts where
    the lower-mean component's weighted density stops predominating over the
    higher-mean one: the crossover of ``w_lo N(x; mu_lo, sd_lo)`` and
    ``w_hi N(x; mu_hi, sd_hi)`` between the two means. Runs below it are
    dropped. With *require_bimodal*, no cut is made unless BIC prefers two
    components over one.

    Returns
    -------
    dict with ``cutoff`` (NaN when no cut is made), ``means``, ``sds``,
    ``weights`` (lower component first), ``bic1``, ``bic2`` and ``reason``.
    """
    from scipy.stats import norm
    from sklearn.mixture import GaussianMixture

    x = np.asarray(values, dtype=float)
    out = {'cutoff': np.nan, 'means': None, 'sds': None, 'weights': None,
           'bic1': np.nan, 'bic2': np.nan, 'reason': ''}
    if len(x) < 4 or np.ptp(x) == 0:
        out['reason'] = 'too few distinct runs to fit a mixture'
        return out
    X = x.reshape(-1, 1)
    g1 = GaussianMixture(1, random_state=random_state).fit(X)
    g2 = GaussianMixture(2, n_init=5, random_state=random_state).fit(X)
    order = np.argsort(g2.means_.ravel())
    mu = g2.means_.ravel()[order]
    sd = np.sqrt(g2.covariances_.ravel()[order])
    w = g2.weights_[order]
    out.update(means=mu, sds=sd, weights=w, bic1=g1.bic(X), bic2=g2.bic(X))
    if require_bimodal and out['bic2'] >= out['bic1']:
        out['reason'] = 'BIC prefers one component'
        return out
    grid = np.linspace(mu[0], mu[1], 2001)
    lo_wins = w[0] * norm.pdf(grid, mu[0], sd[0]) > w[1] * norm.pdf(grid, mu[1], sd[1])
    if lo_wins.all() or not lo_wins.any():
        out['reason'] = 'one component predominates throughout'
        return out
    out['cutoff'] = float(grid[np.argmin(lo_wins)])  # first point the upper mode wins
    return out


# Read imputed data
def read_imputed(path, index_col=0):
    """Read a previously saved imputed CSV."""
    return pd.read_csv(path, index_col=index_col)


# Run limma via R subprocess
def run_limma(pcadf, output_tsv, condition_pattern, batches,
              input_path=None, rscript='Rscript'):
    """Run limma differential expression via ``limma.r``.

    .. deprecated::
        No longer used by :func:`proteomeio.process.run_pipeline`, which
        runs DE via :func:`run_limpa_pipeline` (``dpcDE``, weighted by
        limpa's per-cell quantification standard errors). Kept for
        manual/direct use.

    Parameters
    ----------
    pcadf : DataFrame or str
        Run × Protein matrix (or path to CSV).  Index entries should
        contain condition and batch substrings.
    output_tsv : str
        Path for the output limma results table.
    condition_pattern : str
        Substring identifying "condition A" runs (e.g. ``'Old'``).
    batches : list[str]
        Batch name substrings (each becomes a covariate).
    input_path : str or None
        Where to write the temporary input CSV (if *pcadf* is a
        DataFrame).  Defaults to ``<output_dir>/limma_input.csv``.
    rscript : str
        Path to ``Rscript`` executable.

    Returns
    -------
    limma_df : DataFrame
        Limma results with columns auto-renamed:
        ``Coef.x1`` → ``Coef.cond``, ``Coef.x2`` → ``Coef.<batch1>``, etc.
    """
    _pkg_dir = os.path.dirname(os.path.abspath(__file__))
    r_script_path = os.path.join(_pkg_dir, 'limma.r')

    if isinstance(pcadf, str):
        csv_path = pcadf
    else:
        out_dir = os.path.dirname(output_tsv) or os.getcwd()
        csv_path = input_path or os.path.join(out_dir, 'limma_input.csv')
        pcadf.to_csv(csv_path)

    cmd = [rscript, r_script_path, csv_path, output_tsv,
           condition_pattern] + list(batches)
    print(f'Running: {" ".join(cmd)}')
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f'Limma failed (exit {result.returncode})')

    coef_renames = {'Coef.x1': 'Coef.cond', 'P.value.x1': 'P.value.cond'}
    for i, b in enumerate(batches, start=2):
        coef_renames[f'Coef.x{i}'] = f'Coef.{b}'
        coef_renames[f'P.value.x{i}'] = f'P.value.{b}'

    return read_limma(output_tsv, coef_renames=coef_renames, drop_rows=['X'])


def run_limma_with_cov(pcadf, output_tsv, condition_pattern, batches,
                       extra_covariates, input_path=None, cov_path=None,
                       rscript='Rscript'):
    """Run limma with additional numeric covariates in the design matrix.

    Like :func:`run_limma` but also includes one or more continuous covariates
    (e.g. per-run missingness fraction) alongside the batch indicators.

    .. deprecated::
        No longer used by :func:`proteomeio.process.run_pipeline` — see the
        deprecation note on :func:`run_limma`. Kept for manual/direct use.

    Parameters
    ----------
    pcadf : DataFrame or str
        Run × Protein matrix (or path to CSV).
    output_tsv : str
        Path for the output limma results table.
    condition_pattern : str
        Substring identifying "condition A" runs.
    batches : list[str]
        Batch name substrings (binary indicators via grepl).
    extra_covariates : DataFrame or Series
        Per-run numeric covariates, indexed by run ID.  A Series is treated as
        a single covariate; use ``name`` attribute or ``columns`` for naming.
    input_path : str or None
        Where to write the temporary input CSV.
    cov_path : str or None
        Where to write the temporary covariates CSV.
    rscript : str
        Path to ``Rscript`` executable.

    Returns
    -------
    limma_df : DataFrame
        Limma results with columns renamed: ``Coef.x1`` → ``Coef.cond``,
        ``Coef.x2..`` → batch names, then covariate names.
    """
    _pkg_dir = os.path.dirname(os.path.abspath(__file__))
    r_script_path = os.path.join(_pkg_dir, 'limma_cov.r')

    if isinstance(extra_covariates, pd.Series):
        extra_covariates = extra_covariates.to_frame()

    if isinstance(pcadf, str):
        csv_path = pcadf
    else:
        out_dir = os.path.dirname(output_tsv) or os.getcwd()
        csv_path = input_path or os.path.join(out_dir, 'limma_cov_input.csv')
        pcadf.to_csv(csv_path)

    out_dir = os.path.dirname(output_tsv) or os.getcwd()
    cov_csv = cov_path or os.path.join(out_dir, 'limma_cov_covariates.csv')
    extra_covariates.to_csv(cov_csv)

    cmd = [rscript, r_script_path, csv_path, output_tsv,
           condition_pattern, cov_csv] + list(batches)
    print(f'Running: {" ".join(cmd)}')
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f'Limma (cov) failed (exit {result.returncode})')

    coef_renames = {'Coef.x1': 'Coef.cond', 'P.value.x1': 'P.value.cond'}
    for i, b in enumerate(batches, start=2):
        coef_renames[f'Coef.x{i}'] = f'Coef.{b}'
        coef_renames[f'P.value.x{i}'] = f'P.value.{b}'
    offset = len(batches) + 2
    for i, cn in enumerate(extra_covariates.columns, start=offset):
        coef_renames[f'Coef.x{i}'] = f'Coef.{cn}'
        coef_renames[f'P.value.x{i}'] = f'P.value.{cn}'

    return read_limma(output_tsv, coef_renames=coef_renames, drop_rows=['X'])


def limma_covariate_correct(data, limma_df, covariate_series, coef_col):
    """Subtract a continuous covariate's contribution from each run.

    For each run *r* and protein *p*:
    ``corrected[r, p] = data[r, p] - covariate[r] * limma_coef[p]``

    .. note::
        Still used by :func:`proteomeio.process.run_pipeline` for batch/
        missingness correction of the limpa-quantified matrix — this
        function itself is not deprecated. Pair it with
        :func:`propagate_batch_correction_se` to carry the coefficient's own
        uncertainty into the corrected matrix's standard errors.

    Parameters
    ----------
    data : DataFrame
        Run × Protein matrix to correct.
    limma_df : DataFrame
        Limma result containing *coef_col*.
    covariate_series : Series
        Per-run covariate values, indexed by run ID (must align with
        ``data.index``).
    coef_col : str
        Column in *limma_df* holding the per-protein covariate coefficient.

    Returns
    -------
    DataFrame
        Corrected copy of *data*.
    """
    if coef_col not in limma_df.columns:
        raise KeyError(f"'{coef_col}' not found in limma_df columns: {list(limma_df.columns)}")

    coefs = limma_df[coef_col].reindex(data.columns).fillna(0.0)
    cov_aligned = covariate_series.reindex(data.index).fillna(0.0)

    # outer product: runs × proteins  →  subtract
    correction = np.outer(cov_aligned.values, coefs.values)
    # A new frame, not a write into .values (read-only under pandas >= 3).
    return pd.DataFrame(data.to_numpy(dtype=float) - correction,
                        index=data.index, columns=data.columns)


def run_limma_multicond_cov(pcadf, output_tsv, conditions, reference_condition,
                            extra_covariates, condition_patterns=None,
                            input_path=None, cov_path=None, rscript='Rscript'):
    """Multicondition limma with a reference level and continuous covariates.

    Builds a design matrix with one binary indicator per non-reference
    condition plus the supplied continuous covariates.  The result contains
    per-protein coefficients named ``Coef.<cond>`` for each condition and
    ``Coef.<covariate>`` for each covariate.

    .. deprecated::
        No longer used by :func:`proteomeio.process.run_pipeline` — see the
        deprecation note on :func:`run_limma`; :func:`run_limpa_pipeline` is
        its direct replacement (same reference-level + covariate design,
        but fit with ``dpcDE`` on limpa-quantified data). Kept for
        manual/direct use.

    Parameters
    ----------
    pcadf : DataFrame
        Run × Protein matrix.
    output_tsv : str
        Path for the output limma results TSV.
    conditions : list[str]
        Non-reference condition labels in desired order.  These become the
        output column names (``Coef.<label>``).
    reference_condition : str
        Reference condition label (passed to R for logging/validation).
    extra_covariates : DataFrame or Series
        Per-run numeric covariates indexed by run ID.
    condition_patterns : list[str] or None
        Grep patterns used by R to identify each condition's runs.  Must
        be the same length as *conditions* and in the same order.  If
        omitted, *conditions* are used as patterns directly.

        Use this when condition names are ambiguous substrings of run IDs.
        For example, if the RunID format embeds a ``Batch_Condition`` token
        (e.g. ``run_name-all|Combo``), pass ``condition_patterns=['all|AGX51',
        'all|VITE', 'all|Combo']`` so each pattern uniquely identifies one
        condition without overlapping others.
    input_path, cov_path : str or None
        Paths for temporary CSV files.
    rscript : str
        Path to the ``Rscript`` executable.

    Returns
    -------
    DataFrame
        Limma results with columns renamed:
        ``Coef.x1`` → ``Coef.<conditions[0]>``, …, then covariate names.
    """
    _pkg_dir = os.path.dirname(os.path.abspath(__file__))
    r_script_path = os.path.join(_pkg_dir, 'limma_multicond_cov.r')

    if isinstance(extra_covariates, pd.Series):
        extra_covariates = extra_covariates.to_frame()

    out_dir = os.path.dirname(output_tsv) or os.getcwd()
    os.makedirs(out_dir, exist_ok=True)

    if isinstance(pcadf, str):
        csv_path = pcadf
    else:
        csv_path = input_path or os.path.join(out_dir, 'limma_multicond_cov_input.csv')
        pcadf.to_csv(csv_path)

    cov_csv = cov_path or os.path.join(out_dir, 'limma_multicond_cov_covariates.csv')
    extra_covariates.to_csv(cov_csv)

    # Use explicit patterns if provided, otherwise fall back to condition labels
    patterns = list(condition_patterns) if condition_patterns is not None else list(conditions)

    cmd = ([rscript, r_script_path, csv_path, output_tsv,
            reference_condition, cov_csv]
           + patterns)
    print(f'Running: {" ".join(cmd)}')
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f'Limma multicond_cov failed (exit {result.returncode})')

    # write.fit names columns after design-matrix row names, i.e. Coef.<pattern>.
    # Rename Coef.<pattern> → Coef.<label> so callers use short condition names.
    coef_renames = {}
    for pattern, cond in zip(patterns, conditions):
        coef_renames[f'Coef.{pattern}'] = f'Coef.{cond}'
        coef_renames[f'P.value.{pattern}'] = f'P.value.{cond}'
        coef_renames[f't.{pattern}'] = f't.{cond}'
        coef_renames[f'adj.P.Val.{pattern}'] = f'adj.P.Val.{cond}'
    for cn in extra_covariates.columns:
        coef_renames[f'Coef.{cn}'] = f'Coef.{cn}'     # already correct; no-op

    return read_limma(output_tsv, coef_renames=coef_renames, drop_rows=['X'])


# Read existing limma results
def read_limma(path, coef_renames=None, exclude_proteins=None,
               drop_rows=None, sep='\t', index_col=0):
    """Read limma results and optionally rename coefficient columns.

    Parameters
    ----------
    path : str
        Path to limma TSV.
    coef_renames : dict or None
        ``{old_name: new_name}`` for column renaming.
    exclude_proteins : set or list or None
        Protein IDs to drop.
    drop_rows : list or None
        Index labels to drop (e.g. ``['X']`` for R artefact row).

    Returns
    -------
    DataFrame
    """
    df = pd.read_csv(path, sep=sep, index_col=index_col)
    if coef_renames:
        df.rename(columns=coef_renames, inplace=True)
    if exclude_proteins:
        df = df.loc[~df.index.astype(str).isin(set(exclude_proteins))]
    if drop_rows:
        df = df.drop(drop_rows, errors='ignore')
    return df


# Multi-condition limma: each condition (timepoint) vs mean of all others
def run_limma_multicond(pcadf, output_dir, conditions, batches,
                        input_path=None, rscript='Rscript'):
    """Run multi-condition limma using ``limma_multicond.r``.

    One R call, one contrast per condition (focal vs mean of all others).
    Writes one TSV per condition to *output_dir*.

    .. deprecated::
        No longer used by :func:`proteomeio.process.run_pipeline` — see the
        deprecation note on :func:`run_limma`. Kept for manual/direct use.

    Parameters
    ----------
    pcadf : DataFrame
        Run × Protein matrix.  Index must contain condition and batch
        substrings so the R script can build indicator vectors.
    output_dir : str
        Directory where per-condition TSV files are written.
    conditions : list[str]
        Condition (timepoint) name substrings in the same order you want
        results, e.g. ``['3W', '8W', '6M', '12M', '15M']``.
    batches : list[str]
        Batch name substrings used as covariates.
    input_path : str or None
        Path for the temporary input CSV.  Defaults to
        ``<output_dir>/limma_multicond_input.csv``.
    rscript : str
        Path to ``Rscript`` executable.

    Returns
    -------
    dict[str, DataFrame]
        ``{condition: limma_df}`` — one results table per condition,
        with columns renamed to ``Coef.cond``, ``P.value.cond``,
        ``adj.P.Val.cond``.
    """
    _pkg_dir = os.path.dirname(os.path.abspath(__file__))
    r_script_path = os.path.join(_pkg_dir, 'limma_multicond.r')

    os.makedirs(output_dir, exist_ok=True)
    csv_path = input_path or os.path.join(output_dir, 'limma_multicond_input.csv')
    pcadf.to_csv(csv_path)

    cmd = ([rscript, r_script_path, csv_path, output_dir]
           + list(conditions)
           + ['BATCHES']
           + list(batches))
    print(f'Running: {" ".join(cmd)}')
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f'Limma multicond failed (exit {result.returncode})')

    results = {}
    for cond in conditions:
        tsv = os.path.join(output_dir, f'limma_{cond}.tsv')
        if not os.path.exists(tsv):
            print(f'Warning: output not found for {cond}: {tsv}')
            continue
        df = read_limma(tsv, drop_rows=['X'])
        # Normalize naming for easier downstream handling
        renames = {}
        for col in df.columns:
            # coefficient rename
            if col.startswith('Coef.') and not any(b in col for b in batches):
                renames[col] = 'Coef.cond'
            # raw p-value may appear as "P.value" or "P.value.x1" etc
            if col.lower().startswith('p.value') and not any(b in col for b in batches):
                renames[col] = 'P.value.cond'
            # adjusted p-value similarly
            if col.lower().startswith('adj.p.val') and not any(b in col for b in batches):
                renames[col] = 'adj.P.Val.cond'
        df.rename(columns=renames, inplace=True)
        # ensure adjusted p-value column exists by computing BH-FDR if needed
        if 'adj.P.Val.cond' not in df.columns and 'P.value.cond' in df.columns:
            # compute adjusted p-values while ignoring NaNs
            raw = df['P.value.cond']
            valid = raw.notna()
            adj = pd.Series(index=df.index, dtype=float)
            try:
                from statsmodels.stats.multitest import multipletests
                adj_vals = multipletests(raw[valid].values, method='fdr_bh')[1]
            except ImportError:
                import numpy as _np
                pvals = raw[valid].values
                m = len(pvals)
                order = _np.argsort(pvals)
                ranks = _np.empty(m, int)
                ranks[order] = _np.arange(1, m+1)
                bh = pvals * m / ranks
                adj_vals = _np.minimum.accumulate(bh[::-1])[::-1]
            adj.loc[valid] = adj_vals
            df['adj.P.Val.cond'] = adj
        results[cond] = df
    return results


# Limma-based batch correction (subtracting per-batch coefficient offsets)
def limma_batch_correct(imputed, limma_df, coef_prefix='Coef.'):
    """Subtract per-batch limma coefficients from imputed data.

    .. deprecated::
        No longer used by :func:`proteomeio.process.run_pipeline`, which
        uses :func:`limma_covariate_correct` (paired with
        :func:`propagate_batch_correction_se`) on the limpa-quantified
        matrix instead. Kept for manual/direct use.

    Parameters
    ----------
    imputed : DataFrame
        Run × Protein imputed matrix (index contains batch tokens).
    limma_df : DataFrame
        Limma result with coefficient columns named ``Coef.<batch>``.
    coef_prefix : str
        Prefix identifying batch coefficient columns.

    Returns
    -------
    DataFrame
        Batch-corrected copy of *imputed*.
    """
    corrected = imputed.copy()
    coef_cols = [c for c in limma_df.columns
                 if isinstance(c, str) and c.startswith(coef_prefix)
                 and not c.endswith('cond')]

    if not coef_cols:
        return corrected

    coef_df = limma_df[coef_cols]
    for coef in coef_cols:
        tag = coef.split(coef_prefix)[-1]

        # For each protein, reference this batch to the mean of the other
        # *available* (non-NaN) batch coefficients. If either side is NaN,
        # do not correct (diff=0).
        others = [c for c in coef_cols if c != coef]
        if others:
            other_mean = coef_df[others].mean(axis=1, skipna=True)
            other_mean = other_mean.where(coef_df[others].notna().any(axis=1), np.nan)
        else:
            other_mean = pd.Series(np.nan, index=coef_df.index)

        diff = coef_df[coef] - other_mean
        diff = diff.where(coef_df[coef].notna() & other_mean.notna(), 0.0)
        diff_aligned = diff.reindex(corrected.columns).fillna(0.0)
        mask_rows = corrected.index.astype(str).str.contains(tag, na=False)
        if mask_rows.any():
            corrected.loc[mask_rows] = corrected.loc[mask_rows].add(
                -diff_aligned, axis='columns'
            )
    return corrected


# ---------------------------------------------------------------------------
## limpa: quantification + differential expression with propagated SEs
# ---------------------------------------------------------------------------

def run_limpa_pipeline(report_path, output_dir, contrast_groups, rscript='Rscript'):
    """Run limpa quantification and DE via ``limpa_pipeline.r`` (one subprocess).

    Quantification also saves the protein-level EList as
    ``output_dir/y_protein.rds``. Passing that ``.rds`` as *report_path* runs
    DE only (on the saved quantification); passing no *contrast_groups*
    quantifies only. The ``protein_*``/``peptide_*`` results are returned only
    when quantification ran.

    Replaces the old imputation (:func:`iterative_impute`/:func:`knn_impute`)
    + limma (:func:`run_limma_multicond_cov`) flow. Quantification
    (``dpc``/``dpcQuant``/``dpcImpute``) runs exactly once; differential
    expression (``dpcDE``/``eBayes``) runs once per entry in
    *contrast_groups*, reusing the same quantification.

    Parameters
    ----------
    report_path : str
        Path to a **natural-scale (unlogged)** precursor-level DIA-NN report
        (``.parquet``/``.tsv``), already restricted by the caller to the
        runs/protein-groups to quantify. ``Precursor.Normalised`` is read
        (matching ``readDIANN``'s default), so that column must be present
        and unlogged.
    output_dir : str
        Directory for quantification outputs and per-group DE tables.
    contrast_groups : list[dict]
        One dict per DE design to fit, each with keys:

        ``name`` : str
            Used to name the group's output TSV (``dea_<name>.tsv``).
        ``design`` : DataFrame
            Design matrix *without* an intercept column (one is added
            automatically). Index = raw DIA-NN ``Run`` names (must match
            the report's ``Run`` column — not the pipeline's synthesized
            ``RunID``). Columns = condition indicators / batch indicators /
            numeric covariates, already named as desired (these names
            become ``Coef.<name>`` directly, no renaming step needed).
        ``conditions`` : list[str]
            Subset of ``design.columns`` that are the focal condition
            coefficients for this group; these get ``adj.P.Val.<name>`` and
            ``SE.<name>`` columns appended.
        ``block`` : Series, optional
            Run -> block id (e.g. the MS run of each channel-sample in a
            multiplexed experiment). Passed to ``dpcDE(..., block=)`` so the
            within-block correlation is estimated and accounted for.
        ``treat_lfc`` : float, optional
            limma ``treat`` threshold (|log2 FC|); 0 / absent: ``eBayes``.
        ``p_adjust`` : str, optional
            p-value adjustment method (default ``'BH'``).
        ``contrasts`` : DataFrame, optional
            Contrast matrix, index = ``'(Intercept)'`` + ``design.columns``,
            one column per contrast. Each contrast gets
            ``Coef.``/``P.value.``/``adj.P.Val.``/``SE.``/``t.<contrast>``
            columns appended to the group's DE table; the per-coefficient
            columns of the underlying fit are kept.
    rscript : str
        Path to the ``Rscript`` executable.

    Returns
    -------
    dict
        ``protein_quant``, ``protein_se`` : DataFrame (Protein.Group x Run,
        natural log) — complete, no NaNs.
        ``protein_genes`` : DataFrame of protein annotation/QC columns
        (``NPeptides``, ``PropObs``, etc.) from ``dpcQuant``.
        ``peptide_quant``, ``peptide_se`` : DataFrame (Precursor.Id x Run,
        natural log) from ``dpcImpute`` — not consumed by
        :func:`proteomeio.process.run_pipeline`, provided for manual/ad-hoc
        per-precursor inspection.
        ``dea`` : ``dict[name, DataFrame]`` — one entry per *contrast_groups*
        item, with columns ``Coef.<coef>``/``P.value.<coef>``/``t.<coef>``
        per design column, plus ``adj.P.Val.<cond>``/``SE.<cond>`` for each
        of that group's ``conditions``.
    """
    _pkg_dir = os.path.dirname(os.path.abspath(__file__))
    r_script_path = os.path.join(_pkg_dir, 'limpa_pipeline.r')

    os.makedirs(output_dir, exist_ok=True)
    dea_dir = os.path.join(output_dir, 'dea')
    os.makedirs(dea_dir, exist_ok=True)

    manifest_rows = []
    for group in contrast_groups:
        name = group['name']
        design = group['design']
        conditions = group['conditions']
        design_csv = os.path.join(output_dir, f'design_{name}.csv')
        design.to_csv(design_csv)
        output_tsv = os.path.join(dea_dir, f'dea_{name}.tsv')
        row = {
            'design_csv': design_csv,
            'output_tsv': output_tsv,
            'conditions': ';'.join(conditions),
        }
        if group.get('block') is not None:
            row['block_csv'] = os.path.join(output_dir, f'block_{name}.csv')
            group['block'].rename('block').to_csv(row['block_csv'])
        if group.get('contrasts') is not None:
            row['contrasts_csv'] = os.path.join(output_dir, f'contrasts_{name}.csv')
            group['contrasts'].to_csv(row['contrasts_csv'])
        if group.get('treat_lfc'):
            row['treat_lfc'] = float(group['treat_lfc'])
        if group.get('p_adjust'):
            row['p_adjust'] = str(group['p_adjust'])
        manifest_rows.append(row)
    manifest_cols = ['design_csv', 'output_tsv', 'conditions']
    manifest_cols += [c for c in ('block_csv', 'contrasts_csv', 'treat_lfc', 'p_adjust')
                      if any(c in r for r in manifest_rows)]
    manifest = pd.DataFrame(manifest_rows, columns=manifest_cols)
    manifest_csv = os.path.join(output_dir, 'manifest.csv')
    manifest.to_csv(manifest_csv, index=False)

    cmd = [rscript, r_script_path, report_path, output_dir, manifest_csv]
    print(f'Running: {" ".join(cmd)}')
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f'limpa_pipeline.r failed (exit {result.returncode})')

    dea = {}
    for group in contrast_groups:
        name = group['name']
        output_tsv = os.path.join(dea_dir, f'dea_{name}.tsv')
        dea[name] = read_limma(output_tsv, drop_rows=['X'])
    if str(report_path).endswith(('.rds', '.csv')):
        return {'dea': dea}

    read = lambda f: pd.read_csv(os.path.join(output_dir, f), index_col=0)  # noqa: E731
    return {
        'protein_quant': read('protein_quant.csv').T,
        'protein_se': read('protein_se.csv').T,
        'protein_genes': read('protein_genes.csv'),
        'peptide_quant': read('precursor_impute.csv').T,
        'peptide_se': read('precursor_se.csv').T,
        'dea': dea,
    }


def propagate_batch_correction_se(se_df, coef_se, covariate_series):
    """Inflate per-cell standard errors after subtracting a covariate's effect.

    When :func:`limma_covariate_correct`-style residual subtraction removes
    ``covariate[r] * coef[p]`` from ``data[r, p]``, the coefficient itself
    carries its own uncertainty. This adds that uncertainty back into the
    per-cell SE so it isn't silently dropped by the correction:
    ``se_new[r, p] = sqrt(se_old[r, p]**2 + (covariate[r] * coef_se[p])**2)``.

    Parameters
    ----------
    se_df : DataFrame
        Run x Protein standard-error matrix to inflate (e.g. limpa's
        ``protein_se``).
    coef_se : Series
        Per-protein standard error of the covariate's coefficient (e.g. a
        ``SE.<covariate>`` column from a limpa DE result), indexed by
        protein.
    covariate_series : Series
        Per-run covariate values, indexed by run ID (must align with
        ``se_df.index``).

    Returns
    -------
    DataFrame
        Copy of *se_df* with the covariate's uncertainty propagated in.
    """
    coef_se_aligned = coef_se.reindex(se_df.columns).fillna(0.0)
    cov_aligned = covariate_series.reindex(se_df.index).fillna(0.0)

    added_variance = np.outer(cov_aligned.values ** 2, coef_se_aligned.values ** 2)
    return pd.DataFrame(np.sqrt(se_df.to_numpy(dtype=float) ** 2 + added_variance),
                        index=se_df.index, columns=se_df.columns)


def run_limpa_mds(quant, se, output_csv, top=500, rscript='Rscript'):
    """SE-weighted MDS ("leading z-statistic") coordinates via ``limpa_mds.r``.

    Runs limpa's own ``plotMDSUsingSEs`` (``plot=FALSE``) and returns just
    the 2-D coordinates and variance-explained, so the plot itself can be
    redrawn with :func:`proteomeio.plotting.plot_mds_se`, styled consistently
    with the rest of the pipeline (batch/condition coloring, run labels).

    Distances in this MDS approximate the "leading z-statistic" between
    samples: for each pair of runs, limpa computes a per-protein
    z-statistic ``(E_i - E_j) / sqrt(SE_i**2 + SE_j**2)``, RMS-averages the
    ``top`` largest-magnitude ones, and uses that as the pairwise distance.
    Unlike ordinary PCA (:func:`proteomeio.plotting.plot_pca_3d`), this
    directly incorporates limpa's per-cell quantification uncertainty —
    poorly-quantified proteins (large SE) contribute small z-statistics and
    are naturally excluded from the "leading" set, rather than distorting
    the plot the way they can in unweighted PCA.

    Parameters
    ----------
    quant, se : DataFrame
        Run x Protein matrices (e.g. limpa's ``protein_quant``/``protein_se``,
        or a batch/missingness-corrected pair from
        :func:`limma_covariate_correct`/:func:`propagate_batch_correction_se`).
        Any consistent log scale works — the z-statistic is a ratio of
        squared differences to squared SEs, so a common log-base rescaling
        of both cancels out. Must have at least 3 runs.
    output_csv : str
        Path for the coordinates CSV written by the R script.
    top : int
        Number of top (largest z-statistic) proteins used per pairwise
        sample comparison (limpa's own default is 500).
    rscript : str
        Path to the ``Rscript`` executable.

    Returns
    -------
    DataFrame
        Indexed by Run, columns ``dim1``, ``dim2``, ``var_explained_1``,
        ``var_explained_2``.
    """
    _pkg_dir = os.path.dirname(os.path.abspath(__file__))
    r_script_path = os.path.join(_pkg_dir, 'limpa_mds.r')

    out_dir = os.path.dirname(output_csv) or os.getcwd()
    os.makedirs(out_dir, exist_ok=True)
    quant_csv = os.path.join(out_dir, os.path.splitext(os.path.basename(output_csv))[0] + '_quant_input.csv')
    se_csv    = os.path.join(out_dir, os.path.splitext(os.path.basename(output_csv))[0] + '_se_input.csv')
    # R (and limpa's EList convention) expects rows=proteins, columns=runs —
    # the transpose of Python's Run x Protein convention.
    quant.T.to_csv(quant_csv)
    se.T.to_csv(se_csv)

    cmd = [rscript, r_script_path, quant_csv, se_csv, output_csv, str(top)]
    print(f'Running: {" ".join(cmd)}')
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f'limpa_mds.r failed (exit {result.returncode})')

    coords = pd.read_csv(output_csv, index_col=0)
    return coords.rename(columns={
        'var.explained.1': 'var_explained_1',
        'var.explained.2': 'var_explained_2',
    })


# ---------------------------------------------------------------------------
## Multiplexed (SILAC / plexDIA) reports
# ---------------------------------------------------------------------------
# DIA-NN run with --channels writes one row per (Run, Channel) for every
# precursor, with the channel name in ``Channel`` and a channel-level
# ``Channel.Q.Value``. Label-free reports carry an empty ``Channel`` column.

_CHANNEL_ORDER = ['L', 'M', 'H']
CHANNEL_SEP = '#'


def detect_channels(df):
    """Return the channel names in a DIA-NN report, ``[]`` when label-free.

    Standard SILAC names are ordered L, M, H; anything else follows in
    alphabetical order. The report is multiplexed when this returns two or
    more channels.
    """
    if 'Channel' not in df.columns:
        return []
    found = [c for c in pd.Series(df['Channel'].dropna().astype(str).unique())
             if c.strip()]
    known = [c for c in _CHANNEL_ORDER if c in found]
    return known + sorted(c for c in found if c not in known)


def _log_pivot(df, row_col, value_col):
    """Pivot log(value) to a row_col x Run matrix, NaN for missing / <= 0."""
    sub = df.loc[df[value_col] > 0, [row_col, 'Run', value_col]]
    sub = sub.drop_duplicates([row_col, 'Run'])
    return np.log(sub.pivot(index=row_col, columns='Run', values=value_col))


def _median_centre_shift(logmat):
    """Per-run shift = median over rows of (value - row mean), skipping NaNs."""
    centred = logmat.sub(logmat.mean(axis=1), axis=0)
    return centred.median(axis=0, skipna=True)


def normalize_to_channel(df, channel, channel_qval=0.01,
                         base_col='Precursor.Quantity'):
    """Normalise every channel of each run using one reference channel only.

    For a spike-in (or otherwise constant) reference channel. The per-run
    shift is the median, over the reference channel's precursors passing
    *channel_qval*, of ``log ref[p, run] - mean_runs log ref[p, :]``. One
    shift per run is then applied to **all** channels of that run, so the
    ratios between channels within a run are untouched.

    The precursor quantity is rebuilt from the un-normalised *base_col*
    (``Precursor.Quantity``) and written to ``Precursor.Normalised``, which
    the rest of the pipeline reads, so this reference-channel normalisation
    replaces DIA-NN's own. ``PG.MaxLFQ`` (used for QC only) gets its own
    shift computed the same way from the reference channel's protein groups.

    Returns
    -------
    df : DataFrame
        Copy with ``Precursor.Normalised`` and ``PG.MaxLFQ`` replaced.
    shifts : DataFrame
        Per-run natural-log shifts (columns ``precursor``, ``protein``) that
        were subtracted.
    """
    ref = df[df['Channel'].astype(str) == channel]
    if 'Channel.Q.Value' in ref.columns:
        ref = ref[ref['Channel.Q.Value'] <= channel_qval]
    if ref.empty:
        raise ValueError(f'normalize_channel {channel!r}: no rows pass Channel.Q.Value '
                         f'<= {channel_qval} (channels present: {detect_channels(df)})')

    prec_shift = _median_centre_shift(_log_pivot(ref, 'Precursor.Id', base_col))
    out = df.copy()
    run_shift = out['Run'].map(prec_shift)
    missing = out.loc[run_shift.isna(), 'Run'].unique().tolist()
    if missing:
        print(f'  normalize_to_channel: no {channel!r} precursors in {len(missing)} run(s) '
              f'({missing[:3]}); those runs are left unshifted.')
    out['Precursor.Normalised'] = out[base_col] * np.exp(-run_shift.fillna(0.0))

    pg_shift = pd.Series(0.0, index=prec_shift.index)
    if 'PG.MaxLFQ' in out.columns:
        pg_shift = _median_centre_shift(_log_pivot(ref, 'Protein.Group', 'PG.MaxLFQ'))
        out['PG.MaxLFQ'] = out['PG.MaxLFQ'] * np.exp(-out['Run'].map(pg_shift).fillna(0.0))

    shifts = pd.DataFrame({'precursor': prec_shift, 'protein': pg_shift})
    shifts.index.name = 'Run'
    print(f'  Normalised on channel {channel!r}: per-run precursor shift range '
          f'{prec_shift.min():+.3f} .. {prec_shift.max():+.3f} (natural log)')
    return out, shifts


def split_channels(df, channels=None, channel_qval=0.01):
    """Turn a multiplexed report into a per-channel-sample report.

    Keeps the requested *channels* (default: all), drops rows failing
    ``Channel.Q.Value <= channel_qval``, and rewrites ``Run`` to
    ``"{Run}#{Channel}"`` so every downstream step (QC matrix, limpa's
    ``readDIANN``, design matrices) treats each channel of each MS run as its
    own sample. The original run name is kept in ``MS.Run``.
    """
    channels = channels or detect_channels(df)
    out = df[df['Channel'].astype(str).isin(channels)].copy()
    if 'Channel.Q.Value' in out.columns and channel_qval is not None:
        n0 = len(out)
        out = out[out['Channel.Q.Value'] <= channel_qval]
        print(f'  Channel.Q.Value <= {channel_qval}: kept {len(out)}/{n0} channel rows')
    out['Channel'] = out['Channel'].astype(str)
    out['MS.Run'] = out['Run']
    out['Run'] = out['Run'].astype(str) + CHANNEL_SEP + out['Channel']
    return out


_SUM_QUAN_COLS = ['Precursor.Normalised', 'Precursor.Quantity']
_MIN_Q_COLS = ['Q.Value', 'Lib.Q.Value', 'Lib.PG.Q.Value', 'PG.Q.Value',
               'Global.Q.Value', 'Global.PG.Q.Value', 'Channel.Q.Value']


def sum_channels_report(df, channels, precursor_key='Precursor.Id'):
    """Collapse a multiplexed report to a label-free-shaped total-protein report.

    For each (Run, precursor) the unlogged ``Precursor.Normalised`` and
    ``Precursor.Quantity`` are summed over *channels*, counting a channel
    that is absent or zero as 0. No ``Channel.Q.Value`` filter is applied
    (that only applies to the per-channel analysis); the usual precursor-level
    Q-value filters still apply downstream via :func:`cleanreport`.
    ``PG.MaxLFQ`` is summed per (Run, Protein.Group) over the channels, so it
    stays a valid QC-stage protein quantity.

    Parameters
    ----------
    df : DataFrame
        Multiplexed DIA-NN report (after optional
        :func:`normalize_to_channel`).
    channels : list[str]
        Channels to add together (e.g. ``['M', 'H']`` for pulsed SILAC).
    precursor_key : str
        Column identifying the same precursor across channels. DIA-NN's
        ``Precursor.Id`` is expected to be channel-agnostic (the channel
        lives in ``Channel``); a ValueError is raised when no precursor is
        seen in more than one channel of a run, which means it is not.

    Returns
    -------
    DataFrame
        One row per (Run, precursor), ``Channel`` set to ``''``; other
        columns are taken from the row of the first summed channel present.
    """
    sub = df[df['Channel'].astype(str).isin(channels)].copy()
    missing = sorted(set(channels) - set(sub['Channel'].astype(str).unique()))
    if missing:
        raise ValueError(f'sum_channels {missing} not found in the report '
                         f'(channels present: {detect_channels(df)})')
    key = ['Run', precursor_key]
    if len(channels) > 1:
        n_ch = sub.groupby(key)['Channel'].nunique()
        if (n_ch > 1).sum() == 0:
            raise ValueError(
                f'No {precursor_key!r} occurs in more than one channel of a run, so it '
                'looks channel-specific and channels cannot be matched for summing. '
                'Pass precursor_key= a channel-agnostic column.')

    # Deterministic representative row: the first summed channel (in the
    # order given) present for that precursor. Precursor.Mz etc. then come
    # from one consistent channel, which contaminant matching relies on.
    order = {c: i for i, c in enumerate(channels)}
    sub['_ch_order'] = sub['Channel'].astype(str).map(order)
    sub = sub.sort_values(key + ['_ch_order'], kind='stable')

    quan = [c for c in _SUM_QUAN_COLS if c in sub.columns]
    sums = (sub[quan].fillna(0).clip(lower=0)
            .groupby([sub[k] for k in key], sort=False).sum()) if quan else None
    qmin = sub.groupby(key, sort=False)[[c for c in _MIN_Q_COLS if c in sub.columns]].min()

    out = sub.drop_duplicates(key).set_index(key)
    if sums is not None:
        out[quan] = sums.reindex(out.index)
    out[qmin.columns] = qmin.reindex(out.index)

    if 'PG.MaxLFQ' in sub.columns:
        pg = (sub.drop_duplicates(['Run', 'Protein.Group', 'Channel'])
                 .assign(_pg=lambda d: d['PG.MaxLFQ'].fillna(0).clip(lower=0))
                 .groupby(['Run', 'Protein.Group'])['_pg'].sum())
        out = out.reset_index()
        out['PG.MaxLFQ'] = pd.MultiIndex.from_frame(out[['Run', 'Protein.Group']]).map(pg)
    else:
        out = out.reset_index()

    out['Channel'] = ''
    out = out.drop(columns='_ch_order')
    print(f'  Summed channels {"+".join(channels)}: {len(sub)} channel rows -> '
          f'{len(out)} precursor rows')
    return out


def _logsumexp_with_se(logs, ses):
    """log(sum(exp(x_i))) and its delta-method SE for aligned DataFrames."""
    import warnings as _warnings
    stacked = np.stack([l.values for l in logs])
    with _warnings.catch_warnings():
        _warnings.simplefilter('ignore', RuntimeWarning)    # all-NaN cells
        mx = np.nanmax(stacked, axis=0)
    w = np.exp(stacked - mx)
    total = w.sum(axis=0)
    val = mx + np.log(total)
    w = w / total
    var = np.nansum(np.stack([(wi * s.values) ** 2 for wi, s in zip(w, ses)]), axis=0)
    return val, np.sqrt(var)


def _mask_unobserved(quant, se, observed, use_imputed, who):
    """NaN out cells of *quant*/*se* not measured (see :func:`fraction_new`)."""
    if use_imputed:
        return quant, se
    if observed is None:
        raise ValueError(f'{who}: pass observed= (True where a protein was measured '
                         'in a channel-sample) so imputed values are excluded, or '
                         'use_imputed=True to use them.')
    obs = (observed.reindex(index=quant.index, columns=quant.columns)
                   .fillna(False).astype(bool))
    return quant.where(obs), se.where(obs)


def _combine_channels(quant, se, samples, chs, who):
    """MS run x Protein log quantity (and SE) of channels *chs* added together.

    A cell is NaN when any of *chs* is NaN for that run and protein.
    """
    samples = samples.reindex(quant.index)
    logs, ses = [], []
    for ch in chs:
        idx = samples.index[samples['Channel'] == ch]
        if len(idx) == 0:
            raise ValueError(f'{who}: channel {ch!r} not in the quantified samples')
        runs = samples.loc[idx, 'MS.Run']
        logs.append(quant.loc[idx].set_axis(runs, axis=0))
        ses.append(se.loc[idx].set_axis(runs, axis=0))
    common = logs[0].index
    for l in logs[1:]:
        common = common.intersection(l.index)
    logs = [l.loc[common] for l in logs]
    ses = [s.loc[common] for s in ses]
    if len(logs) == 1:
        return logs[0], ses[0]
    v, s = _logsumexp_with_se(logs, ses)
    return (pd.DataFrame(v, index=common, columns=quant.columns),
            pd.DataFrame(s, index=common, columns=quant.columns))


def fraction_new(quant, se, samples, new, old, observed=None, use_imputed=False):
    """Fraction of newly synthesised protein, new / (new + old), per MS run.

    By default only measured values are used: a (run, protein) fraction is
    computed only when the protein was observed in every *new* and *old*
    channel of that run, and is NaN otherwise. limpa's quantification is
    complete (no NaNs), so without this mask a protein missing from one or
    both channels gets a fraction from imputed values — where both are
    imputed these sit near 0.5 and bias turnover toward that value.

    Parameters
    ----------
    quant, se : DataFrame
        Channel-sample x Protein matrices (natural log) and their SEs, e.g.
        the per-channel limpa quantification.
    samples : DataFrame
        Indexed like ``quant``, with ``MS.Run`` and ``Channel`` columns.
    new, old : str or list[str]
        Channel(s) holding new / pre-existing protein (pulsed SILAC: new =
        ``'H'``, old = ``'M'``). Several channels on one side are added on
        the natural scale (all of them must be observed).
    observed : DataFrame of bool or None
        Indexed like ``quant`` (channel-sample x Protein), ``True`` where the
        protein was actually measured — e.g. ``~results['missing_mask']`` from
        the per-channel pipeline results. Missing cells count as unobserved.
        Required unless ``use_imputed=True``.
    use_imputed : bool
        ``True``: use the quantification as-is, imputed values included, and
        ignore *observed*.

    Returns
    -------
    frac, frac_se : DataFrame
        MS run x Protein (NaN where not computed). With
        ``r = log(new) - log(old)`` (SE
        ``sqrt(se_new**2 + se_old**2)``, treating channel quantifications as
        independent), ``frac = 1 / (1 + exp(-r))`` and
        ``frac_se = frac * (1 - frac) * se_r``. Any per-run shift common to
        both channels (batch, loading, normalisation) cancels in ``r``.
    """
    new = [new] if isinstance(new, str) else list(new)
    old = [old] if isinstance(old, str) else list(old)
    quant, se = _mask_unobserved(quant, se, observed, use_imputed, 'fraction_new')
    ln, sn = _combine_channels(quant, se, samples, new, 'fraction_new')
    lo, so = _combine_channels(quant, se, samples, old, 'fraction_new')
    runs = ln.index.intersection(lo.index)
    r = ln.loc[runs] - lo.loc[runs]
    r_se = np.sqrt(sn.loc[runs] ** 2 + so.loc[runs] ** 2)
    frac = 1.0 / (1.0 + np.exp(-r))
    frac_se = frac * (1.0 - frac) * r_se
    frac.index.name = frac_se.index.name = 'MS.Run'
    return frac, frac_se


def _fit_one_turnover(t, f, s, absolute_sigma):
    if len(np.unique(t)) == 1:
        return _fit_single_time(float(t[0]), f, s, absolute_sigma)
    from scipy.optimize import curve_fit
    pos = (t > 0) & (f > 0) & (f < 1)
    k0 = np.median(-np.log1p(-f[pos]) / t[pos]) if pos.any() else 1.0 / np.median(t[t > 0])
    model = lambda tt, k: 1.0 - np.exp(-k * tt)
    popt, pcov = curve_fit(model, t, f, p0=[max(k0, 1e-6)], sigma=s,
                           absolute_sigma=absolute_sigma, bounds=(0, np.inf))
    k = float(popt[0])
    k_se = float(np.sqrt(pcov[0, 0])) if np.isfinite(pcov[0, 0]) else np.nan
    resid = (f - model(t, k)) / s
    return k, k_se, float(np.sum(resid ** 2))


def _fit_single_time(t, f, s, absolute_sigma):
    """Closed-form :func:`_fit_one_turnover` when every point has pulse time *t*.

    The weighted least-squares fitted value is the inverse-variance weighted
    mean ``f_bar``, so ``k = -ln(1 - f_bar) / t`` and, by the delta method,
    ``k_se = se(f_bar) / ((1 - f_bar) t)``. ``se(f_bar)`` is ``1/sqrt(sum w)``,
    scaled by the residual scatter (``rss / (n - 1)``) unless
    *absolute_sigma* — the same convention as ``curve_fit``.
    """
    if t <= 0:
        raise ValueError('single pulse time must be > 0')
    w = 1.0 / s ** 2
    sw = w.sum()
    fbar = float((w * f).sum() / sw)
    rss = float((w * (f - fbar) ** 2).sum())
    if fbar >= 1:
        raise ValueError('weighted mean fraction new >= 1; k unbounded')
    if fbar <= 0:                                   # k bounded at 0
        return 0.0, np.nan, float((w * f ** 2).sum())
    var = 1.0 / sw
    if not absolute_sigma:
        if len(f) < 2:
            return -np.log1p(-fbar) / t, np.nan, rss
        var *= rss / (len(f) - 1)
    return -np.log1p(-fbar) / t, float(np.sqrt(var) / ((1.0 - fbar) * t)), rss


def fit_turnover(frac, frac_se, time, condition, min_points=3, min_times=1,
                 absolute_sigma=False, min_se=1e-3):
    """Fit steady-state first-order turnover per protein and condition.

    Model: ``fraction_new(t) = 1 - exp(-k t)`` (label incorporation at a
    constant protein level), fitted by weighted non-linear least squares
    (weights ``1 / frac_se**2``) with ``k >= 0``. ``k`` is the apparent
    turnover rate in inverse units of *time*; it includes dilution by
    growth, so for dividing cells ``k_deg = k - k_growth``.

    The curve passes through the origin, so one pulse time is enough: with a
    single time the fit has the closed form ``k = -ln(1 - f_bar) / t``
    (``f_bar`` the inverse-variance weighted mean fraction new); the
    replicates at that time then only inform ``k``'s SE, and the shape of
    the curve is assumed rather than tested.

    Parameters
    ----------
    frac, frac_se : DataFrame
        MS run x Protein, from :func:`fraction_new`.
    time, condition : Series
        Per-MS-run pulse time and biological condition.
    min_points : int
        Minimum finite points (runs) per protein/condition for a fit.
    min_times : int
        Minimum distinct pulse times among those points, at least one of
        them > 0. Default 1 (single-time-point designs); 2 requires a
        time course.
    absolute_sigma : bool
        ``False`` (default): k's SE is scaled by the residual scatter about
        the curve. ``True``: SE from ``frac_se`` alone.
    min_se : float
        Floor on ``frac_se`` so near-0/1 fractions don't get infinite weight.

    Returns
    -------
    DataFrame
        Long format: ``Protein.Group``, ``condition``, ``k``, ``k_se``,
        ``half_life`` (``ln2 / k``), ``half_life_se``, ``n_points``, ``rss``.
    """
    import warnings as _warnings
    time = time.reindex(frac.index).astype(float)
    condition = condition.reindex(frac.index)
    rows = []
    for cond in sorted(condition.dropna().unique()):
        runs = condition.index[(condition == cond) & time.notna()]
        t_all = time.loc[runs].values
        F = frac.loc[runs].values
        S = np.maximum(frac_se.loc[runs].values, min_se)
        for j, prot in enumerate(frac.columns):
            ok = np.isfinite(F[:, j]) & np.isfinite(S[:, j])
            n = int(ok.sum())
            rec = {'Protein.Group': prot, 'condition': cond, 'n_points': n,
                   'k': np.nan, 'k_se': np.nan, 'rss': np.nan}
            t_ok = t_all[ok]
            if (n >= min_points and len(np.unique(t_ok)) >= min_times
                    and (t_ok > 0).any()):
                try:
                    with _warnings.catch_warnings():
                        _warnings.simplefilter('ignore')
                        rec['k'], rec['k_se'], rec['rss'] = _fit_one_turnover(
                            t_all[ok], F[ok, j], S[ok, j], absolute_sigma)
                except (RuntimeError, ValueError):
                    pass
            rows.append(rec)
    out = pd.DataFrame(rows)
    with np.errstate(divide='ignore', invalid='ignore'):
        out['half_life'] = np.log(2) / out['k']
        out['half_life_se'] = np.log(2) * out['k_se'] / out['k'] ** 2
    return out[['Protein.Group', 'condition', 'k', 'k_se', 'half_life',
                'half_life_se', 'n_points', 'rss']]


def _weighted_mean_by_condition(vals, ses, condition, min_points, absolute_sigma,
                                min_se=1e-3):
    """Per condition x protein inverse-variance weighted mean of *vals* over runs.

    SE is ``1/sqrt(sum w)``, scaled by the residual scatter (``rss/(n-1)``)
    unless *absolute_sigma* — the convention used by :func:`fit_turnover`.
    Returns ``(mean, se, n)`` DataFrames, condition x protein.
    """
    condition = condition.reindex(vals.index)
    means, sems, ns = {}, {}, {}
    for cond in sorted(condition.dropna().unique()):
        runs = condition.index[condition == cond]
        V = vals.loc[runs]
        W = (1.0 / np.maximum(ses.loc[runs], min_se) ** 2).where(V.notna())
        n = V.notna().sum()
        sw = W.sum()
        with np.errstate(divide='ignore', invalid='ignore'):
            m = (W * V).sum() / sw
            var = 1.0 / sw
            if not absolute_sigma:
                rss = (W * (V - m) ** 2).sum()
                var = var * rss / (n - 1)
        ok = n >= min_points
        means[cond], sems[cond], ns[cond] = m.where(ok), np.sqrt(var).where(ok), n
    return pd.DataFrame(means).T, pd.DataFrame(sems).T, pd.DataFrame(ns).T


_GROWTH_PARAMS = ['growth_rate', 'pi_stable', 'mean_k_deg', 'tau', 'outlier_frac']


def growth_mixture_pdf(k, k_se, params, k_range=None):
    """Density of turnover rates under :func:`estimate_growth_rate`'s model.

    ``k = mu + d + e``: *d* = 0 for a stable fraction ``pi_stable`` and
    exponential with mean ``mean_k_deg`` otherwise; ``e ~ N(0, k_se**2 +
    tau**2)``; plus a uniform outlier component of weight ``outlier_frac``
    over *k_range* (default: the range of *k*). *params* is a dict/Series
    with the :data:`_GROWTH_PARAMS` keys.
    """
    from scipy import stats
    k = np.asarray(k, dtype=float)
    sd = np.sqrt(np.asarray(k_se, dtype=float) ** 2 + params['tau'] ** 2)
    mu, pi, m, w = (params['growth_rate'], params['pi_stable'], params['mean_k_deg'],
                    params['outlier_frac'])
    lo, hi = k_range if k_range is not None else (np.nanmin(k), np.nanmax(k))
    stable = stats.norm.pdf(k, mu, sd)
    degrading = stats.exponnorm.pdf(k, m / sd, loc=mu, scale=sd)
    return (1 - w) * (pi * stable + (1 - pi) * degrading) + w / (hi - lo)


def _fit_growth_mixture(k, k_se, max_outlier=0.1):
    from scipy import optimize, special
    k_range = (k.min(), k.max())
    def unpack(x):
        return {'growth_rate': x[0], 'pi_stable': special.expit(x[1]),
                'mean_k_deg': np.exp(x[2]), 'tau': np.exp(x[3]),
                'outlier_frac': special.expit(x[4]) * max_outlier}
    def nll(x):
        return -np.log(np.maximum(growth_mixture_pdf(k, k_se, unpack(x), k_range),
                                  1e-300)).sum()
    spread = np.subtract(*np.quantile(k, [0.75, 0.25]))
    best = None
    for q in (0.05, 0.15, 0.3):
        x0 = [np.quantile(k, q), 0.0, np.log(max(spread, 1e-6)),
              np.log(max(np.median(k_se), 1e-6)), -2.0]
        r = optimize.minimize(nll, x0, method='L-BFGS-B',
                              bounds=[(0, None), (-8, 8), (-15, 3), (-15, 3), (-8, 8)])
        if best is None or r.fun < best.fun:
            best = r
    return unpack(best.x), float(best.fun)


def estimate_growth_rate(fits, by_condition=False, n_boot=200, ci=0.95, seed=0,
                         max_outlier=0.1):
    """Estimate the growth (dilution) rate from the distribution of turnover rates.

    At steady state every protein turns over at ``k = mu + k_deg`` with
    ``k_deg >= 0``, so the growth rate ``mu`` is the lower edge of the
    distribution of ``k``, where proteins that are not degraded pile up.
    This fits that edge by maximum likelihood, deconvolving each protein's
    measurement error: ``k_i = mu + d_i + e_i`` with ``d_i = 0`` for a stable
    fraction ``pi_stable`` and exponential (mean ``mean_k_deg``) otherwise,
    ``e_i ~ N(0, k_se_i**2 + tau**2)`` (``tau`` absorbs error beyond the
    reported SEs), and a uniform outlier component (weight <= *max_outlier*).
    The CI is a percentile bootstrap over proteins.

    The estimate is the dilution rate *implied by the labelling data*: a
    bias common to all ``k`` (e.g. a label-incorporation lag lowering every
    fraction new) shifts ``mu`` with it, so ``k_deg = k - mu`` stays
    self-consistent where a separately measured doubling time would not.
    It assumes some proteins are effectively stable; if none are, ``mu`` is
    overestimated.

    Parameters
    ----------
    fits : DataFrame
        Output of :func:`fit_turnover` (``k``, ``k_se``, ``condition``).
    by_condition : bool
        ``False`` (default): one estimate from all conditions pooled
        (condition ``'all'``; the same cells under every condition).
        ``True``: one per condition.
    n_boot : int
        Bootstrap resamples for the CI (0 to skip).
    ci : float
        Confidence level.
    seed : int
        Bootstrap RNG seed.

    Returns
    -------
    DataFrame
        One row per condition (or ``'all'``): ``growth_rate`` and its
        ``growth_rate_lo``/``_hi`` CI, ``doubling_time`` (``ln2 / mu``) with
        ``doubling_time_lo``/``_hi``, ``pi_stable``, ``mean_k_deg``, ``tau``,
        ``outlier_frac``, ``n_proteins``, ``nll``.
    """
    d = fits.dropna(subset=['k', 'k_se'])
    d = d[np.isfinite(d['k']) & np.isfinite(d['k_se'])]
    groups = (d.groupby('condition') if by_condition else [('all', d)])
    rng = np.random.default_rng(seed)
    a = (1 - ci) / 2
    rows = []
    for cond, g in groups:
        k, k_se = g['k'].to_numpy(float), g['k_se'].to_numpy(float)
        params, nll = _fit_growth_mixture(k, k_se, max_outlier)
        rec = {'condition': cond, **params, 'n_proteins': len(k), 'nll': nll}
        lo = hi = np.nan
        if n_boot:
            boot = []
            for _ in range(n_boot):
                i = rng.integers(0, len(k), len(k))
                boot.append(_fit_growth_mixture(k[i], k_se[i], max_outlier)[0]['growth_rate'])
            lo, hi = np.quantile(boot, [a, 1 - a])
        rec['growth_rate_lo'], rec['growth_rate_hi'] = lo, hi
        rows.append(rec)
    out = pd.DataFrame(rows)
    with np.errstate(divide='ignore'):
        out['doubling_time'] = np.log(2) / out['growth_rate']
        out['doubling_time_lo'] = np.log(2) / out['growth_rate_hi']
        out['doubling_time_hi'] = np.log(2) / out['growth_rate_lo']
    return out[['condition', 'growth_rate', 'growth_rate_lo', 'growth_rate_hi',
                'doubling_time', 'doubling_time_lo', 'doubling_time_hi',
                'pi_stable', 'mean_k_deg', 'tau', 'outlier_frac', 'n_proteins', 'nll']]


def turnover_rates(fits, quant, se, samples, condition, channels,
                   growth_rate=None, doubling_time=None, observed=None,
                   use_imputed=False, min_points=3, absolute_sigma=False):
    """Steady-state degradation and synthesis rates from turnover fits.

    At steady state (constant protein level P), labelling replaces the pool
    at ``k = k_deg + mu``: first-order degradation plus dilution by growth
    at rate ``mu = ln 2 / doubling_time``. Synthesis balances both, so

    - ``k_deg = k - mu`` (``deg_half_life = ln 2 / k_deg``), and
    - ``k_syn = k * P`` in units of *P* per unit time.

    ``P`` is the protein's abundance in the summed *channels* (normally the
    turnover's new + old channels, i.e. the whole pool), as the
    inverse-variance weighted mean of ``log P`` over the condition's MS runs.
    Abundance is in quantification units, so ``k_syn`` compares between
    conditions only as far as the run normalisation makes abundance
    comparable (e.g. a spike-in reference channel), and between proteins only
    as far as intensity tracks copy number. ``k_deg`` below 0 (turnover
    slower than dilution, usually within error) is kept, and its half-life
    left NaN.

    Parameters
    ----------
    fits : DataFrame
        Output of :func:`fit_turnover`.
    quant, se, samples, observed, use_imputed :
        As for :func:`fraction_new`; by default abundance also uses only runs
        where every channel in *channels* was measured.
    condition : Series
        Per-MS-run condition, as passed to :func:`fit_turnover`.
    channels : list[str]
        Channels whose sum is the protein pool, e.g. ``['M', 'H']``.
    growth_rate, doubling_time : float, dict or None
        Exponential growth rate (per unit time, same units as the pulse time)
        or doubling time; a dict gives one value per condition. Exactly one
        must be set (``0`` growth rate for non-dividing cells). Treated as
        known exactly.
    min_points : int
        Minimum runs with a measured abundance per protein/condition.
    absolute_sigma : bool
        SE convention for the abundance mean, as in :func:`fit_turnover`.

    Returns
    -------
    DataFrame
        *fits* plus ``growth_rate``, ``k_deg``, ``k_deg_se``,
        ``deg_half_life``, ``deg_half_life_se``, ``log_abundance``,
        ``log_abundance_se``, ``n_abundance``, ``k_syn``, ``log_k_syn``,
        ``log_k_syn_se`` (natural log; the ``k_syn`` SE on the log scale
        combines ``k_se/k`` and the abundance SE as independent).
    """
    if (growth_rate is None) == (doubling_time is None):
        raise ValueError('turnover_rates: give exactly one of growth_rate, doubling_time')
    conds = fits['condition'].dropna().unique()
    def _per_cond(v, name):
        if isinstance(v, dict):
            missing = [c for c in conds if c not in v]
            if missing:
                raise ValueError(f'turnover_rates: no {name} for condition(s) {missing}')
            return {c: float(v[c]) for c in conds}
        return {c: float(v) for c in conds}
    mu = (_per_cond(growth_rate, 'growth_rate') if growth_rate is not None
          else {c: np.log(2) / t for c, t in _per_cond(doubling_time, 'doubling_time').items()})

    channels = [channels] if isinstance(channels, str) else list(channels)
    quant, se = _mask_unobserved(quant, se, observed, use_imputed, 'turnover_rates')
    logp, logp_se = _combine_channels(quant, se, samples, channels, 'turnover_rates')
    m, m_se, n = _weighted_mean_by_condition(logp, logp_se, condition, min_points,
                                             absolute_sigma)
    long = (m.stack(future_stack=True).rename('log_abundance').to_frame()
             .join(m_se.stack(future_stack=True).rename('log_abundance_se'))
             .join(n.stack(future_stack=True).rename('n_abundance')))
    long.index.names = ['condition', 'Protein.Group']

    out = fits.join(long, on=['condition', 'Protein.Group'])
    out['n_abundance'] = out['n_abundance'].fillna(0).astype(int)
    out['growth_rate'] = out['condition'].map(mu)
    out['k_deg'] = out['k'] - out['growth_rate']
    out['k_deg_se'] = out['k_se']
    with np.errstate(divide='ignore', invalid='ignore'):
        pos = out['k_deg'] > 0
        out['deg_half_life'] = (np.log(2) / out['k_deg']).where(pos)
        out['deg_half_life_se'] = (np.log(2) * out['k_deg_se'] / out['k_deg'] ** 2).where(pos)
        out['log_k_syn'] = np.log(out['k']) + out['log_abundance']
        out['log_k_syn_se'] = np.sqrt((out['k_se'] / out['k']) ** 2
                                      + out['log_abundance_se'] ** 2)
    out['k_syn'] = np.exp(out['log_k_syn'])
    return out


def compare_rates(rates, pairs=None):
    """Compare degradation and synthesis rates between conditions, per protein.

    z-tests with Benjamini-Hochberg adjustment within each comparison and
    rate: degradation on the difference ``k_deg_a - k_deg_b``; synthesis on
    the log ratio ``log k_syn_a - log k_syn_b``. With the same growth rate in
    both conditions the degradation test equals :func:`compare_turnover`'s.

    Parameters
    ----------
    rates : DataFrame
        Output of :func:`turnover_rates`.
    pairs : list[tuple[str, str]] or None
        ``(focal, reference)`` pairs; default all pairs of conditions.

    Returns
    -------
    dict[str, DataFrame]
        Keyed ``'{focal}_vs_{reference}'``; indexed by protein with
        ``k_deg_<cond>``, ``deg_diff``, ``deg_diff_se``, ``deg_z``,
        ``deg_P.value``, ``deg_adj.P.Val``, ``k_syn_<cond>``,
        ``syn_log2_ratio``, ``syn_log2_ratio_se``, ``syn_z``,
        ``syn_P.value``, ``syn_adj.P.Val``.
    """
    from scipy import stats
    piv = {c: rates.pivot(index='Protein.Group', columns='condition', values=c)
           for c in ['k_deg', 'k_deg_se', 'k_syn', 'log_k_syn', 'log_k_syn_se']}
    conds = sorted(piv['k_deg'].columns)
    if pairs is None:
        pairs = [(b, a) for i, a in enumerate(conds) for b in conds[i + 1:]]
    out = {}
    for focal, ref in pairs:
        d = pd.DataFrame(index=piv['k_deg'].index)
        d[f'k_deg_{focal}'], d[f'k_deg_{ref}'] = piv['k_deg'][focal], piv['k_deg'][ref]
        d['deg_diff'] = d[f'k_deg_{focal}'] - d[f'k_deg_{ref}']
        d['deg_diff_se'] = np.sqrt(piv['k_deg_se'][focal] ** 2 + piv['k_deg_se'][ref] ** 2)
        d['deg_z'] = d['deg_diff'] / d['deg_diff_se']
        d['deg_P.value'] = 2 * stats.norm.sf(np.abs(d['deg_z']))
        d['deg_adj.P.Val'] = _bh(d['deg_P.value'])
        d[f'k_syn_{focal}'], d[f'k_syn_{ref}'] = piv['k_syn'][focal], piv['k_syn'][ref]
        ln_diff = piv['log_k_syn'][focal] - piv['log_k_syn'][ref]
        ln_se = np.sqrt(piv['log_k_syn_se'][focal] ** 2 + piv['log_k_syn_se'][ref] ** 2)
        d['syn_log2_ratio'] = ln_diff / np.log(2)
        d['syn_log2_ratio_se'] = ln_se / np.log(2)
        d['syn_z'] = ln_diff / ln_se
        d['syn_P.value'] = 2 * stats.norm.sf(np.abs(d['syn_z']))
        d['syn_adj.P.Val'] = _bh(d['syn_P.value'])
        out[f'{focal}_vs_{ref}'] = d
    return out


def _bh(p):
    """Benjamini-Hochberg adjusted p-values (NaNs passed through)."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        pv = p[ok]
        order = np.argsort(pv)
        ranked = pv[order] * len(pv) / np.arange(1, len(pv) + 1)
        adj = np.minimum.accumulate(ranked[::-1])[::-1]
        res = np.empty_like(pv)
        res[order] = np.minimum(adj, 1.0)
        out[ok] = res
    return out


def compare_turnover(fits, pairs=None):
    """Compare turnover rates between conditions, per protein.

    z-test on the difference of rates, ``z = (k_a - k_b) /
    sqrt(se_a**2 + se_b**2)``, with Benjamini-Hochberg adjustment within
    each comparison.

    Parameters
    ----------
    fits : DataFrame
        Output of :func:`fit_turnover`.
    pairs : list[tuple[str, str]] or None
        ``(focal, reference)`` pairs; default all pairs of conditions.

    Returns
    -------
    dict[str, DataFrame]
        Keyed ``'{focal}_vs_{reference}'``; indexed by protein with
        ``k_<focal>``, ``k_<reference>``, ``log2_ratio``, ``diff``,
        ``diff_se``, ``z``, ``P.value``, ``adj.P.Val``.
    """
    from scipy import stats
    k = fits.pivot(index='Protein.Group', columns='condition', values='k')
    se = fits.pivot(index='Protein.Group', columns='condition', values='k_se')
    conds = sorted(k.columns)
    if pairs is None:
        pairs = [(b, a) for i, a in enumerate(conds) for b in conds[i + 1:]]
    out = {}
    for focal, ref in pairs:
        d = pd.DataFrame(index=k.index)
        d[f'k_{focal}'], d[f'k_{ref}'] = k[focal], k[ref]
        with np.errstate(divide='ignore', invalid='ignore'):
            d['log2_ratio'] = np.log2(k[focal] / k[ref])
        d['diff'] = k[focal] - k[ref]
        d['diff_se'] = np.sqrt(se[focal] ** 2 + se[ref] ** 2)
        d['z'] = d['diff'] / d['diff_se']
        d['P.value'] = 2 * stats.norm.sf(np.abs(d['z']))
        d['adj.P.Val'] = _bh(d['P.value'])
        out[f'{focal}_vs_{ref}'] = d
    return out


# GO analysis
def go_enrichment(limma_df, conditions_col='Coef.cond', pval_col='P.value.cond',
                  fc_range=(1, 6), pval_thresh=0.01, organism='mmusculus'):
    """Run GO enrichment for up- and down-regulated gene lists via scanpy.

    Parameters
    ----------
    limma_df : DataFrame
        Limma result (index = protein IDs).
    conditions_col, pval_col : str
        Column names for fold-change coefficient and p-value.
    fc_range : tuple
        ``(min_abs_fc, max_abs_fc)`` as |log2FC|, for selecting significant genes.
    pval_thresh : float
        P-value cutoff.
    organism : str
        Organism code for g:Profiler.

    Returns
    -------
    enrich_up, enrich_down : DataFrames
    """
    fc_lo, fc_hi = fc_range
    # `conditions_col` (limpa's Coef.<cond>) is natural-log fold-change —
    # limpa_pipeline.r scales log2 estimates by log(2) before saving so they
    # line up with the rest of the (natural-log) pipeline — but fc_range is
    # documented/used elsewhere as a |log2FC| bound. Convert back to log2
    # before filtering so fc_range means what its name says; otherwise the
    # default (1, 6) demands an e^1 ~= 2.72x change on a coefficient that's
    # rarely above ~0.4 for realistic effect sizes, silently returning nothing.
    log2fc = limma_df[conditions_col] / math.log(2)
    sig_mask = limma_df[pval_col] < pval_thresh

    up = limma_df[(log2fc > fc_lo) & (log2fc < fc_hi) & sig_mask]
    down = limma_df[(log2fc < -fc_lo) & (log2fc > -fc_hi) & sig_mask]

    # Propagate cutoff to g:Profiler; otherwise Scanpy defaults can apply
    # an implicit user_threshold of 0.05.
    gp_kwargs = {
        'user_threshold': float(pval_thresh),
    }

    enrich_up = sc.queries.enrich(list(up.index), org=organism, gprofiler_kwargs=gp_kwargs)
    enrich_down = sc.queries.enrich(list(down.index), org=organism, gprofiler_kwargs=gp_kwargs)
    return enrich_up, enrich_down


def go_enrichment_clusterprofiler(
    limma_df,
    conditions_col='Coef.cond',
    pval_col='P.value.cond',
    fc_range=(1, 6),
    pval_thresh=0.01,
    orgdb='org.Mm.eg.db',
    ont='BP',
    keytype='AUTO',
    p_adjust_method='BH',
    qvalue_cutoff=0.05,
    universe=None,
    rscript='Rscript',
    output_dir=None,
):
    """Run GO enrichment for up/down DE proteins via clusterProfiler.

    This mirrors :func:`go_enrichment` gene selection but delegates GO
    enrichment to an R helper script using ``clusterProfiler::enrichGO``.

    Parameters
    ----------
    limma_df : DataFrame
        Limma result (index = protein or gene identifiers).
    conditions_col, pval_col : str
        Column names for fold-change coefficient and p-value.
    fc_range : tuple
        ``(min_abs_fc, max_abs_fc)`` as |log2FC|, for selecting significant genes.
    pval_thresh : float
        P-value cutoff.
    orgdb : str
        OrgDb package name for clusterProfiler (e.g. ``org.Mm.eg.db``).
    ont : str
        GO ontology passed to enrichGO (``BP``, ``CC``, ``MF``, ``ALL``).
    keytype : str
        Identifier type for input genes. Use ``AUTO`` to auto-detect common
        UniProt IDs and map them to symbols.
    p_adjust_method : str
        Multiple-testing correction method for enrichGO.
    qvalue_cutoff : float
        q-value cutoff for enrichGO.
    universe : list-like or None
        Optional background gene list for enrichment testing. If provided,
        this is passed as the ``universe`` argument to ``enrichGO``.
    rscript : str
        Path to the ``Rscript`` executable.
    output_dir : str or None
        Optional directory for temporary input/output CSV files.

    Returns
    -------
    enrich_up, enrich_down : DataFrames
        clusterProfiler enrichment tables for up/down lists.
    """
    fc_lo, fc_hi = fc_range
    # See go_enrichment() above: conditions_col is limpa's natural-log Coef.<cond>,
    # while fc_range is documented/used as a |log2FC| bound — convert before
    # filtering so the default (1, 6) doesn't silently demand an e^1 ~= 2.72x
    # change and return nothing.
    log2fc = limma_df[conditions_col] / math.log(2)
    sig_mask = limma_df[pval_col] < pval_thresh

    up = limma_df[(log2fc > fc_lo) & (log2fc < fc_hi) & sig_mask]
    down = limma_df[(log2fc < -fc_lo) & (log2fc > -fc_hi) & sig_mask]

    genes_up = [str(g) for g in up.index]
    genes_down = [str(g) for g in down.index]

    if len(genes_up) == 0 and len(genes_down) == 0:
        return pd.DataFrame(), pd.DataFrame()

    tmp_root = None
    work_dir = output_dir
    if work_dir is None:
        tmp_root = tempfile.mkdtemp(prefix='proteomeio_clusterprofiler_')
        work_dir = tmp_root
    os.makedirs(work_dir, exist_ok=True)

    try:
        input_csv = os.path.join(work_dir, 'clusterprofiler_input.csv')
        universe_csv = os.path.join(work_dir, 'clusterprofiler_universe.csv')
        up_out = os.path.join(work_dir, 'clusterprofiler_up.csv')
        down_out = os.path.join(work_dir, 'clusterprofiler_down.csv')

        in_df = pd.DataFrame({
            'gene': genes_up + genes_down,
            'direction': ['up'] * len(genes_up) + ['down'] * len(genes_down),
        })
        in_df.to_csv(input_csv, index=False)

        if universe is not None:
            universe_series = pd.Series(list(universe), dtype='object').dropna().astype(str)
            pd.DataFrame({'gene': universe_series}).to_csv(universe_csv, index=False)
        else:
            universe_csv = ''

        _pkg_dir = os.path.dirname(os.path.abspath(__file__))
        r_script_path = os.path.join(_pkg_dir, 'clusterprofiler_go.r')

        cmd = [
            rscript,
            r_script_path,
            input_csv,
            up_out,
            down_out,
            orgdb,
            ont,
            keytype,
            p_adjust_method,
            str(qvalue_cutoff),
            universe_csv,
        ]

        # Ensure the R subprocess can resolve compiler/toolchain binaries from
        # the same runtime as the requested Rscript executable.
        env = os.environ.copy()
        rscript_path = shutil.which(rscript) if os.path.basename(str(rscript)) == str(rscript) else str(rscript)
        r_bin_dir = os.path.dirname(rscript_path) if rscript_path else ''
        if r_bin_dir:
            env['PATH'] = r_bin_dir + os.pathsep + env.get('PATH', '')

        result = subprocess.run(cmd, capture_output=True, text=True, env=env)
        print(result.stdout)
        if result.returncode != 0:
            print(result.stderr)
            raise RuntimeError(
                f'clusterProfiler enrichment failed (exit {result.returncode})'
            )

        enrich_up = pd.read_csv(up_out) if os.path.exists(up_out) and os.path.getsize(up_out) > 0 else pd.DataFrame()
        enrich_down = pd.read_csv(down_out) if os.path.exists(down_out) and os.path.getsize(down_out) > 0 else pd.DataFrame()
        return enrich_up, enrich_down
    finally:
        if tmp_root is not None:
            shutil.rmtree(tmp_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Normalisation, outliers, covariate regression, contrasts (analysis steps)
# ---------------------------------------------------------------------------

def normalize_median(logmat, reference='shared', min_shared=50):
    """Median-centre the samples (columns) of a log intensity matrix.

    Each sample is shifted by the median over features of (value - feature
    mean). *reference* ``'shared'`` uses only features measured in every
    sample (falling back to all when fewer than *min_shared*). Returns
    ``(normalised, shifts)``."""
    ref = logmat
    if reference == 'shared':
        complete = logmat.dropna()
        if len(complete) >= min_shared:
            ref = complete
    shifts = ref.sub(ref.mean(axis=1), axis=0).median(axis=0, skipna=True).fillna(0.0)
    return logmat - shifts, shifts


def normalize_quantile(logmat):
    """Quantile normalisation that keeps missing values missing (as limma's
    normalizeQuantiles): each sample's observed values are mapped, by rank,
    onto the mean quantile function of all samples."""
    vals = logmat.to_numpy(float)
    n = max(int(np.isfinite(vals).sum(axis=0).max()), 1)
    grid = np.linspace(0, 1, n)
    qf = []
    for j in range(vals.shape[1]):
        v = np.sort(vals[np.isfinite(vals[:, j]), j])
        if len(v) == 0:
            continue
        qf.append(np.interp(grid, np.linspace(0, 1, len(v)), v))
    target = np.mean(qf, axis=0)
    out = np.full_like(vals, np.nan)
    for j in range(vals.shape[1]):
        ok = np.isfinite(vals[:, j])
        m = ok.sum()
        if m == 0:
            continue
        ranks = pd.Series(vals[ok, j]).rank(method='average').to_numpy()
        out[ok, j] = np.interp((ranks - 0.5) / m, grid, target)
    return pd.DataFrame(out, index=logmat.index, columns=logmat.columns)


def normalize_vsn(logmat, work_dir, rscript='Rscript'):
    """VSN (R vsn::justvsn) on a natural-log intensity matrix; returns natural
    log values on vsn's glog scale (approximately log for large intensities)."""
    os.makedirs(work_dir, exist_ok=True)
    inp, outp = os.path.join(work_dir, 'vsn_in.csv'), os.path.join(work_dir, 'vsn_out.csv')
    np.exp(logmat).to_csv(inp)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'normalize_vsn.r')
    res = subprocess.run([rscript, script, inp, outp], capture_output=True, text=True)
    print(res.stdout)
    if res.returncode != 0:
        print(res.stderr)
        raise RuntimeError(f'normalize_vsn.r failed (exit {res.returncode}); is the R '
                           'package vsn installed?')
    out = pd.read_csv(outp, index_col=0) * math.log(2)
    os.remove(inp)
    os.remove(outp)
    out.columns = logmat.columns
    return out.reindex(index=logmat.index)


# Protein size slopes (log2 concentration vs log2 cell volume) measured in bulk
# by Lanz et al. 2022 (Mol Cell 82:3255, doi:10.1016/j.molcel.2022.07.017,
# Table S1): mean of two experiments, in primary lung fibroblasts (HLF) and
# hTERT RPE-1 cells. Used as rulers to estimate single-cell size, as in Lanz
# et al. 2023 (J Proteome Res 22:3773, doi:10.1021/acs.jproteome.3c00441).
SIZE_SLOPES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data',
                                'lanz2022_size_slopes.csv')


def size_slopes_for(groups, reference='rpe', path=None):
    """Lanz et al. 2022 size slopes for the protein groups in *groups* (a frame
    with Protein.Group and Genes). A group matches by a UniProt accession or,
    failing that, by gene symbol (case-insensitive, so mouse genes match their
    human orthologues; old and new symbols are both listed). Groups matching
    more than one reference protein are left out. Returns a frame indexed by
    Protein.Group with slope, entry_name and match."""
    ref = pd.read_csv(path or SIZE_SLOPES_FILE)
    ref = ref[ref[f'slope_{reference}'].notna()]
    by_acc = dict(zip(ref['uniprot'].dropna(), ref.loc[ref['uniprot'].notna(), 'entry_name']))
    primary, alias = {}, {}
    for name, genes in zip(ref['entry_name'], ref['genes'].fillna('')):
        for seg in str(genes).split(';'):
            words = seg.split()
            for i, w in enumerate(words):
                (primary if i == 0 else alias).setdefault(w.upper(), set()).add(name)
    slope = dict(zip(ref['entry_name'], ref[f'slope_{reference}']))
    rows = {}
    for pg, genes in zip(groups['Protein.Group'], groups.get('Genes', pd.Series(
            [''] * len(groups), index=groups.index))):
        accs = [strip_source(a).split('-')[0] for a in str(pg).split(';')]
        hit = {by_acc[a] for a in accs if a in by_acc}
        how = 'accession'
        if not hit:
            syms = [g.strip().upper() for g in str(genes if isinstance(genes, str) else '')
                    .split(';') if g.strip()]
            hit = set().union(*[primary.get(s, set()) for s in syms]) if syms else set()
            if not hit:
                hit = set().union(*[alias.get(s, set()) for s in syms]) if syms else set()
            how = 'gene'
        if len(hit) == 1:
            name = hit.pop()
            rows[pg] = {'slope': float(slope[name]), 'entry_name': name, 'match': how}
    return pd.DataFrame.from_dict(rows, orient='index', columns=['slope', 'entry_name', 'match'])


def estimate_cell_size(prot, slopes, n_rulers=5, n_candidates=20, min_present=0.8,
                       min_abs_slope=0.3):
    """Relative cell size of each sample from size-ruler proteins (Lanz et al.
    2023). *prot*: protein x sample log abundances, each protein centred on its
    mean; *slopes*: reference slope per protein (index matching *prot*).

    Candidates are proteins with |slope| >= *min_abs_slope* measured in at least
    *min_present* of the samples; of the *n_candidates* steepest, the *n_rulers*
    whose implied sizes (log abundance / slope) agree best with the others
    (largest median correlation) are the rulers. Each sample's log size m is the
    least-squares fit of the rulers' log abundances to slope x m. Returns
    ``(log_size, rulers)``: natural log size per sample, centred on 0, and a
    table describing the rulers."""
    s = slopes.reindex(prot.index)
    present = prot.notna().mean(axis=1)
    cand = s[(s.abs() >= min_abs_slope) & (present >= min_present)]
    cand = cand.reindex(cand.abs().sort_values(ascending=False).index)[:n_candidates]
    if cand.empty:
        raise ValueError('normalize: no size-ruler proteins found (no protein with a Lanz '
                         f'et al. size slope of |slope| >= {min_abs_slope} is measured in '
                         f'{min_present:.0%} of the samples)')
    implied = prot.loc[cand.index].div(cand, axis=0).T
    if len(cand) > 1:
        corr = implied.corr(min_periods=max(3, int(0.5 * len(implied))))
        np.fill_diagonal(corr.values, np.nan)
        agree = corr.median(axis=1)
    else:
        agree = pd.Series(np.nan, index=cand.index)
    order = agree.fillna(-np.inf).sort_values(ascending=False).index
    rulers = list(order[:n_rulers])
    y, sr = prot.loc[rulers], s[rulers]
    obs = y.notna()
    num = y.fillna(0).mul(sr, axis=0).sum(axis=0)
    den = obs.mul(sr ** 2, axis=0).sum(axis=0)
    m = (num / den.where(den > 0)).fillna(0.0)
    m = m - m.mean()
    table = pd.DataFrame({'slope': sr, 'present': present[rulers],
                          'median_corr': agree[rulers]})
    return m, table


def normalize_size_rulers(logmat, precursor_groups, slopes, n_rulers=5, reference='shared'):
    """Median-centre the samples, then remove the effect of cell size on each
    protein's concentration (Lanz et al. 2023): estimate each sample's log size
    m from size-ruler proteins (estimate_cell_size) and subtract slope x m from
    every precursor of a protein with a reference slope (proteins without one
    are taken to scale with size, slope 0). *precursor_groups*: Protein.Group
    per precursor (index matching *logmat*); *slopes*: slope per
    Protein.Group. Returns ``(normalised, log_size, rulers)``."""
    med, _ = normalize_median(logmat, reference=reference)
    centred = med.sub(med.mean(axis=1), axis=0)
    pg = precursor_groups.reindex(med.index)
    prot = centred.groupby(pg).median()
    m, rulers = estimate_cell_size(prot, slopes, n_rulers=n_rulers)
    s = pg.map(slopes).fillna(0.0)
    out = med - np.outer(s.to_numpy(float), m.reindex(med.columns).to_numpy(float))
    return out, m, rulers


def _robust_z(x, min_scale=0.0):
    """(x - median) / (1.4826 MAD), the scale at least *min_scale*."""
    x = pd.Series(x, dtype=float)
    med = x.median()
    mad = max((x - med).abs().median() * 1.4826, min_scale)
    if not np.isfinite(mad) or mad == 0:
        return x * 0.0
    return (x - med) / mad


def outlier_stats(mat, groups=None, n_pcs=3):
    """Per-sample outlier statistics of a samples x proteins log matrix.

    ``median_corr``: median Pearson correlation with the other samples (of
    the same group when *groups* is given); ``corr_z`` its robust z-score
    (scale at least 0.005).
    ``pca_dist``: distance from the median in the first *n_pcs* principal
    components (proteins measured in every sample, centred), each scaled by
    its MAD; ``pca_z`` its robust z-score."""
    groups = pd.Series(groups if groups is not None else 'all', index=mat.index).astype(str)
    out = pd.DataFrame(index=mat.index)
    corr = mat.T.corr(min_periods=10)
    mc, cz = pd.Series(np.nan, index=mat.index), pd.Series(np.nan, index=mat.index)
    for g in groups.unique():
        idx = groups.index[groups == g]
        if len(idx) < 3:
            continue
        # Mask the diagonal without writing into .values (read-only under pandas
        # copy-on-write).
        c = corr.loc[idx, idx].mask(np.eye(len(idx), dtype=bool))
        mc[idx] = c.median(axis=1)
        # Replicates often agree to the third decimal; a floor on the scale keeps
        # tiny differences in correlation from looking like outliers.
        cz[idx] = _robust_z(mc[idx], min_scale=0.005)
    out['median_corr'], out['corr_z'] = mc, cz
    complete = mat.dropna(axis=1)
    pz = pd.Series(np.nan, index=mat.index)
    dist = pd.Series(np.nan, index=mat.index)
    if complete.shape[1] >= 10 and len(mat) >= 4:
        from sklearn.decomposition import PCA as _PCA
        x = complete - complete.mean()
        k = min(n_pcs, len(mat) - 1, complete.shape[1])
        pcs = pd.DataFrame(_PCA(n_components=k).fit_transform(x), index=mat.index)
        for g in groups.unique():
            idx = groups.index[groups == g]
            if len(idx) < 4:
                continue
            sub = pcs.loc[idx]
            scaled = (sub - sub.median()) / ((sub - sub.median()).abs().median() * 1.4826
                                             ).replace(0, np.nan)
            dist[idx] = np.sqrt((scaled.fillna(0) ** 2).sum(axis=1))
            pz[idx] = _robust_z(dist[idx])
    out['pca_dist'], out['pca_z'] = dist, pz
    return out


def regress_covariates(y, design, remove):
    """Remove covariate effects by ordinary least squares, per protein (as
    limma's removeBatchEffect, with the condition terms kept in the model).

    y : samples x proteins (log); design : samples x terms, without an
    intercept (one is added); remove : the design columns to subtract.
    Proteins with missing values are fitted on their measured samples.
    Returns ``(corrected, coef, coef_se)`` (coef / coef_se: proteins x
    removed terms)."""
    X = np.column_stack([np.ones(len(design)), design.to_numpy(float)])
    cols = ['(Intercept)'] + list(design.columns)
    ridx = [cols.index(c) for c in remove]
    Y = y.reindex(design.index).to_numpy(float)
    coef = np.full((Y.shape[1], len(ridx)), np.nan)
    se = np.full_like(coef, np.nan)
    complete = np.isfinite(Y).all(axis=0)
    p = X.shape[1]

    def fit(Xs, Ys):
        xtx_inv = np.linalg.pinv(Xs.T @ Xs)
        b = xtx_inv @ Xs.T @ Ys
        resid = Ys - Xs @ b
        dof = max(Xs.shape[0] - np.linalg.matrix_rank(Xs), 1)
        s2 = (resid ** 2).sum(axis=0) / dof
        return b, np.sqrt(np.outer(np.diag(xtx_inv), s2))

    if complete.any():
        b, s = fit(X, Y[:, complete])
        coef[complete] = b[ridx].T
        se[complete] = s[ridx].T
    for j in np.where(~complete)[0]:
        ok = np.isfinite(Y[:, j])
        if ok.sum() <= p:
            continue
        b, s = fit(X[ok], Y[ok, j:j + 1])
        coef[j] = b[ridx, 0]
        se[j] = s[ridx, 0]
    coef = pd.DataFrame(coef, index=y.columns, columns=remove)
    coef_se = pd.DataFrame(se, index=y.columns, columns=remove)
    effect = design[remove].to_numpy(float) @ np.nan_to_num(coef.to_numpy()).T
    corrected = y.reindex(design.index) - effect
    return corrected.reindex(y.index), coef, coef_se


def parse_contrasts(lines, conditions):
    """Custom contrasts ("name = expr" or "expr", one per entry) as weights
    over condition means: ``{name: {condition: weight}}``.

    Expressions are linear combinations of condition names with numbers,
    + - * / and parentheses, e.g. ``(d7 + d14)/2 - d0``."""
    import ast
    import re as _re

    names = sorted(conditions, key=len, reverse=True)
    out = {}
    for line in lines:
        name, sep, expr = line.partition('=')
        if not sep:
            name, expr = '', line
        name, expr = name.strip(), expr.strip()
        placeholders = {}
        text = expr
        for i, c in enumerate(names):
            ph = f'__c{i}__'
            pat = r'(?<![A-Za-z0-9_.])' + _re.escape(c) + r'(?![A-Za-z0-9_.])'
            if _re.search(pat, text):
                text = _re.sub(pat, ph, text)
                placeholders[ph] = c
        try:
            tree = ast.parse(text, mode='eval').body
        except SyntaxError:
            raise ValueError(f'contrast {line!r}: not a valid expression')

        def ev(n):
            if isinstance(n, ast.Name):
                if n.id not in placeholders:
                    raise ValueError(f'contrast {line!r}: {n.id!r} is not a condition '
                                     f'({", ".join(conditions)})')
                return {placeholders[n.id]: 1.0}
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return {'': float(n.value)}
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
                v = ev(n.operand)
                return {k: -x for k, x in v.items()} if isinstance(n.op, ast.USub) else v
            if isinstance(n, ast.BinOp):
                a, b = ev(n.left), ev(n.right)
                if isinstance(n.op, (ast.Add, ast.Sub)):
                    s = 1 if isinstance(n.op, ast.Add) else -1
                    r = dict(a)
                    for k, x in b.items():
                        r[k] = r.get(k, 0.0) + s * x
                    return r
                const = lambda d: set(d) <= {''}  # noqa: E731
                if isinstance(n.op, ast.Mult) and (const(a) or const(b)):
                    c, v = (a, b) if const(a) else (b, a)
                    return {k: x * c.get('', 0.0) for k, x in v.items()}
                if isinstance(n.op, ast.Div) and const(b) and b.get('', 0.0) != 0:
                    return {k: x / b[''] for k, x in a.items()}
            raise ValueError(f'contrast {line!r}: only sums of condition means times '
                             'numbers are allowed')

        w = {k: v for k, v in ev(tree).items() if k and abs(v) > 1e-12}
        if '' in ev(tree) and abs(ev(tree)[''] or 0) > 1e-12:
            raise ValueError(f'contrast {line!r}: has a constant term')
        if not w:
            raise ValueError(f'contrast {line!r}: involves no condition')
        if abs(sum(w.values())) > 1e-9:
            print(f'  Warning: contrast {line!r} weights do not sum to zero '
                  '(it is not a comparison between conditions)')
        key = name or expr.replace(' ', '')
        key = _re.sub(r'[^A-Za-z0-9_.+-]+', '_', key).strip('_') or f'contrast{len(out) + 1}'
        if key in out:
            raise ValueError(f'contrast name {key!r} is used twice')
        out[key] = w
    return out
