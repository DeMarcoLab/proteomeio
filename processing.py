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

    # Build key set from cRAP rows
    crap_keys_df = crap.dropna(subset=merge_cols)
    if decimals is not None:
        crap_keys = set(zip(*(crap_keys_df[c].round(decimals) for c in merge_cols)))
    else:
        crap_keys = set(zip(*(crap_keys_df[c] for c in merge_cols)))

    def _row_key(r):
        if any(pd.isna(r[c]) for c in merge_cols):
            return None
        vals = [round(r[c], decimals) if decimals is not None else r[c]
                for c in merge_cols]
        return tuple(vals)

    match_mask = noncrap.apply(
        lambda r: (_row_key(r) in crap_keys) if _row_key(r) is not None else False,
        axis=1,
    )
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
        ``Batch_Condition`` columns added.
    """
    df = df.copy()
    df['Batch'] = pd.array([pd.NA] * len(df), dtype=object)
    df['Condition'] = pd.array([pd.NA] * len(df), dtype=object)

    run_values = df[run_col].astype(str)

    if isinstance(run_meta, dict):
        for key, meta in run_meta.items():
            mask = run_values.eq(str(key))
            df.loc[mask, 'Batch'] = meta.get('batch', np.nan)
            df.loc[mask, 'Condition'] = meta.get('condition', np.nan)
    elif isinstance(run_meta, pd.DataFrame):
        for _, row in run_meta.iterrows():
            mask = run_values.eq(str(row[run_col]))
            df.loc[mask, 'Batch'] = row[batch_col]
            df.loc[mask, 'Condition'] = row[cond_col]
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
    cols = [c for c in cols if c in sub.columns]
    if 'log.Q.Value' in sub.columns:
        cols.append('log.Q.Value')
    fullprotdf = sub[cols].drop_duplicates()
    fullprotdf = fullprotdf.groupby(
        [c for c in cols if c != 'log.Q.Value']
    ).mean().reset_index()

    runs = list(set(fullprotdf['RunID']))
    prots = list(set(fullprotdf['Protein.Group']))
    pcadf = pd.DataFrame(np.nan, index=runs, columns=prots)
    for _, row in fullprotdf.iterrows():
        pcadf.loc[row['RunID'], row['Protein.Group']] = row[quan_col]
    pcadf[pcadf == 0] = np.nan

    return fullprotdf, pcadf


# Run-level QC (filter runs with < min_proteins)
def filter_runs(fullprotdf, clean, min_proteins=2000, quan_col='PG.MaxLFQ'):
    """Drop runs with fewer than *min_proteins* quantified protein groups.

    Returns
    -------
    fullprotdf, clean : filtered copies
    counts : DataFrame with per-run protein counts
    """
    counts = (
        fullprotdf[fullprotdf[quan_col] > 0]
        .groupby(['Run', 'Batch_Condition', 'Batch'])
        .size()
        .reset_index(name='n_proteins')
    )
    to_keep = counts[counts['n_proteins'] >= min_proteins][['Run', 'Batch_Condition']]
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


def feature_cut_smooth_min(pcadf, cutoff=None, plot=True):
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

        ys_smooth = gaussian_filter1d(ys_max.astype(float), sigma=10)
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
    corrected = data.copy()
    corrected.values[:] = data.values - correction
    return corrected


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
        manifest_rows.append({
            'design_csv': design_csv,
            'output_tsv': output_tsv,
            'conditions': ';'.join(conditions),
        })
    manifest = pd.DataFrame(manifest_rows, columns=['design_csv', 'output_tsv', 'conditions'])
    manifest_csv = os.path.join(output_dir, 'manifest.csv')
    manifest.to_csv(manifest_csv, index=False)

    cmd = [rscript, r_script_path, report_path, output_dir, manifest_csv]
    print(f'Running: {" ".join(cmd)}')
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f'limpa_pipeline.r failed (exit {result.returncode})')

    protein_quant = pd.read_csv(os.path.join(output_dir, 'protein_quant.csv'), index_col=0).T
    protein_se = pd.read_csv(os.path.join(output_dir, 'protein_se.csv'), index_col=0).T
    protein_genes = pd.read_csv(os.path.join(output_dir, 'protein_genes.csv'), index_col=0)
    peptide_quant = pd.read_csv(os.path.join(output_dir, 'precursor_impute.csv'), index_col=0).T
    peptide_se = pd.read_csv(os.path.join(output_dir, 'precursor_se.csv'), index_col=0).T

    dea = {}
    for group in contrast_groups:
        name = group['name']
        output_tsv = os.path.join(dea_dir, f'dea_{name}.tsv')
        dea[name] = read_limma(output_tsv, drop_rows=['X'])

    return {
        'protein_quant': protein_quant,
        'protein_se': protein_se,
        'protein_genes': protein_genes,
        'peptide_quant': peptide_quant,
        'peptide_se': peptide_se,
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
    out = se_df.copy()
    out.values[:] = np.sqrt(se_df.values ** 2 + added_variance)
    return out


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
