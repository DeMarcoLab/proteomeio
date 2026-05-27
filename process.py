"""
proteomeio.process
==================
End-to-end proteomics pipeline: DIA-NN report → QC → normalization →
imputation → limma DEA (batch + missingness in one model) → GO enrichment.
"""
from __future__ import annotations

import os
import argparse
from typing import Union

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from .processing import (
        fromreport, cleanreport, remove_contam_precursors, assign_metadata,
        build_pcadf, filter_runs, maxlfq_normalize, median_normalize,
        apply_normalization, split_by_group, iterative_impute, knn_impute,
        feature_cut_smooth_min, run_limma_multicond_cov,
        limma_covariate_correct,
        go_enrichment, go_enrichment_clusterprofiler,
    )
    from .plotting import (
        plot_pg_counts, plot_pg_hist, plot_quan_boxplots, plot_pca_3d, plot_volcano,
    )
    from .impute_plots import plot_truth_vs_imputed, plot_runs_per_protein
except ImportError:
    # Running as a standalone script (python process.py ...)
    import sys as _sys
    _sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from proteomeio.processing import (  # type: ignore[no-redef]
        fromreport, cleanreport, remove_contam_precursors, assign_metadata,
        build_pcadf, filter_runs, maxlfq_normalize, median_normalize,
        apply_normalization, split_by_group, iterative_impute, knn_impute,
        feature_cut_smooth_min, run_limma_multicond_cov,
        limma_covariate_correct,
        go_enrichment, go_enrichment_clusterprofiler,
    )
    from proteomeio.plotting import (  # type: ignore[no-redef]
        plot_pg_counts, plot_pg_hist, plot_quan_boxplots, plot_pca_3d, plot_volcano,
    )
    from proteomeio.impute_plots import (  # type: ignore[no-redef]
        plot_truth_vs_imputed, plot_runs_per_protein,
    )


_ORGDB_MAP = {
    'hsapiens':     'org.Hs.eg.db',
    'mmusculus':    'org.Mm.eg.db',
    'rnorvegicus':  'org.Rn.eg.db',
    'drerio':       'org.Dr.eg.db',
    'dmelanogaster':'org.Dm.eg.db',
    'celegans':     'org.Ce.eg.db',
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _match_substrings(values, substr_map: dict) -> dict:
    """Return {value: label} using longest-match-first substring lookup."""
    sorted_items = sorted(substr_map.items(), key=lambda kv: len(kv[0]), reverse=True)
    result = {}
    for v in values:
        s = str(v)
        result[v] = next((label for sub, label in sorted_items if sub in s), None)
    return result


def _save_fig(obj, path: str) -> None:
    """Save a matplotlib Figure (or (fig, ...) tuple) to path."""
    fig = obj[0] if isinstance(obj, tuple) else obj
    if not hasattr(fig, 'savefig'):
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)


def _map_uniprot_to_symbols(uniprot_cols: list) -> dict:
    """Map UniProt protein group IDs to uppercase gene symbols via mygene."""
    try:
        import mygene
    except ImportError:
        return {}
    mg = mygene.MyGeneInfo()
    primary = [s.split(';')[0].split('-')[0].split('.')[0] for s in uniprot_cols]
    results = mg.querymany(list(set(primary)), scopes='uniprot', fields='symbol',
                           returnall=True, verbose=False)
    uid_to_sym = {}
    for hit in results.get('out', []):
        uid = hit.get('query', '')
        sym = hit.get('symbol')
        if sym and uid not in uid_to_sym:
            uid_to_sym[uid] = sym.upper()
    return {col: uid_to_sym.get(pid) for col, pid in zip(uniprot_cols, primary)}


def _rna_protein_correlation(corrected: pd.DataFrame, rna_path: str, plots_dir: str) -> None:
    """Z-score proteins and RNA, compute sample-wise linregress, save scatter."""
    from scipy import stats

    rna = pd.read_csv(rna_path, index_col=0)

    # Z-score columns (samples) for both matrices
    prot_z = corrected.apply(lambda col: (col - col.mean()) / col.std(), axis=0)
    rna_z  = rna.apply(lambda col: (col - col.mean()) / col.std(), axis=0)

    # Map UniProt IDs → gene symbols so protein columns can be matched to RNA genes.
    # Falls back to raw UniProt IDs if mygene is unavailable or returns no hits.
    col_to_gene = _map_uniprot_to_symbols(prot_z.columns.tolist())
    if any(v is not None for v in col_to_gene.values()):
        prot_z = prot_z.rename(columns=col_to_gene)
        prot_z = prot_z.loc[:, prot_z.columns.notna()]
        prot_z = prot_z.loc[:, ~prot_z.columns.duplicated(keep='first')]
        n_mapped = sum(1 for v in col_to_gene.values() if v is not None)
        print(f'  Mapped {n_mapped}/{len(col_to_gene)} proteins to gene symbols')

    # Overlap: protein index contains run IDs; RNA columns are sample names.
    # Try direct match first (RNA CSV columns == full run IDs with |condition),
    # then strip the |condition suffix, then fall back to the condition token only.
    def _run_to_sample(rid):
        return rid.split('|')[-1] if '|' in str(rid) else str(rid)

    import re as _re
    rna_cols_set = set(rna_z.columns)

    def _strip_meta(rid):
        """Remove -batch|condition or |condition suffixes added by assign_metadata."""
        s = str(rid).split('|')[0]          # drop |condition
        s = _re.sub(r'-[^-]+$', '', s) if s not in rna_cols_set else s  # drop -batch
        return s

    # Strategy 1: direct match
    common_samples = prot_z.index.intersection(rna_z.columns)
    if len(common_samples) == 0:
        # Strategy 2: strip |condition and trailing -batch suffix
        prot_z.index = pd.Index([_strip_meta(r) for r in prot_z.index])
        common_samples = prot_z.index.intersection(rna_z.columns)
    if len(common_samples) == 0:
        # Strategy 3: condition token after | (original behaviour)
        prot_z.index = pd.Index([_run_to_sample(r) for r in prot_z.index])
        common_samples = prot_z.index.intersection(rna_z.columns)
    common_genes = prot_z.columns.intersection(rna_z.index)

    if len(common_samples) == 0 or len(common_genes) == 0:
        print(f'  RNA correlation: no overlapping samples ({len(common_samples)}) '
              f'or genes ({len(common_genes)}); skipping plot.')
        return

    prot_sub = prot_z.loc[common_samples, common_genes].values.ravel()
    rna_sub  = rna_z.loc[common_genes, common_samples].T.values.ravel()

    mask = np.isfinite(prot_sub) & np.isfinite(rna_sub)
    if mask.sum() < 10:
        print(f'  RNA correlation: fewer than 10 finite pairs; skipping.')
        return

    lr = stats.linregress(rna_sub[mask], prot_sub[mask])
    slope, intercept, r_val = float(lr.slope), float(lr.intercept), float(lr.rvalue)
    r2 = r_val ** 2
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(rna_sub[mask], prot_sub[mask], s=1, alpha=0.3, rasterized=True)
    xl = np.array([rna_sub[mask].min(), rna_sub[mask].max()])
    ax.plot(xl, slope * xl + intercept, color='red', lw=1.5)
    ax.set_xlabel('RNA z-score')
    ax.set_ylabel('Protein z-score')
    ax.set_title(f'RNA–protein correlation  R²={r2:.3f}  n={mask.sum():,}')
    _save_fig(fig, os.path.join(plots_dir, 'rna_protein_correlation.png'))
    print(f'  RNA correlation: R²={r2:.3f}, n={mask.sum():,} pairs '
          f'({len(common_samples)} samples, {len(common_genes)} genes)')


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    report_path: str,
    output_dir: str,
    *,
    # Explicit per-run metadata (overrides substring matching when provided)
    run_metadata: Union[dict, pd.DataFrame, None] = None,
    # Metadata via index substrings — dicts of {run_name_substring: label}.
    # Longer substrings matched first to handle overlapping names.
    # batch_substrings=None → single 'all' batch, no batch term in limma.
    batch_substrings: dict | None = None,
    condition_substrings: dict | None = None,
    reference_condition: str | None = None,
    contam_keywords: list | None = None,
    rna_path: str | None = None,
    # Step toggles
    normalize: bool = True,
    remove_contaminants: bool = True,
    impute: bool = True,
    feature_cut: Union[bool, int] = True,
    go_analysis: bool = True,
    # Method choices
    impute_method: str = 'iterative',            # 'iterative' | 'knn'
    normalization_method: str = 'maxlfq',        # 'maxlfq' (default) | 'median'
    go_method: str = 'clusterprofiler-universe', # 'clusterprofiler-universe' | 'gseapy'
    go_organism: str = 'hsapiens',
    go_ontology: str = 'BP',
    # Limma
    missingness_covariate: bool = True,
    dea_vs_mean: bool = False,
    dea_use_imputed: bool = False,
    # Caching
    recompute: bool = False,
    # QC
    min_proteins_per_run: int = 2000,
    # DE / GO thresholds
    pval_thresh: float = 0.01,
    fc_range: tuple = (1.0, 6.0),
    rscript: str = 'Rscript',
) -> dict:
    """Run the standard proteomics pipeline on a DIA-NN report.

    Parameters
    ----------
    report_path : str
        Path to DIA-NN report (.parquet or .tsv).
    output_dir : str
        Root output directory; plots/ and tables/ subdirs are created.
    run_metadata : dict or DataFrame or None
        Explicit per-run metadata, bypassing substring matching.
        Dict form: ``{run_name: {'batch': ..., 'condition': ...}}``.
        DataFrame form: columns ``run``, ``batch``, ``condition`` (case-insensitive headers).
        When provided, ``batch_substrings`` and ``condition_substrings`` are ignored.
    batch_substrings : dict or None
        ``{run_name_substring: batch_label}``. Longer substrings matched first.
        ``None`` → single batch 'all', no batch correction term.
        Ignored when ``run_metadata`` is provided.
    condition_substrings : dict or None
        ``{run_name_substring: condition_label}``. Required for DEA unless ``run_metadata`` is provided.
        Ignored when ``run_metadata`` is provided.
    reference_condition : str or None
        Reference condition for limma DEA. Required for DEA.
    contam_keywords : list or None
        Run-name substrings excluded as blanks/washes (default DIA-NN set).
    rna_path : str or None
        Path to genes×samples RNA CSV for protein–RNA correlation.
    normalize : bool
        Apply MaxLFQ (or median) normalization.
    remove_contaminants : bool
        Remove cRAP-overlapping protein groups.
    impute : bool
        Run iterative (or knn) imputation; False uses zero-filled matrix.
    feature_cut : bool or int
        ``True``  → smooth-min NaN threshold (``feature_cut_smooth_min``).
        ``int n`` → drop proteins missing in more than n runs.
        ``False`` → keep all detected proteins.
    go_analysis : bool
        Run GO enrichment.
    impute_method : str
        ``'iterative'`` (default) or ``'knn'``.
    normalization_method : str
        ``'maxlfq'`` (default) or ``'median'``.
    go_method : str
        ``'clusterprofiler-universe'`` (default) or ``'gseapy'``.
    go_organism : str
        Organism code: ``'hsapiens'``, ``'mmusculus'``, etc.
    go_ontology : str
        GO ontology for clusterProfiler: ``'BP'``, ``'CC'``, ``'MF'``, ``'ALL'``.
    missingness_covariate : bool
        Add per-run global missingness as a continuous covariate in limma.
    dea_vs_mean : bool
        ``False`` (default): all unique pairwise comparisons; keys ``'{cond}_vs_{ref}'``.
        When ``reference_condition`` is also given, only comparisons against that
        reference are computed (backwards-compatible single-reference mode).
        ``True``: each condition vs mean of all others; keys ``'{cond}_vs_others'``.
    dea_use_imputed : bool
        ``False`` (default): volcano plots and GO enrichment use the non-imputed
        limma results (``limma_noimpute``).
        ``True``: use imputed limma results (``limma_imputed``).
    recompute : bool
        ``False`` (default): load normalized matrix and imputed matrix from CSV
        cache in ``tables/`` if available, skipping those steps.
        ``True``: always recompute normalization and imputation from raw data.
    min_proteins_per_run : int
        Minimum protein groups per run; runs below threshold are removed.
    pval_thresh : float
        P-value cutoff for DEA significance and GO gene selection.
    fc_range : tuple
        ``(min_abs_fc, max_abs_fc)`` window for selecting DE proteins.
    rscript : str
        Path to the ``Rscript`` executable used for limma and GO enrichment.
        Defaults to ``'Rscript'`` (resolved via PATH). Pass an absolute path
        (e.g. ``'/usr/local/bin/Rscript'``) if the conda-env R lacks packages
        that are installed in a system R.

    Returns
    -------
    dict
        Keys: ``pcadf``, ``imputed``, ``corrected_imputed``, ``corrected_noimpute``,
        ``corrected`` (alias for the default-use matrix),
        ``limma_imputed``, ``limma_noimpute``, ``go_results``.
        ``limma_imputed`` / ``limma_noimpute`` are ``dict[condition, DataFrame]``
        with standardised ``Coef.cond`` / ``P.value.cond`` columns, or ``None``
        if DEA was skipped.
    """
    plots_dir  = os.path.join(output_dir, 'plots')
    tables_dir = os.path.join(output_dir, 'tables')
    os.makedirs(plots_dir,  exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load & clean
    # ------------------------------------------------------------------
    print('[1/11] Loading report...')
    diann_report = fromreport(report_path, contamkw=contam_keywords)
    clean = cleanreport(diann_report)
    if remove_contaminants:
        clean = remove_contam_precursors(clean)

    # ------------------------------------------------------------------
    # 2. Assign metadata
    # ------------------------------------------------------------------
    print('[2/11] Assigning metadata...')
    runs = clean['Run'].unique()

    if run_metadata is not None:
        if batch_substrings is not None or condition_substrings is not None:
            print('  Warning: run_metadata provided; batch_substrings/condition_substrings ignored.')
        # Normalise DataFrame column names so 'Run'/'run' both work
        if isinstance(run_metadata, pd.DataFrame):
            run_metadata = run_metadata.copy()
            run_metadata.columns = [c.lower() for c in run_metadata.columns]
            run_metadata = run_metadata.rename(columns={
                'run': 'Run', 'batch': 'Batch', 'condition': 'Condition'
            })
        clean = assign_metadata(clean, run_metadata)
        # Infer whether batches are meaningful (more than one distinct value)
        _batches_assigned = clean['Batch'].dropna().unique().tolist()
        single_batch = len(_batches_assigned) <= 1
    else:
        batch_labels = (
            _match_substrings(runs, batch_substrings)
            if batch_substrings is not None
            else {r: 'all' for r in runs}
        )
        unmatched = [r for r, v in batch_labels.items() if v is None]
        if unmatched:
            raise ValueError(f'No batch substring matched these runs: {unmatched[:5]}')

        cond_labels = (
            _match_substrings(runs, condition_substrings)
            if condition_substrings is not None
            else {r: 'unknown' for r in runs}
        )
        if condition_substrings is not None:
            unmatched = [r for r, v in cond_labels.items() if v is None]
            if unmatched:
                raise ValueError(f'No condition substring matched these runs: {unmatched[:5]}')

        run_meta = {
            run: {'batch': batch_labels[run], 'condition': cond_labels[run]}
            for run in runs
        }
        clean = assign_metadata(clean, run_meta)
        single_batch = batch_substrings is None or (
            len(clean['Batch'].dropna().unique().tolist()) == 1
            and clean['Batch'].dropna().unique().tolist()[0] == 'all'
        )

    # Drop runs not present in metadata (intentionally excluded by the caller)
    unassigned = clean.loc[clean['Batch'].isna(), 'Run'].unique().tolist()
    if unassigned:
        print(f'  Dropping {len(unassigned)} run(s) with no metadata assignment.')
        clean = clean.loc[clean['Batch'].notna()].copy()

    batches    = sorted(clean['Batch'].dropna().unique().tolist())
    conditions = sorted(clean['Condition'].dropna().unique().tolist())
    # single_batch already set above
    limma_batches = [] if single_batch else batches
    print(f'  Batches: {batches}')
    print(f'  Conditions: {conditions}')

    # _id_col is used below to filter clean when loading pcadf from cache
    _id_col = 'RunID' if 'RunID' in clean.columns else 'Run'

    # ------------------------------------------------------------------
    # 3. QC: build matrix, filter runs, normalize
    # ------------------------------------------------------------------
    _norm_cache = os.path.join(tables_dir, 'pcadf_normalized.csv')
    if not recompute and os.path.exists(_norm_cache):
        print('[3/11] Loading normalized matrix from cache (recompute=False)...')
        pcadf = pd.read_csv(_norm_cache, index_col=0)
        # Filter clean to match cached runs.
        # pcadf.index holds RunIDs ({Run}-{Batch}|{Condition}); clean may only
        # have a plain Run column at this point (RunID is added by build_pcadf).
        # Extract the base run name from the RunID index for matching.
        _cached_run_names = pcadf.index.str.replace(r'-[^-]+\|.+$', '', regex=True)
        if _id_col == 'RunID' and _id_col in clean.columns:
            clean = clean[clean[_id_col].isin(pcadf.index)]
        else:
            clean = clean[clean['Run'].isin(_cached_run_names)]
        batches    = sorted(clean['Batch'].dropna().unique().tolist())
        conditions = sorted(clean['Condition'].dropna().unique().tolist())
        single_batch = len(batches) <= 1 and (not batches or batches[0] == 'all')
        limma_batches = [] if single_batch else batches
    else:
        print('[3/11] QC and normalization...')
        fig = plot_quan_boxplots(clean, quan_cols=['PG.MaxLFQ'])
        _save_fig(fig, os.path.join(plots_dir, 'qc_quantities.png'))

        fullprotdf, pcadf = build_pcadf(clean, min_runs=0)

        fig_pgbar, counts = plot_pg_counts(fullprotdf)
        _save_fig(fig_pgbar, os.path.join(plots_dir, 'qc_pg_counts_bar.png'))
        fig = plot_pg_hist(counts)
        _save_fig(fig, os.path.join(plots_dir, 'qc_pg_hist.png'))

        fullprotdf, clean, _run_counts = filter_runs(
            fullprotdf, clean, min_proteins=min_proteins_per_run
        )
        if clean.empty:
            _max_pg = int(_run_counts['n_proteins'].max()) if not _run_counts.empty else 0
            raise ValueError(
                f'All runs were removed by filter_runs (min_proteins_per_run={min_proteins_per_run}). '
                f'The highest per-run protein count in this dataset is {_max_pg}. '
                f'Re-run with min_proteins_per_run={max(1, _max_pg // 2)} or lower.'
            )
        fullprotdf, pcadf = build_pcadf(clean, min_runs=0)

        if normalize:
            if normalization_method == 'maxlfq':
                correction, _ = maxlfq_normalize(pcadf)
            else:
                correction, _ = median_normalize(pcadf)
            fullprotdf = apply_normalization(fullprotdf, pcadf, correction)
            pcadf = (
                fullprotdf
                .pivot_table(index='RunID', columns='Protein.Group', values='PG.MaxLFQ')
                .replace(0, np.nan)
            )

        pcadf.to_csv(_norm_cache)

    # Build run → label Series aligned to pcadf.index.
    # RunID is constructed as "{run_name}-{batch}|{condition}" by build_pcadf;
    # clean only has the base Run column so direct reindex won't match.
    # Primary: try matching through clean columns; fallback: parse from RunID.
    _lbl_col = 'Batch_Condition' if 'Batch_Condition' in clean.columns else 'Condition'
    run_labels: pd.Series | None = None
    for _try_col in [c for c in ['RunID', 'Run'] if c in clean.columns]:
        _lmap = clean.drop_duplicates(_try_col).set_index(_try_col)[_lbl_col]
        _cand = _lmap.reindex(pcadf.index)
        if _cand.notna().any():
            run_labels = _cand
            break
    if run_labels is None:
        # Fallback: RunID suffix after last '-' that contains '|' is batch|condition
        def _bc_from_runid(rid: str) -> str:
            pos = rid.rfind('-')
            suffix = rid[pos + 1:] if pos >= 0 else rid
            return suffix if '|' in suffix else rid
        if pcadf.index.astype(str).str.contains('|').any():
            run_labels = pd.Series(
                [_bc_from_runid(str(r)) for r in pcadf.index],
                index=pcadf.index, name=_lbl_col,
            )

    # ------------------------------------------------------------------
    # 4. Imputation
    # ------------------------------------------------------------------
    _imp_cache = os.path.join(tables_dir, 'pcadf_imputed.csv')
    if impute and not recompute and os.path.exists(_imp_cache):
        print('[4/11] Loading imputed matrix from cache (recompute=False)...')
        imputed = pd.read_csv(_imp_cache, index_col=0)
        # Align runs and proteins between pcadf and cached imputed
        common_runs = pcadf.index.intersection(imputed.index)
        common_prots = pcadf.columns.intersection(imputed.columns)
        pcadf   = pcadf.loc[common_runs, common_prots]
        imputed = imputed.loc[common_runs, common_prots]
        if run_labels is not None:
            run_labels = run_labels.reindex(common_runs)
        zerodf = pcadf.fillna(0)
    else:
        print('[4/11] Imputation...')
        zerodf = pcadf.fillna(0)
        if impute:
            imputed = (iterative_impute(pcadf) if impute_method == 'iterative'
                       else knn_impute(pcadf))
            # Imputation functions may return arrays or reset-index DataFrames;
            # restore run/protein labels so downstream index lookups work.
            imputed = pd.DataFrame(
                np.asarray(imputed), index=pcadf.index, columns=pcadf.columns
            )
            fig = plot_truth_vs_imputed(zerodf, imputed)
            _save_fig(fig, os.path.join(plots_dir, 'imputation_qc.png'))
            imputed.to_csv(_imp_cache)
        else:
            imputed = zerodf

    # ------------------------------------------------------------------
    # 5. Feature cut
    # ------------------------------------------------------------------
    print('[5/11] Feature selection...')
    fig = plot_runs_per_protein(pcadf)
    _save_fig(fig, os.path.join(plots_dir, 'runs_per_protein.png'))

    if feature_cut is True:
        _pre_figs = set(plt.get_fignums())
        proteins_to_keep = feature_cut_smooth_min(pcadf, plot=True)
        for _fn in sorted(set(plt.get_fignums()) - _pre_figs):
            _save_fig(plt.figure(_fn),
                      os.path.join(plots_dir, 'feature_cut_smoothed_variance.png'))
    elif feature_cut is not False and isinstance(feature_cut, int):
        n = feature_cut
        missing_counts = (pcadf.isna() | (pcadf == 0)).sum(axis=0)
        proteins_to_keep = missing_counts[missing_counts <= n].index
        print(f'  Feature cut (missing > {n} runs): '
              f'keeping {len(proteins_to_keep)}/{len(pcadf.columns)} proteins')
    else:
        proteins_to_keep = pcadf.columns

    pcadf_fc   = pcadf[proteins_to_keep]
    imputed_fc = imputed[proteins_to_keep]

    # Post-normalization/filtering QC boxplot (RunID index → long format)
    try:
        _long_fc = (
            pcadf_fc
            .reset_index()
            .melt(id_vars='RunID', var_name='Protein.Group', value_name='PG.MaxLFQ')
            .dropna(subset=['PG.MaxLFQ'])
        )
        _long_fc['Batch_Condition'] = _long_fc['RunID'].str.extract(r'-([^-]+\|[^|]+)$')[0]
        _long_fc['Run'] = _long_fc['RunID'].str.replace(r'-[^-]+\|[^|]+$', '', regex=True)
        fig = plot_quan_boxplots(_long_fc, quan_cols=['PG.MaxLFQ'])
        _save_fig(fig, os.path.join(plots_dir, 'qc_quantities_filtered.png'))
    except Exception as exc:
        print(f'  qc_quantities_filtered skipped: {exc}')

    # ------------------------------------------------------------------
    # 6. Pre-correction PCA (non-imputed and imputed, uncorrected)
    # ------------------------------------------------------------------
    print('[6/11] PCA (pre-correction)...')
    for _pca_mat, _pca_tag in [(pcadf_fc, 'noimpute_uncorrected'),
                                (imputed_fc, 'imputed_uncorrected')]:
        try:
            ret = plot_pca_3d(
                _pca_mat, batches, conditions, {},
                run_labels=run_labels,
                title=f'PCA ({_pca_tag.replace("_", " ")})',
            )
            _save_fig(ret, os.path.join(plots_dir, f'pca_{_pca_tag}.png'))
        except Exception as exc:
            print(f'  PCA {_pca_tag} failed: {exc}')

    # ------------------------------------------------------------------
    # 7-9: DEA requires at least two distinct, non-unknown conditions
    # ------------------------------------------------------------------
    _meaningful_conditions = [c for c in conditions if c != 'unknown']
    if len(_meaningful_conditions) < 2:
        print('[7-11/11] Skipping DEA/correction/volcano/GO (no conditions defined).')
        corrected_imputed  = imputed_fc.copy()
        corrected_noimpute = pcadf_fc.copy()
        limma_imputed  = None
        limma_noimpute = None
        go_results     = {}
    else:
        # Per-run global missingness fraction (computed on pre-feature-cut pcadf)
        run_miss = (
            (pcadf.isna() | (pcadf == 0)).mean(axis=1).rename('global_missingness')
        )

        # ------------------------------------------------------------------
        # 7. Limma (batch + missingness + DEA in one model)
        # ------------------------------------------------------------------
        print('[7/11] Running limma...')

        # Build extra_covariates: missingness + batches as binary columns
        extra_cov_frames: list[pd.DataFrame] = []
        if missingness_covariate:
            extra_cov_frames.append(run_miss.reindex(imputed_fc.index).to_frame())
        for b in limma_batches:
            bvec = (
                imputed_fc.index.to_series()
                .str.contains(b, regex=False)
                .astype(float)
                .rename(b)
            )
            extra_cov_frames.append(bvec.to_frame())
        # run_limma_multicond_cov requires at least one covariate
        if not extra_cov_frames:
            run_mean = imputed_fc.mean(axis=1).rename('run_mean')
            extra_cov_frames.append(run_mean.to_frame())
        extra_cov = pd.concat(extra_cov_frames, axis=1).fillna(0.0)

        def _extract_cond(full_df: pd.DataFrame, cond: str) -> pd.DataFrame:
            coef_c, pval_c, adj_c = f'Coef.{cond}', f'P.value.{cond}', f'adj.P.Val.{cond}'
            keep = [c for c in full_df.columns
                    if c in {coef_c, pval_c, adj_c} or c.startswith('Coef.')]
            return full_df[keep].rename(columns={
                coef_c: 'Coef.cond',
                pval_c: 'P.value.cond',
                adj_c:  'adj.P.Val.cond',
            })

        limma_imputed  = {}
        limma_noimpute = {}
        limma_imp_full_for_corr   = None
        limma_noimpu_full_for_corr = None

        if dea_vs_mean:
            # Each condition vs mean of all others
            for focal in conditions:
                full_i = run_limma_multicond_cov(
                    imputed_fc,
                    os.path.join(tables_dir, f'limma_imputed_{focal}_vs_others.tsv'),
                    conditions=[focal],
                    reference_condition=f'non_{focal}',
                    extra_covariates=extra_cov,
                    condition_patterns=[f'|{focal}'],
                    rscript=rscript,
                )
                full_n = run_limma_multicond_cov(
                    pcadf_fc,
                    os.path.join(tables_dir, f'limma_noimpute_{focal}_vs_others.tsv'),
                    conditions=[focal],
                    reference_condition=f'non_{focal}',
                    extra_covariates=extra_cov,
                    condition_patterns=[f'|{focal}'],
                    rscript=rscript,
                )
                key = f'{focal}_vs_others'
                limma_imputed[key]  = _extract_cond(full_i, focal)
                limma_noimpute[key] = _extract_cond(full_n, focal)
                if limma_imp_full_for_corr is None:
                    limma_imp_full_for_corr = full_i
                if limma_noimpu_full_for_corr is None:
                    limma_noimpu_full_for_corr = full_n
        else:
            # All unique pairwise comparisons (or single-reference if given)
            if reference_condition:
                pairs = [(c, reference_condition)
                         for c in conditions if c != reference_condition]
            else:
                sorted_conds = sorted(conditions)
                pairs = [
                    (b, a)
                    for i, a in enumerate(sorted_conds)
                    for b in sorted_conds[i + 1:]
                ]
            # Group by ref to minimise limma calls
            pairs_sorted = sorted(pairs, key=lambda x: x[1])
            i = 0
            while i < len(pairs_sorted):
                ref = pairs_sorted[i][1]
                focals = [f for f, r in pairs_sorted if r == ref]
                full_i = run_limma_multicond_cov(
                    imputed_fc,
                    os.path.join(tables_dir, f'limma_imputed_vs_{ref}.tsv'),
                    conditions=focals,
                    reference_condition=ref,
                    extra_covariates=extra_cov,
                    condition_patterns=[f'|{c}' for c in focals],
                    rscript=rscript,
                )
                full_n = run_limma_multicond_cov(
                    pcadf_fc,
                    os.path.join(tables_dir, f'limma_noimpute_vs_{ref}.tsv'),
                    conditions=focals,
                    reference_condition=ref,
                    extra_covariates=extra_cov,
                    condition_patterns=[f'|{c}' for c in focals],
                    rscript=rscript,
                )
                for focal in focals:
                    key = f'{focal}_vs_{ref}'
                    limma_imputed[key]  = _extract_cond(full_i, focal)
                    limma_noimpute[key] = _extract_cond(full_n, focal)
                if limma_imp_full_for_corr is None:
                    limma_imp_full_for_corr = full_i
                if limma_noimpu_full_for_corr is None:
                    limma_noimpu_full_for_corr = full_n
                i += len(focals)

        # ------------------------------------------------------------------
        # 8. Batch / missingness correction — applied to both imputed and
        #    non-imputed matrices using their respective limma coefficients
        # ------------------------------------------------------------------
        print('[8/11] Applying corrections...')

        def _apply_corrections(mat, limma_full, miss_vec):
            out = mat.copy()
            if limma_full is None:
                return out
            miss_aligned = miss_vec.reindex(out.index).fillna(0.0)
            if missingness_covariate and 'Coef.global_missingness' in limma_full.columns:
                out = limma_covariate_correct(
                    out, limma_full, miss_aligned, coef_col='Coef.global_missingness'
                )
            for b in limma_batches:
                coef_col = f'Coef.{b}'
                if coef_col in limma_full.columns:
                    bvec = (
                        mat.index.to_series()
                        .str.contains(b, regex=False)
                        .astype(float)
                        .reindex(out.index)
                        .fillna(0.0)
                    )
                    out = limma_covariate_correct(out, limma_full, bvec, coef_col)
            return out

        corrected_imputed  = _apply_corrections(
            imputed_fc, limma_imp_full_for_corr, run_miss
        )
        corrected_noimpute = _apply_corrections(
            pcadf_fc, limma_noimpu_full_for_corr, run_miss
        )

        # Post-correction PCA (all 4 combinations)
        for _pca_mat, _pca_tag in [
            (corrected_noimpute, 'noimpute_corrected'),
            (corrected_imputed,  'imputed_corrected'),
        ]:
            try:
                ret = plot_pca_3d(
                    _pca_mat, batches, conditions, {},
                    run_labels=run_labels,
                    title=f'PCA ({_pca_tag.replace("_", " ")})',
                )
                _save_fig(ret, os.path.join(plots_dir, f'pca_{_pca_tag}.png'))
            except Exception as exc:
                print(f'  PCA {_pca_tag} failed: {exc}')

        # ------------------------------------------------------------------
        # 9. Volcano plots
        # ------------------------------------------------------------------
        print('[9/11] Volcano plots...')
        _dea_dict = limma_imputed if dea_use_imputed else limma_noimpute
        for key, ldf in _dea_dict.items():
            if 'Coef.cond' not in ldf.columns:
                continue
            try:
                fig = plot_volcano(
                    ldf,
                    coef_col='Coef.cond',
                    pval_col='P.value.cond',
                    title=key,
                )
                _save_fig(fig, os.path.join(plots_dir, f'volcano_{key}.png'))
            except Exception as exc:
                print(f'  Volcano {key} failed: {exc}')

        # ------------------------------------------------------------------
        # 10. GO enrichment
        # ------------------------------------------------------------------
        go_results = {}
        if go_analysis:
            print('[10/11] GO enrichment...')
            orgdb    = _ORGDB_MAP.get(go_organism, 'org.Hs.eg.db')
            universe = list(pcadf.columns)
            for key, ldf in _dea_dict.items():
                if 'Coef.cond' not in ldf.columns:
                    continue
                try:
                    if go_method == 'clusterprofiler-universe':
                        up, down = go_enrichment_clusterprofiler(
                            ldf,
                            conditions_col='Coef.cond',
                            pval_col='P.value.cond',
                            fc_range=fc_range,
                            pval_thresh=pval_thresh,
                            orgdb=orgdb,
                            ont=go_ontology,
                            universe=universe,
                            output_dir=os.path.join(tables_dir, f'go_{key}'),
                            rscript=rscript,
                        )
                    else:
                        up, down = go_enrichment(
                            ldf,
                            conditions_col='Coef.cond',
                            pval_col='P.value.cond',
                            fc_range=fc_range,
                            pval_thresh=pval_thresh,
                            organism=go_organism,
                        )
                    go_results[key] = (up, down)
                    if not up.empty:
                        up.to_csv(
                            os.path.join(tables_dir, f'go_{key}_up.tsv'),
                            sep='\t', index=False,
                        )
                    if not down.empty:
                        down.to_csv(
                            os.path.join(tables_dir, f'go_{key}_down.tsv'),
                            sep='\t', index=False,
                        )
                    print(f'  {key}: {len(up)} up, {len(down)} down GO terms')
                except Exception as exc:
                    print(f'  GO {key} failed: {exc}')
        else:
            print('[10/11] GO enrichment skipped.')

    _default_corrected = corrected_imputed if dea_use_imputed else corrected_noimpute

    # ------------------------------------------------------------------
    # 11. RNA–protein correlation
    # ------------------------------------------------------------------
    if rna_path is not None:
        print('[11/11] RNA–protein correlation...')
        try:
            _rna_protein_correlation(_default_corrected, rna_path, plots_dir)
        except Exception as exc:
            print(f'  RNA correlation failed: {exc}')
    else:
        print('[11/11] RNA correlation skipped.')

    print(f'Done. Outputs in: {output_dir}')
    return {
        'pcadf':              pcadf,
        'imputed':            imputed,
        'corrected_imputed':  corrected_imputed,
        'corrected_noimpute': corrected_noimpute,
        'corrected':          _default_corrected,
        'limma_imputed':      limma_imputed,
        'limma_noimpute':     limma_noimpute,
        'go_results':         go_results,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_kv(pairs: list[str], name: str) -> dict:
    """Parse ['KEY=VALUE', ...] into a dict, raising on malformed entries."""
    result = {}
    for item in (pairs or []):
        if '=' not in item:
            raise argparse.ArgumentTypeError(
                f'--{name} entries must be KEY=VALUE, got: {item!r}'
            )
        k, v = item.split('=', 1)
        result[k] = v
    return result or None


def _parse_feature_cut(value: str) -> Union[bool, int]:
    lower = value.lower()
    if lower == 'true':
        return True
    if lower == 'false':
        return False
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f'--feature-cut must be true, false, or an integer; got: {value!r}'
        )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Run the proteomeio pipeline on a DIA-NN report.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('report_path', help='Path to DIA-NN report (.parquet or .tsv)')
    p.add_argument('output_dir',  help='Output directory for plots and tables')

    # Metadata
    p.add_argument('--metadata-csv', default=None, metavar='PATH',
                   help='CSV with columns run,batch,condition (one row per run). '
                        'Supersedes --batch/--condition substring flags.')
    p.add_argument('--batch', dest='batch', metavar='SUBSTR=LABEL',
                   action='append',
                   help='Batch substring mapping, e.g. --batch ms25dec31b=B1. '
                        'Repeat for multiple batches. Omit for single-batch mode.')
    p.add_argument('--condition', dest='condition', metavar='SUBSTR=LABEL',
                   action='append',
                   help='Condition substring mapping, e.g. --condition DMSO=DMSO. '
                        'Repeat for each condition.')
    p.add_argument('--reference-condition', default=None,
                   help='Reference condition for DEA (e.g. DMSO, Young).')
    p.add_argument('--contam-keywords', nargs='+', default=None, metavar='KW',
                   help='Run-name keywords to exclude as blanks/washes.')
    p.add_argument('--rscript', default='Rscript', metavar='PATH',
                   help='Path to Rscript executable (default: resolve via PATH). '
                        'Use an absolute path if the active R lacks clusterProfiler.')
    p.add_argument('--rna-path', default=None,
                   help='Path to genes×samples RNA CSV for protein–RNA correlation.')

    # Toggles (--no-X disables step X)
    p.add_argument('--no-normalize',         dest='normalize',          action='store_false')
    p.add_argument('--no-remove-contaminants',dest='remove_contaminants',action='store_false')
    p.add_argument('--no-impute',            dest='impute',             action='store_false')
    p.add_argument('--no-go-analysis',       dest='go_analysis',        action='store_false')
    p.set_defaults(normalize=True, remove_contaminants=True, impute=True, go_analysis=True)

    # Feature cut
    p.add_argument('--feature-cut', type=_parse_feature_cut, default=True,
                   metavar='true|false|N',
                   help='Feature cut: true=smooth-min, false=none, N=max missing runs.')

    # Method choices
    p.add_argument('--impute-method', choices=['iterative', 'knn'], default='iterative')
    p.add_argument('--normalization-method', choices=['maxlfq', 'median'], default='maxlfq')
    p.add_argument('--go-method',
                   choices=['clusterprofiler-universe', 'gseapy'],
                   default='clusterprofiler-universe')
    p.add_argument('--organism', dest='go_organism', default='hsapiens',
                   choices=list(_ORGDB_MAP.keys()),
                   help='Organism for GO enrichment.')
    p.add_argument('--go-ontology', default='BP', choices=['BP', 'CC', 'MF', 'ALL'])

    # Limma / QC / GO thresholds
    p.add_argument('--no-missingness-covariate', dest='missingness_covariate',
                   action='store_false')
    p.add_argument('--dea-vs-mean', dest='dea_vs_mean', action='store_true', default=False,
                   help='Compare each condition to mean of all others (default: all pairwise).')
    p.add_argument('--dea-use-imputed', dest='dea_use_imputed', action='store_true', default=False,
                   help='Use imputed limma results for volcano/GO (default: non-imputed).')
    p.add_argument('--recompute', dest='recompute', action='store_true', default=False,
                   help='Force recomputation of normalization and imputation even if cached tables exist.')
    p.set_defaults(missingness_covariate=True)
    p.add_argument('--min-proteins-per-run', type=int, default=2000)
    p.add_argument('--pval-thresh', type=float, default=0.01)
    p.add_argument('--fc-min', type=float, default=1.0,
                   help='Minimum |log2FC| for DE gene selection.')
    p.add_argument('--fc-max', type=float, default=6.0,
                   help='Maximum |log2FC| for DE gene selection.')
    return p


if __name__ == '__main__':
    parser = _build_parser()
    args = parser.parse_args()

    _run_metadata = None
    if args.metadata_csv:
        _run_metadata = pd.read_csv(args.metadata_csv)
        _run_metadata.columns = [c.lower() for c in _run_metadata.columns]

    results = run_pipeline(
        report_path=args.report_path,
        output_dir=args.output_dir,
        run_metadata=_run_metadata,
        batch_substrings=_parse_kv(args.batch, 'batch'),
        condition_substrings=_parse_kv(args.condition, 'condition'),
        reference_condition=args.reference_condition,
        contam_keywords=args.contam_keywords,
        rna_path=args.rna_path,
        normalize=args.normalize,
        remove_contaminants=args.remove_contaminants,
        impute=args.impute,
        feature_cut=args.feature_cut,
        go_analysis=args.go_analysis,
        impute_method=args.impute_method,
        normalization_method=args.normalization_method,
        go_method=args.go_method,
        go_organism=args.go_organism,
        go_ontology=args.go_ontology,
        missingness_covariate=args.missingness_covariate,
        dea_vs_mean=args.dea_vs_mean,
        dea_use_imputed=args.dea_use_imputed,
        recompute=args.recompute,
        min_proteins_per_run=args.min_proteins_per_run,
        pval_thresh=args.pval_thresh,
        fc_range=(args.fc_min, args.fc_max),
        rscript=args.rscript,
    )

    # Summary
    print('\n--- Results summary ---')
    print(f'Proteins (pcadf):   {results["pcadf"].shape[1]}')
    print(f'Runs:               {results["pcadf"].shape[0]}')
    if results['limma_imputed']:
        for cond, ldf in results['limma_imputed'].items():
            print(f'Limma ({cond}): {len(ldf)} proteins tested')
    if results['go_results']:
        for cond, (up, down) in results['go_results'].items():
            print(f'GO ({cond}): {len(up)} up, {len(down)} down terms')
