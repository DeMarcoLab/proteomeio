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
        feature_cut_smooth_min, run_limma, run_limma_with_cov,
        run_limma_multicond, run_limma_multicond_cov,
        limma_batch_correct, limma_covariate_correct,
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
        feature_cut_smooth_min, run_limma, run_limma_with_cov,
        run_limma_multicond, run_limma_multicond_cov,
        limma_batch_correct, limma_covariate_correct,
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


def _rna_protein_correlation(corrected: pd.DataFrame, rna_path: str, plots_dir: str) -> None:
    """Z-score proteins and RNA, compute sample-wise linregress, save scatter."""
    from scipy import stats

    rna = pd.read_csv(rna_path, index_col=0)

    # Z-score columns (samples) for both matrices
    prot_z = corrected.apply(lambda col: (col - col.mean()) / col.std(), axis=0)
    rna_z  = rna.apply(lambda col: (col - col.mean()) / col.std(), axis=0)

    # Overlap: protein index contains run IDs; RNA columns are sample names.
    # Try to match by extracting the sample portion of RunID (last token after '|').
    def _run_to_sample(rid):
        return rid.split('|')[-1] if '|' in str(rid) else str(rid)

    prot_z.index = pd.Index([_run_to_sample(r) for r in prot_z.index])
    common_samples = prot_z.index.intersection(rna_z.columns)
    common_genes   = prot_z.columns.intersection(rna_z.index)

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
    # QC
    min_proteins_per_run: int = 2000,
    # DE / GO thresholds
    pval_thresh: float = 0.01,
    fc_range: tuple = (1.0, 6.0),
) -> dict:
    """Run the standard proteomics pipeline on a DIA-NN report.

    Parameters
    ----------
    report_path : str
        Path to DIA-NN report (.parquet or .tsv).
    output_dir : str
        Root output directory; plots/ and tables/ subdirs are created.
    batch_substrings : dict or None
        ``{run_name_substring: batch_label}``. Longer substrings matched first.
        ``None`` → single batch 'all', no batch correction term.
    condition_substrings : dict or None
        ``{run_name_substring: condition_label}``. Required for DEA.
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
    min_proteins_per_run : int
        Minimum protein groups per run; runs below threshold are removed.
    pval_thresh : float
        P-value cutoff for DEA significance and GO gene selection.
    fc_range : tuple
        ``(min_abs_fc, max_abs_fc)`` window for selecting DE proteins.

    Returns
    -------
    dict
        Keys: ``pcadf``, ``imputed``, ``corrected``,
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
    # 2. Assign metadata from index substrings
    # ------------------------------------------------------------------
    print('[2/11] Assigning metadata...')
    runs = clean['Run'].unique()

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

    batches    = sorted(clean['Batch'].dropna().unique().tolist())
    conditions = sorted(clean['Condition'].dropna().unique().tolist())
    single_batch  = batch_substrings is None or (len(batches) == 1 and batches[0] == 'all')
    limma_batches = [] if single_batch else batches
    print(f'  Batches: {batches}')
    print(f'  Conditions: {conditions}')

    # ------------------------------------------------------------------
    # 3. QC: build matrix, filter runs, normalize
    # ------------------------------------------------------------------
    print('[3/11] QC and normalization...')
    fig = plot_quan_boxplots(clean, quan_cols=['PG.MaxLFQ'])
    _save_fig(fig, os.path.join(plots_dir, 'qc_quantities.png'))

    fullprotdf, pcadf = build_pcadf(clean, min_runs=0)

    counts = plot_pg_counts(fullprotdf)
    fig = plot_pg_hist(counts)
    _save_fig(fig, os.path.join(plots_dir, 'qc_pg_counts.png'))

    fullprotdf, clean, _ = filter_runs(
        fullprotdf, clean, min_proteins=min_proteins_per_run
    )
    fullprotdf, pcadf = build_pcadf(clean, min_runs=0)

    if normalize:
        if normalization_method == 'maxlfq':
            correction, _ = maxlfq_normalize(pcadf)
        else:
            correction, _ = median_normalize(pcadf)
        fullprotdf = apply_normalization(fullprotdf, pcadf, correction)
        # Rebuild pcadf from normalized fullprotdf (not raw clean)
        pcadf = (
            fullprotdf
            .pivot_table(index='RunID', columns='Protein.Group', values='PG.MaxLFQ')
            .replace(0, np.nan)
        )

    pcadf.to_csv(os.path.join(tables_dir, 'pcadf_normalized.csv'))

    # ------------------------------------------------------------------
    # 4. Imputation
    # ------------------------------------------------------------------
    print('[4/11] Imputation...')
    zerodf = pcadf.fillna(0)
    if impute:
        imputed = (iterative_impute(pcadf) if impute_method == 'iterative'
                   else knn_impute(pcadf))
        fig = plot_truth_vs_imputed(zerodf, imputed)
        _save_fig(fig, os.path.join(plots_dir, 'imputation_qc.png'))
        imputed.to_csv(os.path.join(tables_dir, 'pcadf_imputed.csv'))
    else:
        imputed = zerodf

    # ------------------------------------------------------------------
    # 5. Feature cut
    # ------------------------------------------------------------------
    print('[5/11] Feature selection...')
    fig = plot_runs_per_protein(pcadf)
    _save_fig(fig, os.path.join(plots_dir, 'runs_per_protein.png'))

    if feature_cut is True:
        proteins_to_keep = feature_cut_smooth_min(pcadf, plot=False)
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

    # ------------------------------------------------------------------
    # 6. Pre-correction PCA
    # ------------------------------------------------------------------
    print('[6/11] PCA (pre-correction)...')
    if condition_substrings is not None:
        try:
            _, _, clean_bybatch, _ = split_by_group(
                imputed_fc, clean, batches, conditions
            )
            ret = plot_pca_3d(
                imputed_fc, batches, conditions, clean_bybatch,
                title='Pre-correction PCA'
            )
            _save_fig(ret, os.path.join(plots_dir, 'pca_precorrection.png'))
        except Exception as exc:
            print(f'  Pre-correction PCA failed: {exc}')

    # ------------------------------------------------------------------
    # 7-9: DEA requires reference_condition and condition_substrings
    # ------------------------------------------------------------------
    if reference_condition is None or condition_substrings is None:
        print('[7-11/11] Skipping DEA/correction/volcano/GO (no reference_condition).')
        corrected    = imputed_fc.copy()
        limma_imputed  = None
        limma_noimpute = None
        go_results     = {}
    else:
        non_ref = [c for c in conditions if c != reference_condition]
        if not non_ref:
            raise ValueError(
                f'reference_condition={reference_condition!r} matches all '
                f'conditions: {conditions}'
            )

        # Per-run global missingness fraction (computed on pre-feature-cut pcadf)
        run_miss = (
            (pcadf.isna() | (pcadf == 0)).mean(axis=1).rename('global_missingness')
        )

        # ------------------------------------------------------------------
        # 7. Limma (batch + missingness + DEA in one model)
        # ------------------------------------------------------------------
        print('[7/11] Running limma...')
        tsv_imp = os.path.join(tables_dir, 'limma_imputed.tsv')
        tsv_noi = os.path.join(tables_dir, 'limma_noimpute.tsv')

        # Build extra_covariates DataFrame
        extra_cov_frames = []
        if missingness_covariate:
            extra_cov_frames.append(run_miss.reindex(imputed_fc.index).to_frame())

        if len(non_ref) == 1:
            # Pairwise: batches go into run_limma[_with_cov] as binary indicators
            cond_pat = non_ref[0]
            if extra_cov_frames:
                extra_cov = extra_cov_frames[0]  # just missingness; batches handled natively
                limma_imp_full = run_limma_with_cov(
                    imputed_fc, tsv_imp, cond_pat, limma_batches, extra_cov
                )
                limma_noi_full = run_limma_with_cov(
                    pcadf_fc, tsv_noi, cond_pat, limma_batches, extra_cov
                )
            else:
                limma_imp_full = run_limma(
                    imputed_fc, tsv_imp, cond_pat, limma_batches
                )
                limma_noi_full = run_limma(
                    pcadf_fc, tsv_noi, cond_pat, limma_batches
                )
            # Wrap in per-condition dicts for uniform downstream handling
            limma_imputed  = {non_ref[0]: limma_imp_full}
            limma_noimpute = {non_ref[0]: limma_noi_full}

        else:
            # Multicondition: encode batches as binary columns in extra_cov
            if limma_batches:
                for b in limma_batches:
                    bvec = (
                        imputed_fc.index.to_series()
                        .str.contains(b, regex=False)
                        .astype(float)
                        .rename(b)
                    )
                    extra_cov_frames.append(bvec.to_frame())

            cond_pats = [f'|{c}' for c in non_ref]

            def _split_multicond(full_df: pd.DataFrame, conds: list) -> dict:
                out = {}
                for cond in conds:
                    coef_c = f'Coef.{cond}'
                    pval_c = f'P.value.{cond}'
                    cols = [c for c in [coef_c, pval_c, 'adj.P.Val']
                            if c in full_df.columns]
                    sub = full_df[cols].rename(
                        columns={coef_c: 'Coef.cond', pval_c: 'P.value.cond'}
                    )
                    out[cond] = sub
                return out

            if extra_cov_frames:
                extra_cov = pd.concat(extra_cov_frames, axis=1)
                limma_imp_full = run_limma_multicond_cov(
                    imputed_fc, tsv_imp,
                    conditions=non_ref,
                    reference_condition=reference_condition,
                    extra_covariates=extra_cov,
                    condition_patterns=cond_pats,
                )
                limma_noi_full = run_limma_multicond_cov(
                    pcadf_fc, tsv_noi,
                    conditions=non_ref,
                    reference_condition=reference_condition,
                    extra_covariates=extra_cov,
                    condition_patterns=cond_pats,
                )
                limma_imputed  = _split_multicond(limma_imp_full, non_ref)
                limma_noimpute = _split_multicond(limma_noi_full, non_ref)
            else:
                # No covariates: each condition vs mean of others
                dir_imp = os.path.join(tables_dir, 'limma_multicond_imputed')
                dir_noi = os.path.join(tables_dir, 'limma_multicond_noimpute')
                limma_imputed  = run_limma_multicond(
                    imputed_fc, dir_imp, non_ref, limma_batches
                )
                limma_noimpute = run_limma_multicond(
                    pcadf_fc,  dir_noi, non_ref, limma_batches
                )
                # run_limma_multicond already uses Coef.cond / P.value.cond
                limma_imp_full = None
                limma_noi_full = None

        # ------------------------------------------------------------------
        # 8. Batch / missingness correction (residuals from same limma run)
        # ------------------------------------------------------------------
        print('[8/11] Applying corrections...')
        corrected = imputed_fc.copy()

        # Use the imputed full-DataFrame for computing corrections
        full_for_corr = (
            limma_imp_full if len(non_ref) > 1 or extra_cov_frames
            else next(iter(limma_imputed.values()))
        )

        if full_for_corr is not None:
            miss_aligned = run_miss.reindex(corrected.index).fillna(0.0)

            # Missingness covariate correction
            if missingness_covariate and 'Coef.global_missingness' in full_for_corr.columns:
                corrected = limma_covariate_correct(
                    corrected, full_for_corr,
                    miss_aligned, coef_col='Coef.global_missingness'
                )

            # Batch correction
            if limma_batches:
                if len(non_ref) == 1:
                    # Pairwise: limma_batch_correct handles Coef.{batch} columns
                    corrected = limma_batch_correct(corrected, full_for_corr)
                else:
                    # Multicondition: batches were encoded as binary covariates
                    for b in limma_batches:
                        coef_col = f'Coef.{b}'
                        if coef_col in full_for_corr.columns:
                            bvec = (
                                imputed_fc.index.to_series()
                                .str.contains(b, regex=False)
                                .astype(float)
                                .reindex(corrected.index)
                                .fillna(0.0)
                            )
                            corrected = limma_covariate_correct(
                                corrected, full_for_corr, bvec, coef_col
                            )

        # Post-correction PCA
        try:
            _, _, clean_bybatch, _ = split_by_group(
                corrected, clean, batches, conditions
            )
            ret = plot_pca_3d(
                corrected, batches, conditions, clean_bybatch,
                title='Post-correction PCA'
            )
            _save_fig(ret, os.path.join(plots_dir, 'pca_postcorrection.png'))
        except Exception as exc:
            print(f'  Post-correction PCA failed: {exc}')

        # ------------------------------------------------------------------
        # 9. Volcano plots
        # ------------------------------------------------------------------
        print('[9/11] Volcano plots...')
        for cond, ldf in limma_imputed.items():
            if 'Coef.cond' not in ldf.columns:
                continue
            try:
                fig = plot_volcano(
                    ldf,
                    coef_col='Coef.cond',
                    pval_col='P.value.cond',
                    title=f'{cond} vs {reference_condition}',
                )
                _save_fig(fig, os.path.join(plots_dir, f'volcano_{cond}.png'))
            except Exception as exc:
                print(f'  Volcano {cond} failed: {exc}')

        # ------------------------------------------------------------------
        # 10. GO enrichment
        # ------------------------------------------------------------------
        go_results = {}
        if go_analysis:
            print('[10/11] GO enrichment...')
            orgdb    = _ORGDB_MAP.get(go_organism, 'org.Hs.eg.db')
            universe = list(pcadf.columns)
            for cond, ldf in limma_imputed.items():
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
                            output_dir=os.path.join(tables_dir, f'go_{cond}'),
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
                    go_results[cond] = (up, down)
                    if not up.empty:
                        up.to_csv(
                            os.path.join(tables_dir, f'go_{cond}_up.tsv'),
                            sep='\t', index=False,
                        )
                    if not down.empty:
                        down.to_csv(
                            os.path.join(tables_dir, f'go_{cond}_down.tsv'),
                            sep='\t', index=False,
                        )
                    print(f'  {cond}: {len(up)} up, {len(down)} down GO terms')
                except Exception as exc:
                    print(f'  GO {cond} failed: {exc}')
        else:
            print('[10/11] GO enrichment skipped.')

    # ------------------------------------------------------------------
    # 11. RNA–protein correlation
    # ------------------------------------------------------------------
    if rna_path is not None:
        print('[11/11] RNA–protein correlation...')
        try:
            _rna_protein_correlation(corrected, rna_path, plots_dir)
        except Exception as exc:
            print(f'  RNA correlation failed: {exc}')
    else:
        print('[11/11] RNA correlation skipped.')

    print(f'Done. Outputs in: {output_dir}')
    return {
        'pcadf':         pcadf,
        'imputed':       imputed,
        'corrected':     corrected,
        'limma_imputed': limma_imputed,
        'limma_noimpute':limma_noimpute,
        'go_results':    go_results,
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

    results = run_pipeline(
        report_path=args.report_path,
        output_dir=args.output_dir,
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
        min_proteins_per_run=args.min_proteins_per_run,
        pval_thresh=args.pval_thresh,
        fc_range=(args.fc_min, args.fc_max),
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
