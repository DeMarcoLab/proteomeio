"""
proteomeio.process
==================
End-to-end proteomics pipeline: DIA-NN report → QC → limpa quantification
(dpc/dpcQuant, complete matrix with propagated standard errors) → limpa DEA
(dpcDE, batch + missingness in one model, precision-weighted by quantification
SEs) → GO enrichment.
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
        build_pcadf, filter_runs, split_by_group,
        feature_cut_smooth_min, run_limpa_pipeline,
        limma_covariate_correct, propagate_batch_correction_se,
        run_limpa_mds,
        go_enrichment, go_enrichment_clusterprofiler,
        detect_channels, normalize_to_channel, split_channels, sum_channels_report,
        fraction_new, fit_turnover, compare_turnover, CHANNEL_SEP,
        turnover_rates, compare_rates, estimate_growth_rate,
    )
    from .plotting import (
        plot_pg_counts, plot_pg_hist, plot_quan_boxplots, plot_pca_3d, plot_mds_se, plot_volcano,
        plot_turnover_curves, plot_turnover_k_scatter, plot_synthesis_degradation,
        plot_growth_rate_fit,
    )
    from .impute_plots import plot_truth_vs_imputed, plot_runs_per_protein
except ImportError:
    # Running as a standalone script (python process.py ...)
    import sys as _sys
    _sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from proteomeio.processing import (  # type: ignore[no-redef]
        fromreport, cleanreport, remove_contam_precursors, assign_metadata,
        build_pcadf, filter_runs, split_by_group,
        feature_cut_smooth_min, run_limpa_pipeline,
        limma_covariate_correct, propagate_batch_correction_se,
        run_limpa_mds,
        go_enrichment, go_enrichment_clusterprofiler,
        detect_channels, normalize_to_channel, split_channels, sum_channels_report,
        fraction_new, fit_turnover, compare_turnover, CHANNEL_SEP,
        turnover_rates, compare_rates, estimate_growth_rate,
    )
    from proteomeio.plotting import (  # type: ignore[no-redef]
        plot_pg_counts, plot_pg_hist, plot_quan_boxplots, plot_pca_3d, plot_mds_se, plot_volcano,
        plot_turnover_curves, plot_turnover_k_scatter, plot_synthesis_degradation,
        plot_growth_rate_fit,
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


_KNOWN_CONTAM_TAGS = ('Cont_', 'cRAP')


def _resolve_contam_tag(clean: pd.DataFrame, contam_tag: str):
    """Return the contaminant ``Protein.Group`` tag actually present in *clean*.

    Contaminant removal is a substring match, so a tag that matches nothing is a
    silent no-op — which is exactly what happens when the report was searched
    with a database whose prefix differs from the requested tag
    (``Cont_`` for 0602_Universal_Contaminants.fasta, ``cRAP`` for the older
    camprotR database).  ``contam_tag='auto'`` tries each known prefix in turn.

    Returns the resolved tag, or ``None`` when nothing matches (caller should
    then skip the removal step rather than run a no-op).
    """
    groups = clean['Protein.Group'].dropna().astype(str)

    if contam_tag != 'auto':
        if not groups.str.contains(contam_tag, regex=False).any():
            print(f'  Warning: contam_tag {contam_tag!r} matches no Protein.Group. '
                  'Contaminant removal would be a no-op — check which contaminant '
                  'FASTA the search used.')
            return None
        return contam_tag

    for tag in _KNOWN_CONTAM_TAGS:
        if groups.str.contains(tag, regex=False).any():
            print(f'  Contaminant tag auto-detected: {tag!r}')
            return tag

    tried = ', '.join(repr(t) for t in _KNOWN_CONTAM_TAGS)
    print(f'  Warning: no contaminant protein groups found (tried {tried}); '
          'skipping contaminant removal. Was a contaminant FASTA included in '
          'the search?')
    return None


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

    # Z-score each gene across samples for both matrices. The two inputs have
    # opposite orientation, so the axis differs:
    #   corrected is samples(runs) × proteins  → z-score each column (protein).
    #   rna is genes × samples                 → z-score each row (gene).
    # Both must be per-gene-across-samples for the pooled gene×sample scatter to
    # be a like-for-like correlation.
    prot_z = corrected.apply(lambda col: (col - col.mean()) / col.std(), axis=0)
    rna_z  = rna.sub(rna.mean(axis=1), axis=0).div(rna.std(axis=1), axis=0)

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

def _channel_contrast_groups(cov_frame, sample_meta, dea_channels, kinds,
                             reference_condition=None, dea_vs_mean=False):
    """Design + contrasts for the joint per-channel DE fit (multiplexed data).

    One indicator per ``{condition}_{channel}`` group except the first
    (absorbed into the intercept) is added to *cov_frame* (batch /
    missingness / extra covariates, shared by the channels of an MS run).
    Contrasts over the group means, for the channels in *dea_channels*:

    ``within``      ``{A}_vs_{B}__{ch}``: condition A vs B within one channel.
    ``interaction`` ``{A}_vs_{B}__{b}_over_{a}``: change of log(b/a) between
                    conditions (e.g. a turnover / fraction-new change).
    ``between``     ``{b}_vs_{a}__{C}``: channel b vs a within condition C.

    Channel pairs ``(a, b)`` follow the order of *dea_channels* (b after a,
    so L/M/H gives M_vs_L, H_vs_L, H_vs_M). Condition pairs follow the
    label-free scheme: all pairs, pairs against *reference_condition*, or
    each condition vs the mean of the others (``{A}_vs_others``).

    Returns ``(contrast_groups, contrast_names)``; empty when nothing is
    estimable.
    """
    groups = sorted(sample_meta['Condition'].dropna().unique())
    design = cov_frame.copy()
    clash = set(groups[1:]) & set(design.columns)
    if clash:
        raise ValueError(f'condition_channel group names clash with covariate/batch '
                         f'names: {sorted(clash)}')
    for g in groups[1:]:
        design[g] = (sample_meta['Condition'].reindex(design.index) == g).astype(float)
    group_set = set(groups)
    bio = sorted(c for c in sample_meta['BioCondition'].dropna().unique() if c != 'unknown')
    ch_pairs = [(a, b) for i, a in enumerate(dea_channels) for b in dea_channels[i + 1:]]

    def _cond_weights(ch):
        """{label: {group: weight}} for the condition comparisons in channel ch."""
        out = {}
        if len(bio) < 2:
            return out
        if dea_vs_mean:
            for f in bio:
                w = {f'{f}_{ch}': 1.0}
                for o in bio:
                    if o != f:
                        w[f'{o}_{ch}'] = -1.0 / (len(bio) - 1)
                out[f'{f}_vs_others'] = w
        else:
            if reference_condition:
                pairs = [(c, reference_condition) for c in bio if c != reference_condition]
            else:
                pairs = [(b, a) for i, a in enumerate(bio) for b in bio[i + 1:]]
            for f, r in pairs:
                out[f'{f}_vs_{r}'] = {f'{f}_{ch}': 1.0, f'{r}_{ch}': -1.0}
        return out

    weights: dict[str, dict] = {}
    if 'within' in kinds:
        for ch in dea_channels:
            for lbl, w in _cond_weights(ch).items():
                weights[f'{lbl}__{ch}'] = w
    if 'interaction' in kinds:
        for a, b in ch_pairs:
            wa, wb = _cond_weights(a), _cond_weights(b)
            for lbl in wb:
                w = dict(wb[lbl])
                for g, v in wa[lbl].items():
                    w[g] = w.get(g, 0.0) - v
                weights[f'{lbl}__{b}_over_{a}'] = w
    if 'between' in kinds:
        for c in sorted(sample_meta['BioCondition'].dropna().unique()):
            for a, b in ch_pairs:
                weights[f'{b}_vs_{a}__{c}'] = {f'{c}_{b}': 1.0, f'{c}_{a}': -1.0}

    coefs = ['(Intercept)'] + list(design.columns)
    cmat = {}
    for name, w in weights.items():
        absent = [g for g in w if g not in group_set]
        if absent:
            print(f'  Contrast {name} skipped: no samples in {absent}')
            continue
        vec = pd.Series(0.0, index=coefs)
        for g, v in w.items():
            if g != groups[0]:
                vec[g] += v
        cmat[name] = vec
    if not cmat:
        return [], []
    contrasts = pd.DataFrame(cmat)
    block = sample_meta['MS.Run'].reindex(design.index)
    group = {'name': 'channels', 'design': design, 'conditions': list(design.columns),
             'block': block, 'contrasts': contrasts}
    return [group], list(contrasts.columns)


def _analyze(
    diann_report: pd.DataFrame,
    output_dir: str,
    *,
    run_metadata,
    batch_substrings,
    condition_substrings,
    reference_condition,
    rna_path,
    remove_contaminants,
    contam_tag,
    feature_cut,
    go_analysis,
    go_method,
    go_organism,
    go_ontology,
    missingness_covariate,
    extra_covariates,
    dea_vs_mean,
    recompute,
    min_proteins_per_run,
    pval_thresh,
    fc_range,
    rscript,
    mx: dict | None = None,
) -> dict:
    """Steps 1 (clean) to 9 of :func:`run_pipeline` on an already-loaded report.

    ``mx`` is ``None`` for a label-free report (or a channel-summed total,
    which is label-free shaped). For a per-channel multiplexed report (output
    of :func:`split_channels`, ``Run`` = ``"{MS.Run}#{Channel}"``,
    ``Condition`` = ``"{condition}_{channel}"``) it holds
    ``{'dea_channels': [...], 'channel_contrasts': (...)}`` and switches on:
    MS-run-level run filtering, feature cut and missingness covariate; one
    joint DE fit blocked on ``MS.Run`` with explicit channel contrasts.
    """
    plots_dir  = os.path.join(output_dir, 'plots')
    tables_dir = os.path.join(output_dir, 'tables')
    os.makedirs(plots_dir,  exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Clean (the report itself is loaded by run_pipeline)
    # ------------------------------------------------------------------
    clean = cleanreport(diann_report)
    if remove_contaminants:
        tag = _resolve_contam_tag(clean, contam_tag)
        if tag is not None:
            n_before = clean['Protein.Group'].nunique()
            clean = remove_contam_precursors(clean, contam_tag=tag)
            n_after = clean['Protein.Group'].nunique()
            print(f'  Contaminant removal ({tag!r}): '
                  f'{n_before} -> {n_after} protein groups')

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
        # Only one distinct batch value in play -> nothing to correct for,
        # regardless of what that value happens to be labelled.
        single_batch = len(clean['Batch'].dropna().unique().tolist()) <= 1

    # Drop runs not present in metadata (intentionally excluded by the caller)
    unassigned = clean.loc[clean['Batch'].isna(), 'Run'].unique().tolist()
    if unassigned:
        print(f'  Dropping {len(unassigned)} run(s) with no metadata assignment.')
        clean = clean.loc[clean['Batch'].notna()].copy()

    batches    = sorted(clean['Batch'].dropna().unique().tolist())
    conditions = sorted(clean['Condition'].dropna().unique().tolist())
    # single_batch already set above.
    # One indicator column per NON-reference batch (n-1 of them), not one per
    # batch: an indicator for every batch alongside the intercept is
    # collinear (they sum to 1 for every run), which R resolves by silently
    # dropping one coefficient as "not estimable". batches[0] is the
    # implicit reference, absorbed into the intercept.
    limma_batches = [] if single_batch else batches[1:]
    print(f'  Batches: {batches}')
    print(f'  Conditions: {conditions}')

    # _id_col is used below to filter clean when loading pcadf from cache
    _id_col = 'RunID' if 'RunID' in clean.columns else 'Run'

    # ------------------------------------------------------------------
    # 3. QC: build matrix, filter runs
    # ------------------------------------------------------------------
    # NOTE: this QC-stage ``pcadf`` (PG.MaxLFQ-based, real NaNs) is *not* the
    # matrix used for quantification/DEA any more (that's limpa's ``quant``,
    # built in step 5) — it is kept purely to drive QC plots, run filtering,
    # and feature-cut protein selection, which don't need to change.
    _qc_cache = os.path.join(tables_dir, 'pcadf_qc.csv')
    if not recompute and os.path.exists(_qc_cache):
        print('[3/9] Loading QC matrix from cache (recompute=False)...')
        pcadf = pd.read_csv(_qc_cache, index_col=0)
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
        single_batch = len(batches) <= 1
        limma_batches = [] if single_batch else batches[1:]
        fullprotdf, _ = build_pcadf(clean, min_runs=0)
    else:
        print('[3/9] QC...')
        fig = plot_quan_boxplots(clean, quan_cols=['PG.MaxLFQ'])
        _save_fig(fig, os.path.join(plots_dir, 'qc_quantities.png'))

        fullprotdf, pcadf = build_pcadf(clean, min_runs=0)

        fig_pgbar, counts = plot_pg_counts(fullprotdf)
        _save_fig(fig_pgbar, os.path.join(plots_dir, 'qc_pg_counts_bar.png'))
        fig = plot_pg_hist(counts)
        _save_fig(fig, os.path.join(plots_dir, 'qc_pg_hist.png'))

        # Multiplexed: an MS run passes on its best channel and keeps or
        # loses all its channels together (pulse-sparse channels don't drop it).
        fullprotdf, clean, _run_counts = filter_runs(
            fullprotdf, clean, min_proteins=min_proteins_per_run,
            group_col='MS.Run' if mx is not None else None,
        )
        if clean.empty:
            _max_pg = int(_run_counts['n_proteins'].max()) if not _run_counts.empty else 0
            raise ValueError(
                f'All runs were removed by filter_runs (min_proteins_per_run={min_proteins_per_run}). '
                f'The highest per-run protein count in this dataset is {_max_pg}. '
                f'Re-run with min_proteins_per_run={max(1, _max_pg // 2)} or lower.'
            )
        fullprotdf, pcadf = build_pcadf(clean, min_runs=0)

        pcadf.to_csv(_qc_cache)

    # build_pcadf() doesn't name its index; the QC-boxplot melt below (and
    # cache round-tripping) rely on it being 'RunID'.
    pcadf.index.name = 'RunID'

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
    # 4. Feature selection (drives which proteins survive into the
    #    returned/plotted matrices — quantification itself, in step 5,
    #    still runs on every QC-passed protein so limpa's empirical Bayes
    #    variance shrinkage sees the full protein set).
    # ------------------------------------------------------------------
    print('[4/9] Feature selection...')
    # Multiplexed: feature cut and the missingness covariate are judged per
    # MS run (protein present in any channel), not per channel-sample — the
    # heavy channel's sparsity early in a pulse is biology (it tracks pulse
    # time), and would otherwise drop proteins / be regressed out.
    if mx is not None:
        runid_to_ms = (fullprotdf.drop_duplicates('RunID')
                       .set_index('RunID')['MS.Run'].reindex(pcadf.index))
        pcadf_sel = pcadf.groupby(runid_to_ms).max()
    else:
        pcadf_sel = pcadf
    fig = plot_runs_per_protein(pcadf_sel)
    _save_fig(fig, os.path.join(plots_dir, 'runs_per_protein.png'))

    if feature_cut is True:
        _pre_figs = set(plt.get_fignums())
        proteins_to_keep = feature_cut_smooth_min(pcadf_sel, plot=True)
        for _fn in sorted(set(plt.get_fignums()) - _pre_figs):
            _save_fig(plt.figure(_fn),
                      os.path.join(plots_dir, 'feature_cut_smoothed_variance.png'))
    elif feature_cut is not False and isinstance(feature_cut, int):
        n = feature_cut
        missing_counts = (pcadf_sel.isna() | (pcadf_sel == 0)).sum(axis=0)
        proteins_to_keep = missing_counts[missing_counts <= n].index
        print(f'  Feature cut (missing > {n} runs): '
              f'keeping {len(proteins_to_keep)}/{len(pcadf_sel.columns)} proteins')
    else:
        proteins_to_keep = pcadf_sel.columns

    pcadf_fc = pcadf[proteins_to_keep]

    # Post-filtering QC boxplot (RunID index → long format)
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
    # 5. limpa quantification + differential expression
    # ------------------------------------------------------------------
    _meaningful_conditions = [c for c in conditions if c != 'unknown']

    # Raw DIA-NN Run <-> RunID lookups. limpa's readDIANN preserves raw Run
    # names as column names, but the rest of the pipeline indexes matrices
    # by RunID ("{Run}-{Batch}|{Condition}"), so results get remapped below.
    run_to_runid = fullprotdf.drop_duplicates('Run').set_index('Run')['RunID']
    runid_to_run_map = dict(zip(run_to_runid.values, run_to_runid.index))
    run_to_runid_map = run_to_runid.to_dict()
    run_meta_df = clean.drop_duplicates('Run').set_index('Run')[['Batch', 'Condition']]

    # Per-run global missingness fraction, computed on the pre-feature-cut
    # QC-stage pcadf (RunID-indexed) — used both for the design matrix
    # (remapped to raw Run) and for batch/missingness correction below
    # (kept RunID-indexed).
    run_miss = (pcadf_sel.isna() | (pcadf_sel == 0)).mean(axis=1).rename('global_missingness')
    if mx is not None:
        # MS-run-level missingness, broadcast to each channel-sample (RunID).
        run_miss = runid_to_ms.map(run_miss).rename('global_missingness')
    run_miss_by_run = run_miss.rename(index=lambda rid: runid_to_run_map.get(rid, rid))

    cov_frame = pd.DataFrame(index=sorted(run_meta_df.index))
    if missingness_covariate:
        cov_frame['global_missingness'] = run_miss_by_run.reindex(cov_frame.index).fillna(0.0)
    for b in limma_batches:
        cov_frame[b] = (run_meta_df['Batch'].reindex(cov_frame.index) == b).astype(float)

    # Extra user-supplied continuous covariates (e.g. cell-cycle score), keyed by
    # raw Run name — normalised the same way as run_metadata's DataFrame form.
    extra_cov_df = None
    if extra_covariates is not None:
        if isinstance(extra_covariates, dict):
            extra_cov_df = pd.DataFrame.from_dict(extra_covariates, orient='index')
        else:
            extra_cov_df = extra_covariates.copy()
            extra_cov_df.columns = [str(c).lower() if str(c).lower() == 'run' else c
                                     for c in extra_cov_df.columns]
            if 'run' in extra_cov_df.columns:
                extra_cov_df = extra_cov_df.set_index('run')
        extra_cov_cols = list(extra_cov_df.columns)
        for col in extra_cov_cols:
            cov_frame[col] = extra_cov_df[col].reindex(cov_frame.index).astype(float)
    else:
        extra_cov_cols = []

    def _build_design(focals: list[str]) -> pd.DataFrame:
        d = cov_frame.copy()
        for c in focals:
            d[c] = (run_meta_df['Condition'].reindex(d.index) == c).astype(float)
        return d

    def _extract_cond(full_df: pd.DataFrame, cond: str) -> pd.DataFrame:
        coef_c, pval_c, adj_c, se_c = (
            f'Coef.{cond}', f'P.value.{cond}', f'adj.P.Val.{cond}', f'SE.{cond}'
        )
        keep = [c for c in full_df.columns
                if c in {coef_c, pval_c, adj_c, se_c} or c.startswith('Coef.')]
        return full_df[keep].rename(columns={
            coef_c: 'Coef.cond',
            pval_c: 'P.value.cond',
            adj_c:  'adj.P.Val.cond',
            se_c:   'SE.cond',
        })

    contrast_groups: list[dict] = []
    group_focals: dict[str, list[tuple[str, str]]] = {}
    mx_contrasts: list[str] = []

    if mx is not None:
        print('[5/9] Building per-channel design + contrasts (blocked on MS run)...')
        sample_meta = clean.drop_duplicates('Run').set_index('Run')
        if 'Time' in sample_meta.columns:
            _nt = sample_meta.groupby('BioCondition')['Time'].nunique()
            if (_nt > 1).any():
                print('  Warning: pulse time varies within condition(s) '
                      f'{_nt[_nt > 1].index.tolist()}; per-channel DE pools those '
                      'time points. Fold time into the condition labels to compare '
                      'like with like (turnover fitting uses time separately).')
        contrast_groups, mx_contrasts = _channel_contrast_groups(
            cov_frame, sample_meta, mx['dea_channels'], mx['channel_contrasts'],
            reference_condition=reference_condition, dea_vs_mean=dea_vs_mean,
        )
        if not contrast_groups:
            print('  No estimable channel contrasts; quantifying without DEA...')
    elif len(_meaningful_conditions) < 2:
        print(f'[5/9] Fewer than 2 conditions defined ({_meaningful_conditions}); '
              f'quantifying without DEA...')
    else:
        print('[5/9] Building DEA contrast groups...')
        if dea_vs_mean:
            # Each condition vs mean of all others
            for focal in conditions:
                name = f'{focal}_vs_others'
                design = _build_design([focal])
                contrast_groups.append({
                    'name': name, 'design': design, 'conditions': list(design.columns),
                })
                group_focals[name] = [(focal, f'non_{focal}')]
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
            # Group by ref to minimise limpa DE calls
            pairs_sorted = sorted(pairs, key=lambda x: x[1])
            i = 0
            while i < len(pairs_sorted):
                ref = pairs_sorted[i][1]
                focals = [f for f, r in pairs_sorted if r == ref]
                name = f'vs_{ref}'
                design = _build_design(focals)
                contrast_groups.append({
                    'name': name, 'design': design, 'conditions': list(design.columns),
                })
                group_focals[name] = [(f, ref) for f in focals]
                i += len(focals)

    # Natural-scale (unlogged) precursor-level report for limpa's readDIANN.
    # cleanreport() log-transformed Precursor.Normalised; undo that here.
    # No protein-group restriction: quantify every QC-passed protein so
    # limpa's empirical Bayes shrinkage has the full protein set to work
    # with; the feature-cut proteins_to_keep list is applied afterward.
    _report_cols = [c for c in
                    ['Run', 'Precursor.Id', 'Protein.Group', 'Protein.Names',
                     'Genes', 'Proteotypic', 'Precursor.Normalised',
                     'Q.Value', 'Lib.Q.Value', 'Lib.PG.Q.Value']
                    if c in clean.columns]
    limpa_input = clean[_report_cols].copy()
    limpa_input['Precursor.Normalised'] = np.exp(
        limpa_input['Precursor.Normalised'].astype('float')
    )
    limpa_report_path = os.path.join(tables_dir, 'limpa_input_report.parquet')
    limpa_input.to_parquet(limpa_report_path, index=False)

    limpa_out_dir = os.path.join(tables_dir, 'limpa')
    limpa_result = run_limpa_pipeline(
        limpa_report_path, limpa_out_dir, contrast_groups, rscript=rscript,
    )

    quant    = limpa_result['protein_quant'].rename(index=run_to_runid_map)
    quant_se = limpa_result['protein_se'].rename(index=run_to_runid_map)
    protein_genes = limpa_result['protein_genes']
    peptide_quant = limpa_result['peptide_quant']
    peptide_se    = limpa_result['peptide_se']

    fig = plot_truth_vs_imputed(pcadf.fillna(0), quant.reindex(columns=pcadf.columns))
    _save_fig(fig, os.path.join(plots_dir, 'quantification_qc.png'))

    # ------------------------------------------------------------------
    # 6. Batch / missingness correction (uses the first contrast group's
    #    DE fit — covariate coefficients are shared across all groups)
    # ------------------------------------------------------------------
    print('[6/9] Applying corrections...')
    dea_full = (limpa_result['dea'][contrast_groups[0]['name']]
                if contrast_groups else None)

    def _apply_corrections(mat: pd.DataFrame, se_mat: pd.DataFrame):
        out, out_se = mat.copy(), se_mat.copy()
        if dea_full is None:
            return out, out_se
        miss_aligned = run_miss.reindex(out.index).fillna(0.0)
        if missingness_covariate and 'Coef.global_missingness' in dea_full.columns:
            out = limma_covariate_correct(
                out, dea_full, miss_aligned, coef_col='Coef.global_missingness'
            )
            out_se = propagate_batch_correction_se(
                out_se, dea_full['SE.global_missingness'], miss_aligned
            )
        for b in limma_batches:
            coef_col, se_col = f'Coef.{b}', f'SE.{b}'
            if coef_col in dea_full.columns:
                bvec = (
                    mat.index.to_series()
                    .str.contains(b, regex=False)
                    .astype(float)
                    .reindex(out.index)
                    .fillna(0.0)
                )
                out = limma_covariate_correct(out, dea_full, bvec, coef_col)
                if se_col in dea_full.columns:
                    out_se = propagate_batch_correction_se(out_se, dea_full[se_col], bvec)
        for col in extra_cov_cols:
            coef_col, se_col = f'Coef.{col}', f'SE.{col}'
            if coef_col in dea_full.columns:
                cov_aligned = (
                    extra_cov_df[col]
                    .rename(index=run_to_runid_map)
                    .reindex(out.index)
                    .fillna(0.0)
                )
                out = limma_covariate_correct(out, dea_full, cov_aligned, coef_col)
                if se_col in dea_full.columns:
                    out_se = propagate_batch_correction_se(out_se, dea_full[se_col], cov_aligned)
        return out, out_se

    corrected, corrected_se = _apply_corrections(quant, quant_se)

    quant_fc         = quant[proteins_to_keep.intersection(quant.columns)]
    quant_se_fc       = quant_se[proteins_to_keep.intersection(quant_se.columns)]
    corrected_fc      = corrected[proteins_to_keep.intersection(corrected.columns)]
    corrected_se_fc   = corrected_se[proteins_to_keep.intersection(corrected_se.columns)]

    # ------------------------------------------------------------------
    # 7. PCA (pre- and post-correction) + SE-weighted MDS
    # ------------------------------------------------------------------
    print('[7/9] PCA...')
    for _pca_mat, _pca_tag in [(quant_fc, 'quantified_uncorrected'),
                                (corrected_fc, 'quantified_corrected')]:
        try:
            ret = plot_pca_3d(
                _pca_mat, batches, conditions, {},
                run_labels=run_labels,
                title=f'PCA ({_pca_tag.replace("_", " ")})',
            )
            _save_fig(ret, os.path.join(plots_dir, f'pca_{_pca_tag}.png'))
        except Exception as exc:
            print(f'  PCA {_pca_tag} failed: {exc}')

    mds_results: dict[str, pd.DataFrame] = {}
    if quant_fc.shape[0] >= 3:
        for _mds_mat, _mds_se, _mds_tag in [
            (quant_fc, quant_se_fc, 'quantified_uncorrected'),
            (corrected_fc, corrected_se_fc, 'quantified_corrected'),
        ]:
            try:
                coords = run_limpa_mds(
                    _mds_mat, _mds_se,
                    os.path.join(tables_dir, f'mds_{_mds_tag}.csv'),
                    rscript=rscript,
                )
                mds_results[_mds_tag] = coords
                fig = plot_mds_se(
                    coords, batches, conditions,
                    run_labels=run_labels,
                    title=f'SE-weighted MDS ({_mds_tag.replace("_", " ")})',
                )
                _save_fig(fig, os.path.join(plots_dir, f'mds_{_mds_tag}.png'))
            except Exception as exc:
                print(f'  MDS {_mds_tag} failed: {exc}')
    else:
        print('  MDS skipped (fewer than 3 runs).')

    # ------------------------------------------------------------------
    # 8. DE results, volcano plots, GO enrichment
    # ------------------------------------------------------------------
    dea: dict[str, pd.DataFrame] = {}
    if mx is not None and contrast_groups:
        full_df = limpa_result['dea'][contrast_groups[0]['name']]
        _other = set(mx_contrasts)
        for key in mx_contrasts:
            cond_df = _extract_cond(full_df, key)
            cond_df = cond_df.drop(columns=[f'Coef.{k}' for k in _other - {key}
                                            if f'Coef.{k}' in cond_df.columns])
            dea[key] = cond_df.loc[cond_df.index.intersection(proteins_to_keep)]
        contrast_groups_for_keys = []
    else:
        contrast_groups_for_keys = contrast_groups
    for group in contrast_groups_for_keys:
        full_df = limpa_result['dea'][group['name']]
        for focal, ref in group_focals[group['name']]:
            key = f'{focal}_vs_others' if dea_vs_mean else f'{focal}_vs_{ref}'
            cond_df = _extract_cond(full_df, focal)
            dea[key] = cond_df.loc[cond_df.index.intersection(proteins_to_keep)]

    print('[8/9] Volcano plots + GO enrichment...')
    go_results: dict = {}
    for key, ldf in dea.items():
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

    if go_analysis and dea:
        orgdb    = _ORGDB_MAP.get(go_organism, 'org.Hs.eg.db')
        universe = list(pcadf.columns)
        for key, ldf in dea.items():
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
    elif not dea:
        print('  GO enrichment skipped (no DEA results).')
    else:
        print('  GO enrichment skipped (go_analysis=False).')

    # ------------------------------------------------------------------
    # 9. RNA–protein correlation
    # ------------------------------------------------------------------
    if rna_path is not None:
        print('[9/9] RNA–protein correlation...')
        try:
            _rna_protein_correlation(corrected_fc, rna_path, plots_dir)
        except Exception as exc:
            print(f'  RNA correlation failed: {exc}')
    else:
        print('[9/9] RNA correlation skipped.')

    # ------------------------------------------------------------------
    # Missingness mask: which proteins were NOT quantified pre-limpa.
    # ------------------------------------------------------------------
    # limpa's protein_quant ('quant'/'corrected') is a complete, empirical-Bayes-
    # quantified matrix — it has no missing values at all, by construction. The
    # only place "was this protein actually detected for this run" survives is
    # the pre-limpa QC-stage pcadf (real NaNs; build_pcadf also nulls literal
    # zeros there). Reindex it (label-based, not positional — pcadf's index/
    # columns come from Python sets and aren't guaranteed to be in the same
    # order as limpa's output, and pcadf's protein columns are a superset of
    # corrected_fc's once feature_cut has dropped some) onto corrected_fc's
    # final run x protein grid, so True/index alignment is unambiguous for
    # anyone consuming results['corrected'] alongside this mask.
    missing_mask = pcadf.isna().reindex(index=corrected_fc.index, columns=corrected_fc.columns)

    print(f'Done. Outputs in: {output_dir}')
    extra_out = {}
    if mx is not None:
        _cols = [c for c in ['MS.Run', 'Channel', 'BioCondition', 'Batch', 'Condition', 'Time']
                 if c in clean.columns]
        samples = clean.drop_duplicates('Run').set_index('Run')[_cols]
        samples = samples.rename(index=run_to_runid_map).reindex(quant.index)
        samples.index.name = 'RunID'
        extra_out['samples'] = samples
    return {
        **extra_out,
        'pcadf_qc':      pcadf,
        'pcadf':         quant_fc,
        'se':            quant_se_fc,
        'corrected':     corrected_fc,
        'corrected_se':  corrected_se_fc,
        'missing_mask':  missing_mask,
        'dea':           dea,
        'go_results':    go_results,
        'mds':           mds_results,
        'protein_genes': protein_genes,
        'peptide_quant': peptide_quant,
        'peptide_se':    peptide_se,
    }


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
    remove_contaminants: bool = True,
    contam_tag: str = 'auto',
    feature_cut: Union[bool, int] = True,
    go_analysis: bool = True,
    # Method choices
    go_method: str = 'clusterprofiler-universe', # 'clusterprofiler-universe' | 'gseapy'
    go_organism: str = 'hsapiens',
    go_ontology: str = 'BP',
    # DEA (limpa dpcDE)
    missingness_covariate: bool = True,
    extra_covariates: Union[dict, pd.DataFrame, None] = None,
    dea_vs_mean: bool = False,
    # Caching
    recompute: bool = False,
    # QC
    min_proteins_per_run: int = 2000,
    # DE / GO thresholds
    pval_thresh: float = 0.01,
    fc_range: tuple = (1.0, 6.0),
    rscript: str = 'Rscript',
    # Multiplexed (SILAC / plexDIA) reports — ignored for label-free reports
    channels: list | None = None,
    sum_channels: list | None = None,
    normalize_channel: str | None = None,
    channel_qval: float = 0.01,
    channel_contrasts: tuple = ('within', 'interaction', 'between'),
    turnover: dict | None = None,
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
        Either form may add a numeric ``time`` (pulse duration) per run, used
        by ``turnover`` for multiplexed reports.
        When provided, ``batch_substrings`` and ``condition_substrings`` are ignored.
    batch_substrings : dict or None
        ``{run_name_substring: batch_label}``. Longer substrings matched first.
        ``None`` → single batch 'all', no batch correction term. With 2+
        distinct batches, the alphabetically-first batch is the implicit
        reference (absorbed into the intercept); the DEA design gets one
        indicator column per *other* batch (n-1 columns for n batches),
        not one per batch — including all n would be collinear with the
        intercept.
        Ignored when ``run_metadata`` is provided.
    condition_substrings : dict or None
        ``{run_name_substring: condition_label}``. Required for DEA unless ``run_metadata`` is provided.
        Ignored when ``run_metadata`` is provided.
    reference_condition : str or None
        Reference condition for DEA. Required for DEA.

    With fewer than two distinct (non-``'unknown'``) conditions — no
    ``condition_substrings``/``run_metadata`` condition given, or exactly one
    condition label across all runs — DEA, batch/missingness correction,
    volcano plots, and GO enrichment are all skipped automatically (``dea``
    and ``go_results`` come back empty). Quantification, QC, feature
    selection, and PCA still run and are returned normally, so you always
    get a usable quantified matrix even for a single-condition dataset.
    contam_keywords : list or None
        Run-name substrings excluded as blanks/washes (default DIA-NN set).
    rna_path : str or None
        Path to genes×samples RNA CSV for protein–RNA correlation.
    remove_contaminants : bool
        Remove contaminant-overlapping protein groups.
    contam_tag : str
        Substring identifying contaminant ``Protein.Group`` entries.
        ``'auto'`` (default) detects the prefix present in the report, trying
        ``'Cont_'`` (0602_Universal_Contaminants.fasta) then ``'cRAP'`` (older
        camprotR database).  Pass an explicit tag to force one.  When the tag
        matches nothing the step is skipped with a warning rather than running
        as a silent no-op.
    feature_cut : bool or int
        ``True``  → smooth-min NaN threshold (``feature_cut_smooth_min``), computed
        on the pre-quantification QC matrix.
        ``int n`` → drop proteins missing in more than n runs (same QC matrix).
        ``False`` → keep all detected proteins.
        Quantification itself (limpa's ``dpc``/``dpcQuant``) always runs on every
        QC-passed protein regardless of this setting; ``feature_cut`` only
        controls which proteins survive into the returned/plotted matrices.
    go_analysis : bool
        Run GO enrichment.
    go_method : str
        ``'clusterprofiler-universe'`` (default) or ``'gseapy'``.
    go_organism : str
        Organism code: ``'hsapiens'``, ``'mmusculus'``, etc.
    go_ontology : str
        GO ontology for clusterProfiler: ``'BP'``, ``'CC'``, ``'MF'``, ``'ALL'``.
    missingness_covariate : bool
        Add per-run global missingness as a continuous covariate in the DEA design.
    extra_covariates : dict or DataFrame or None
        Additional continuous per-run covariates to add to the DEA design (and to
        the returned ``corrected``/``corrected_se``, same mechanism as
        ``missingness_covariate``/batch). Dict form: ``{run_name: {col: value, ...}}``.
        DataFrame form: indexed by raw ``Run`` name (or with a ``run`` column),
        one column per covariate; column names become ``Coef.<name>`` in the DEA
        output directly, so name them accordingly (e.g. ``g2m_minus_s_score``).
    dea_vs_mean : bool
        ``False`` (default): all unique pairwise comparisons; keys ``'{cond}_vs_{ref}'``.
        When ``reference_condition`` is also given, only comparisons against that
        reference are computed (backwards-compatible single-reference mode).
        ``True``: each condition vs mean of all others; keys ``'{cond}_vs_others'``.
    recompute : bool
        ``False`` (default): load the QC matrix from CSV cache in ``tables/`` if
        available, skipping that step. ``True``: always recompute from raw data.
        (Quantification itself is not cached — it always (re)runs, since it's
        cheap relative to re-parsing/QC-filtering a large report.)
    min_proteins_per_run : int
        Minimum protein groups per run; runs below threshold are removed.
    pval_thresh : float
        P-value cutoff for DEA significance and GO gene selection.
    fc_range : tuple
        ``(min_abs_fc, max_abs_fc)`` window for selecting DE proteins.
    rscript : str
        Path to the ``Rscript`` executable used for limpa and GO enrichment.
        Defaults to ``'Rscript'`` (resolved via PATH). Pass an absolute path
        (e.g. ``'/usr/local/bin/Rscript'``) if the conda-env R lacks packages
        that are installed in a system R.

    channels : list or None
        Multiplexed reports only: channels to analyse (default: all found in
        ``Channel``). Their order sets the direction of channel contrasts
        (later over earlier, e.g. L, M, H gives ``H_vs_M``).
    sum_channels : list or None
        Channels to add together (unlogged, per precursor) into a
        total-protein report, analysed exactly like a label-free report under
        ``output_dir/total/`` — e.g. ``['M', 'H']`` for pulsed SILAC. A
        channel missing for a precursor counts as 0 and ``Channel.Q.Value``
        is not applied to the sum. ``None``: no total.
    normalize_channel : str or None
        Spike-in / reference channel. When set, precursor quantities are
        rebuilt from un-normalised ``Precursor.Quantity`` and every channel
        of a run is shifted by that run's offset in this channel only
        (:func:`proteomeio.processing.normalize_to_channel`). The channel is
        still quantified but left out of DE contrasts. ``None``: DIA-NN's
        ``Precursor.Normalised`` (its ``--channel-run-norm`` /
        ``--channel-spec-norm``) is used as-is.
    channel_qval : float
        ``Channel.Q.Value`` cutoff for the per-channel analysis.
    channel_contrasts : tuple
        Per-channel DE contrasts, any of ``'within'`` (conditions within a
        channel), ``'interaction'`` (change in a channel ratio between
        conditions) and ``'between'`` (channels within a condition). All are
        estimated from one joint limpa fit with the MS run as a blocking
        factor; channels act as an extra condition axis
        (``Condition = '{condition}_{channel}'``).
    turnover : dict or None
        ``{'new': 'H', 'old': 'M'}`` (either side may be a list of channels):
        compute fraction new = new / (new + old) per MS run and protein and
        fit ``1 - exp(-k t)`` per protein and condition. Requires a numeric
        ``time`` per run in ``run_metadata`` (one pulse time is enough);
        results go to ``output_dir/turnover/``. Only measured values are
        used: a run's fraction for a protein needs the protein observed in
        both the new and old channels of that run (``Channel.Q.Value``-passing,
        i.e. not limpa-imputed). Optional keys: ``'use_imputed': True`` to
        use limpa's complete (imputed) matrix instead; ``'min_points'``
        (default 3) runs with a measured fraction per protein/condition;
        ``'min_times'`` (default 1) distinct pulse times;
        ``'doubling_time'`` or ``'growth_rate'`` (float, or dict per
        condition; time units as ``time``; or ``'estimate'`` /
        ``'estimate_by_condition'`` to infer it from the lower edge of the
        turnover-rate distribution with
        :func:`proteomeio.processing.estimate_growth_rate`) to also derive steady-state
        degradation ``k_deg = k - ln2/doubling_time`` and synthesis
        ``k_syn = k * abundance(new + old)``
        (:func:`proteomeio.processing.turnover_rates`), compared between
        conditions with :func:`proteomeio.processing.compare_rates`.

    Returns
    -------
    dict
        **Multiplexed reports** (two or more channels in ``Channel``) return
        ``{'channels': <per-channel results, keys below plus 'samples'>,
        'total': <keys below> or None, 'turnover': dict or None,
        'channel_info': dict}``. Label-free reports return:

        ``pcadf_qc`` : pre-quantification QC matrix (``PG.MaxLFQ``-based, real
        NaNs) — diagnostic only, not used for DEA.
        ``pcadf`` : limpa-quantified protein matrix (natural log), uncorrected,
        feature-cut. Complete (no NaNs).
        ``se`` : per-cell standard errors matching ``pcadf``.
        ``corrected`` / ``corrected_se`` : batch/missingness-corrected versions
        of ``pcadf``/``se`` (uncertainty from the correction coefficients is
        propagated into ``corrected_se`` via :func:`propagate_batch_correction_se`).
        ``dea`` : ``dict[comparison_key, DataFrame]`` with standardised
        ``Coef.cond`` / ``P.value.cond`` / ``adj.P.Val.cond`` / ``SE.cond`` columns.
        ``go_results`` : ``dict[comparison_key, (up, down)]``.
        ``mds`` : ``dict['quantified_uncorrected' | 'quantified_corrected', DataFrame]``
        — SE-weighted MDS ("leading z-statistic") coordinates from
        :func:`proteomeio.processing.run_limpa_mds`, one per PCA panel.
        Empty if there are fewer than 3 runs.
        ``protein_genes`` : per-protein annotation/QC (``NPeptides``, ``PropObs``)
        from limpa's ``dpcQuant``.
        ``peptide_quant`` / ``peptide_se`` : precursor-level quantities/SEs from
        limpa's ``dpcImpute`` — not used elsewhere in this pipeline, provided for
        manual/ad-hoc per-precursor inspection.
    """
    print('[1/11] Loading report...')
    diann_report = fromreport(report_path, contamkw=contam_keywords)

    common = dict(
        reference_condition=reference_condition, rna_path=rna_path,
        remove_contaminants=remove_contaminants, contam_tag=contam_tag,
        feature_cut=feature_cut, go_analysis=go_analysis, go_method=go_method,
        go_organism=go_organism, go_ontology=go_ontology,
        missingness_covariate=missingness_covariate,
        extra_covariates=extra_covariates, dea_vs_mean=dea_vs_mean,
        recompute=recompute, min_proteins_per_run=min_proteins_per_run,
        pval_thresh=pval_thresh, fc_range=fc_range, rscript=rscript,
    )

    found = detect_channels(diann_report)
    if len(found) < 2:
        if any(v is not None for v in (channels, sum_channels, normalize_channel, turnover)):
            print('  Warning: report is not multiplexed (no Channel values); '
                  'channel options ignored.')
        return _analyze(
            diann_report, output_dir,
            run_metadata=run_metadata, batch_substrings=batch_substrings,
            condition_substrings=condition_substrings, **common,
        )

    return _run_multiplex(
        diann_report, output_dir, found,
        channels=channels, sum_channels=sum_channels,
        normalize_channel=normalize_channel, channel_qval=channel_qval,
        channel_contrasts=channel_contrasts, turnover=turnover,
        run_metadata=run_metadata, batch_substrings=batch_substrings,
        condition_substrings=condition_substrings, common=common,
    )


def _resolve_ms_metadata(runs, run_metadata, batch_substrings, condition_substrings):
    """Per-MS-run metadata, same rules as label-free step 2.

    Returns a DataFrame indexed by run with ``batch``, ``condition`` and,
    when given, ``time``. Runs absent from *run_metadata* are left out.
    """
    if run_metadata is not None:
        if batch_substrings is not None or condition_substrings is not None:
            print('  Warning: run_metadata provided; batch_substrings/condition_substrings ignored.')
        if isinstance(run_metadata, pd.DataFrame):
            md = run_metadata.copy()
            md.columns = [str(c).lower() for c in md.columns]
            md = md.set_index(md['run'].astype(str))
        else:
            md = pd.DataFrame.from_dict(run_metadata, orient='index')
            md.columns = [str(c).lower() for c in md.columns]
            md.index = md.index.astype(str)
        cols = ['batch', 'condition'] + (['time'] if 'time' in md.columns else [])
        md = md[cols].reindex([str(r) for r in runs])
        md.index = list(runs)
        dropped = md.index[md['batch'].isna()].tolist()
        if dropped:
            print(f'  Dropping {len(dropped)} run(s) with no metadata assignment.')
        md = md[md['batch'].notna()]
        if 'condition' in md.columns:
            md['condition'] = md['condition'].fillna('unknown')
        return md

    batch_labels = (_match_substrings(runs, batch_substrings)
                    if batch_substrings is not None else {r: 'all' for r in runs})
    unmatched = [r for r, v in batch_labels.items() if v is None]
    if unmatched:
        raise ValueError(f'No batch substring matched these runs: {unmatched[:5]}')
    cond_labels = (_match_substrings(runs, condition_substrings)
                   if condition_substrings is not None else {r: 'unknown' for r in runs})
    unmatched = [r for r, v in cond_labels.items() if v is None]
    if unmatched:
        raise ValueError(f'No condition substring matched these runs: {unmatched[:5]}')
    return pd.DataFrame({'batch': pd.Series(batch_labels), 'condition': pd.Series(cond_labels)})


def _run_multiplex(diann_report, output_dir, found, *, channels, sum_channels,
                   normalize_channel, channel_qval, channel_contrasts, turnover,
                   run_metadata, batch_substrings, condition_substrings, common):
    """Multiplexed (SILAC / plexDIA) branch of :func:`run_pipeline`."""
    os.makedirs(output_dir, exist_ok=True)
    keep = list(channels) if channels else list(found)
    for name, chs in [('channels', keep), ('sum_channels', sum_channels or []),
                      ('normalize_channel', [normalize_channel] if normalize_channel else [])]:
        bad = [c for c in chs if c not in found]
        if bad:
            raise ValueError(f'{name} {bad} not in the report (channels present: {found})')
    dea_channels = [c for c in keep if c != normalize_channel]
    print(f'  Multiplexed report: channels {found}; analysing {keep}'
          + (f'; normalising on {normalize_channel!r}' if normalize_channel else '')
          + (f'; total = {"+".join(sum_channels)}' if sum_channels else ''))

    results = {'channels': None, 'total': None, 'turnover': None,
               'channel_info': {'found': found, 'analysed': keep,
                                'dea_channels': dea_channels,
                                'sum_channels': sum_channels,
                                'normalize_channel': normalize_channel}}

    if normalize_channel:
        diann_report, shifts = normalize_to_channel(
            diann_report, normalize_channel, channel_qval=channel_qval)
        shifts.to_csv(os.path.join(output_dir, 'channel_normalization_shifts.csv'))
        results['channel_info']['normalization_shifts'] = shifts

    ms_runs = diann_report['Run'].unique()
    ms_meta = _resolve_ms_metadata(ms_runs, run_metadata, batch_substrings,
                                   condition_substrings)

    # Total protein: a label-free-shaped report, analysed exactly as one.
    if sum_channels:
        print('\n=== Total protein (' + '+'.join(sum_channels) + ') ===')
        total_report = sum_channels_report(diann_report, list(sum_channels))
        results['total'] = _analyze(
            total_report, os.path.join(output_dir, 'total'),
            run_metadata=run_metadata, batch_substrings=batch_substrings,
            condition_substrings=condition_substrings, **common,
        )

    # Per channel: each (MS run, channel) is a sample; Condition gets the
    # channel as an extra axis. Batch / time / covariates are per MS run.
    print('\n=== Per-channel ===')
    ch_report = split_channels(diann_report, keep, channel_qval=channel_qval)
    ch_report = ch_report[ch_report['MS.Run'].isin(ms_meta.index)].copy()
    ch_report['BioCondition'] = ch_report['MS.Run'].map(ms_meta['condition'])
    sample_meta = {}
    for r, row in ms_meta.iterrows():
        for ch in keep:
            meta = {'batch': row['batch'], 'condition': f'{row["condition"]}_{ch}'}
            if 'time' in ms_meta.columns:
                meta['time'] = row['time']
            sample_meta[f'{r}{CHANNEL_SEP}{ch}'] = meta

    ch_common = dict(common)
    extra = common['extra_covariates']
    if extra is not None:
        if isinstance(extra, dict):
            extra_df = pd.DataFrame.from_dict(extra, orient='index')
        else:
            extra_df = extra.copy()
            lower = {c: 'run' for c in extra_df.columns if str(c).lower() == 'run'}
            extra_df = extra_df.rename(columns=lower)
            if 'run' in extra_df.columns:
                extra_df = extra_df.set_index('run')
        ch_common['extra_covariates'] = pd.DataFrame(
            {s: extra_df.loc[s.rsplit(CHANNEL_SEP, 1)[0]] for s in sample_meta
             if s.rsplit(CHANNEL_SEP, 1)[0] in extra_df.index}
        ).T

    results['channels'] = _analyze(
        ch_report, os.path.join(output_dir, 'channels'),
        run_metadata=sample_meta, batch_substrings=None, condition_substrings=None,
        mx={'dea_channels': dea_channels, 'channel_contrasts': tuple(channel_contrasts)},
        **ch_common,
    )

    if turnover:
        if 'time' not in ms_meta.columns or ms_meta['time'].isna().all():
            print('  Turnover skipped: no numeric `time` in run_metadata.')
        else:
            results['turnover'] = _run_turnover(
                results['channels'], ms_meta, turnover,
                os.path.join(output_dir, 'turnover'),
                reference_condition=common['reference_condition'],
                pval_thresh=common['pval_thresh'],
            )
    return results


def _run_turnover(ch_res, ms_meta, turnover, out_dir, reference_condition=None,
                  pval_thresh=0.05, n_example=12):
    """Fraction new, per-protein turnover fits and condition comparisons."""
    print('\n=== Turnover ===')
    os.makedirs(out_dir, exist_ok=True)
    use_imputed = bool(turnover.get('use_imputed', False))
    observed = ~ch_res['missing_mask'].fillna(True).astype(bool)
    frac, frac_se = fraction_new(ch_res['pcadf'], ch_res['se'], ch_res['samples'],
                                 turnover['new'], turnover['old'],
                                 observed=observed, use_imputed=use_imputed)
    n_cells = frac.notna().sum().sum()
    print(f'  Fraction new from {"limpa-imputed + measured" if use_imputed else "measured"} '
          f'values: {n_cells}/{frac.size} run x protein cells '
          f'({(frac.notna().any()).sum()} proteins in >= 1 run)')
    time = ms_meta['time'].astype(float)
    cond = ms_meta['condition']
    frac.to_csv(os.path.join(out_dir, 'fraction_new.csv'))
    frac_se.to_csv(os.path.join(out_dir, 'fraction_new_se.csv'))

    fits = fit_turnover(frac, frac_se, time, cond,
                        min_points=turnover.get('min_points', 3),
                        min_times=turnover.get('min_times', 1))
    fits.to_csv(os.path.join(out_dir, 'turnover_fits.tsv'), sep='\t', index=False)
    n_ok = fits['k'].notna().sum()
    print(f'  Fitted k for {n_ok}/{len(fits)} protein x condition combinations')

    conds = sorted(fits['condition'].dropna().unique())
    pairs = None
    if reference_condition and reference_condition in conds:
        pairs = [(c, reference_condition) for c in conds if c != reference_condition]
    comparisons = compare_turnover(fits, pairs) if len(conds) > 1 else {}
    for key, cmp_df in comparisons.items():
        cmp_df.to_csv(os.path.join(out_dir, f'turnover_{key}.tsv'), sep='\t')
        focal, ref = key.split('_vs_', 1)
        _save_fig(plot_turnover_k_scatter(cmp_df, focal, ref, pval_thresh=pval_thresh),
                  os.path.join(out_dir, f'turnover_k_{key}.png'))
        print(f'  {key}: {(cmp_df["adj.P.Val"] < pval_thresh).sum()} proteins with '
              f'adj.P < {pval_thresh}')

    if comparisons:
        first = next(iter(comparisons.values()))
        examples = first['P.value'].dropna().sort_values().index[:n_example].tolist()
    else:
        examples = (fits.dropna(subset=['k']).sort_values('n_points', ascending=False)
                    ['Protein.Group'].drop_duplicates().head(n_example).tolist())
    if examples:
        _save_fig(plot_turnover_curves(frac, frac_se, time, cond, fits, examples),
                  os.path.join(out_dir, 'turnover_curves.png'))

    # Steady-state synthesis / degradation, when a growth rate is given.
    rates, rate_comparisons, growth_estimate = None, {}, None
    growth = {k: turnover[k] for k in ('growth_rate', 'doubling_time')
              if turnover.get(k) is not None}
    if len(growth) > 1:
        raise ValueError("turnover: give only one of 'growth_rate', 'doubling_time'")
    if growth and isinstance(next(iter(growth.values())), str):
        how = next(iter(growth.values()))
        if how not in ('estimate', 'estimate_by_condition'):
            raise ValueError(f"turnover growth {how!r}: use a number, a per-condition dict, "
                             "'estimate' or 'estimate_by_condition'")
        growth_estimate = estimate_growth_rate(fits, by_condition=(how == 'estimate_by_condition'))
        growth_estimate.to_csv(os.path.join(out_dir, 'growth_rate_estimate.tsv'),
                               sep='\t', index=False)
        _save_fig(plot_growth_rate_fit(fits, growth_estimate),
                  os.path.join(out_dir, 'growth_rate_fit.png'))
        for _, e in growth_estimate.iterrows():
            print(f'  Growth rate from k distribution ({e["condition"]}): {e["growth_rate"]:.4g} '
                  f'[{e["growth_rate_lo"]:.4g}, {e["growth_rate_hi"]:.4g}] -> doubling time '
                  f'{e["doubling_time"]:.3g} [{e["doubling_time_lo"]:.3g}, '
                  f'{e["doubling_time_hi"]:.3g}]; stable fraction {e["pi_stable"]:.2f}')
        mu = growth_estimate.set_index('condition')['growth_rate']
        growth = {'growth_rate': float(mu['all']) if how == 'estimate' else mu.to_dict()}
    if growth:
        new = [turnover['new']] if isinstance(turnover['new'], str) else list(turnover['new'])
        old = [turnover['old']] if isinstance(turnover['old'], str) else list(turnover['old'])
        rates = turnover_rates(fits, ch_res['pcadf'], ch_res['se'], ch_res['samples'], cond,
                               channels=new + old, observed=observed,
                               use_imputed=use_imputed,
                               min_points=turnover.get('min_points', 3), **growth)
        rates.to_csv(os.path.join(out_dir, 'turnover_rates.tsv'), sep='\t', index=False)
        ok = rates.dropna(subset=['k_deg', 'k_syn'])
        print(f'  Steady-state rates ({", ".join(f"{k}={v}" for k, v in growth.items())}): '
              f'k_deg and k_syn for {len(ok)} protein x condition combinations; '
              f'{(ok["k_deg"] <= 0).sum()} with k_deg <= 0 (turnover <= dilution)')
        _save_fig(plot_synthesis_degradation(rates),
                  os.path.join(out_dir, 'synthesis_degradation.png'))
        if len(conds) > 1:
            rate_comparisons = compare_rates(rates, pairs)
            for key, cmp_df in rate_comparisons.items():
                cmp_df.to_csv(os.path.join(out_dir, f'rates_{key}.tsv'), sep='\t')
                print(f'  {key}: {(cmp_df["deg_adj.P.Val"] < pval_thresh).sum()} degradation, '
                      f'{(cmp_df["syn_adj.P.Val"] < pval_thresh).sum()} synthesis '
                      f'differences with adj.P < {pval_thresh}')
    return {'fraction_new': frac, 'fraction_new_se': frac_se, 'fits': fits,
            'comparisons': comparisons, 'rates': rates,
            'rate_comparisons': rate_comparisons, 'growth_estimate': growth_estimate}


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


def _parse_growth(value: str):
    if value in ('estimate', 'estimate_by_condition'):
        return value
    return float(value)


def _parse_list(value: str) -> list:
    return [v.strip() for v in value.split(',') if v.strip()]


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Run the proteomeio pipeline on a DIA-NN report.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('report_path', help='Path to DIA-NN report (.parquet or .tsv)')
    p.add_argument('output_dir',  help='Output directory for plots and tables')

    # Metadata
    p.add_argument('--metadata-csv', default=None, metavar='PATH',
                   help='CSV with columns run,batch,condition (one row per run), '
                        'plus optional numeric time (SILAC pulse duration). '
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
    p.add_argument('--contam-tag', default='auto', metavar='TAG',
                   help="Protein.Group substring identifying contaminants. "
                        "'auto' detects 'Cont_' (0602_Universal_Contaminants.fasta) "
                        "or 'cRAP' (older camprotR database); pass an explicit tag "
                        "to force one.")
    p.add_argument('--rscript', default='Rscript', metavar='PATH',
                   help='Path to Rscript executable (default: resolve via PATH). '
                        'Use an absolute path if the active R lacks clusterProfiler.')
    p.add_argument('--rna-path', default=None,
                   help='Path to genes×samples RNA CSV for protein–RNA correlation.')

    # Toggles (--no-X disables step X)
    p.add_argument('--no-remove-contaminants',dest='remove_contaminants',action='store_false')
    p.add_argument('--no-go-analysis',       dest='go_analysis',        action='store_false')
    p.set_defaults(remove_contaminants=True, go_analysis=True)

    # Feature cut
    p.add_argument('--feature-cut', type=_parse_feature_cut, default=True,
                   metavar='true|false|N',
                   help='Feature cut: true=smooth-min, false=none, N=max missing runs.')

    # Method choices
    p.add_argument('--go-method',
                   choices=['clusterprofiler-universe', 'gseapy'],
                   default='clusterprofiler-universe')
    p.add_argument('--organism', dest='go_organism', default='hsapiens',
                   choices=list(_ORGDB_MAP.keys()),
                   help='Organism for GO enrichment.')
    p.add_argument('--go-ontology', default='BP', choices=['BP', 'CC', 'MF', 'ALL'])

    # DEA / QC / GO thresholds
    p.add_argument('--no-missingness-covariate', dest='missingness_covariate',
                   action='store_false')
    p.add_argument('--dea-vs-mean', dest='dea_vs_mean', action='store_true', default=False,
                   help='Compare each condition to mean of all others (default: all pairwise).')
    p.add_argument('--recompute', dest='recompute', action='store_true', default=False,
                   help='Force recomputation of the QC matrix even if a cached table exists.')
    p.set_defaults(missingness_covariate=True)
    p.add_argument('--min-proteins-per-run', type=int, default=2000)
    p.add_argument('--pval-thresh', type=float, default=0.01)
    p.add_argument('--fc-min', type=float, default=1.0,
                   help='Minimum |log2FC| for DE gene selection.')
    p.add_argument('--fc-max', type=float, default=6.0,
                   help='Maximum |log2FC| for DE gene selection.')

    # Multiplexed (SILAC / plexDIA) reports; ignored for label-free reports
    mx = p.add_argument_group('multiplexed reports (SILAC / plexDIA)')
    mx.add_argument('--channels', type=_parse_list, default=None, metavar='L,M,H',
                    help='Channels to analyse, in contrast order (default: all).')
    mx.add_argument('--sum-channels', type=_parse_list, default=None, metavar='M,H',
                    help='Channels added together into a total-protein analysis.')
    mx.add_argument('--normalize-channel', default=None, metavar='CH',
                    help='Spike-in channel used (alone) for run normalisation.')
    mx.add_argument('--channel-qvalue', dest='channel_qval', type=float, default=0.01,
                    help='Channel.Q.Value cutoff for the per-channel analysis.')
    mx.add_argument('--channel-contrasts', type=_parse_list,
                    default=['within', 'interaction', 'between'],
                    metavar='within,interaction,between',
                    help='Per-channel DE contrast kinds.')
    mx.add_argument('--turnover-new', default=None, metavar='CH[,CH]',
                    help='New-protein channel(s) for turnover (needs a time column '
                         'in --metadata-csv).')
    mx.add_argument('--turnover-old', default=None, metavar='CH[,CH]',
                    help='Pre-existing-protein channel(s) for turnover.')
    mx.add_argument('--doubling-time', type=_parse_growth, default=None,
                    metavar='T|estimate|estimate_by_condition',
                    help='Cell doubling time (same units as time) for steady-state '
                         'synthesis/degradation rates from the turnover fits; '
                         '"estimate" infers it from the turnover-rate distribution.')
    mx.add_argument('--turnover-use-imputed', action='store_true', default=False,
                    help='Compute fraction new from limpa-imputed values too '
                         '(default: measured values only).')
    return p


if __name__ == '__main__':
    parser = _build_parser()
    args = parser.parse_args()

    if bool(args.turnover_new) != bool(args.turnover_old):
        parser.error('--turnover-new and --turnover-old must be given together')
    _turnover = ({'new': _parse_list(args.turnover_new), 'old': _parse_list(args.turnover_old),
                  'use_imputed': args.turnover_use_imputed,
                  'doubling_time': args.doubling_time}
                 if args.turnover_new else None)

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
        remove_contaminants=args.remove_contaminants,
        contam_tag=args.contam_tag,
        feature_cut=args.feature_cut,
        go_analysis=args.go_analysis,
        go_method=args.go_method,
        go_organism=args.go_organism,
        go_ontology=args.go_ontology,
        missingness_covariate=args.missingness_covariate,
        dea_vs_mean=args.dea_vs_mean,
        recompute=args.recompute,
        min_proteins_per_run=args.min_proteins_per_run,
        pval_thresh=args.pval_thresh,
        fc_range=(args.fc_min, args.fc_max),
        rscript=args.rscript,
        channels=args.channels,
        sum_channels=args.sum_channels,
        normalize_channel=args.normalize_channel,
        channel_qval=args.channel_qval,
        channel_contrasts=tuple(args.channel_contrasts),
        turnover=_turnover,
    )

    # Summary
    def _summary(res, label=''):
        print(f'\n--- Results summary{label} ---')
        print(f'Proteins (pcadf):   {res["pcadf"].shape[1]}')
        print(f'Runs:               {res["pcadf"].shape[0]}')
        if res['dea']:
            for cond, ldf in res['dea'].items():
                print(f'DEA ({cond}): {len(ldf)} proteins tested')
        if res['go_results']:
            for cond, (up, down) in res['go_results'].items():
                print(f'GO ({cond}): {len(up)} up, {len(down)} down terms')

    if 'channel_info' in results:
        _summary(results['channels'], ' (per channel)')
        if results['total'] is not None:
            _summary(results['total'], ' (total)')
        if results['turnover'] is not None:
            _fits = results['turnover']['fits']
            print(f'\nTurnover: k fitted for {_fits["k"].notna().sum()} protein x condition')
    else:
        _summary(results)
