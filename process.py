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
    )
    from .plotting import (
        plot_pg_counts, plot_pg_hist, plot_quan_boxplots, plot_pca_3d, plot_mds_se, plot_volcano,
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
    )
    from proteomeio.plotting import (  # type: ignore[no-redef]
        plot_pg_counts, plot_pg_hist, plot_quan_boxplots, plot_pca_3d, plot_mds_se, plot_volcano,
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

    Returns
    -------
    dict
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
    run_miss = (pcadf.isna() | (pcadf == 0)).mean(axis=1).rename('global_missingness')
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

    if len(_meaningful_conditions) < 2:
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
    for group in contrast_groups:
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
    return {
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
    )

    # Summary
    print('\n--- Results summary ---')
    print(f'Proteins (pcadf):   {results["pcadf"].shape[1]}')
    print(f'Runs:               {results["pcadf"].shape[0]}')
    if results['dea']:
        for cond, ldf in results['dea'].items():
            print(f'DEA ({cond}): {len(ldf)} proteins tested')
    if results['go_results']:
        for cond, (up, down) in results['go_results'].items():
            print(f'GO ({cond}): {len(up)} up, {len(down)} down terms')
