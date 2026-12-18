"""
proteomeio.stages
=================
The analysis as a tree of steps (see :mod:`proteomeio.options` for the step
catalog, the tree, keys and status).

Each node reads only its own parameters and the outputs of the nodes it reads
(by artifact), and writes everything it produces to
``OUT/nodes/<step>/<key>/``: data files, plots, tables, and ``stage.json``
(its key, parameters, the keys it read, summary and a manifest of plots and
tables). A node is computed in ``<key>.new/`` and swapped in only when it
succeeds, so a failed or cancelled run leaves earlier outputs whole.

    run(out)                       every node that is not current
    run(out, through='n12')        what is not current up to node n12
    run(out, nodes=['n7'])         n7 (even if current, with its plots) and
                                   whatever it reads that is not current
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import traceback
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from . import options as opt
    from . import hits
    from .processing import (
        fromreport, cleanreport, remove_contam_precursors, assign_metadata,
        combine_reports, strip_source,
        build_pcadf, feature_cut_smooth_min, run_limpa_pipeline,
        run_id_counts, run_cut_smooth_min, run_cut_gmm,
        limma_covariate_correct, propagate_batch_correction_se, run_limpa_mds,
        go_enrichment, go_enrichment_clusterprofiler, id_incidence, overlap_from_incidence,
        detect_channels, normalize_to_channel, split_channels, sum_channels_report,
        fraction_new, fit_turnover, compare_turnover, CHANNEL_SEP,
        turnover_rates, compare_rates, estimate_growth_rate,
        knn_impute, iterative_impute, normalize_median, normalize_quantile, normalize_vsn,
        size_slopes_for, normalize_size_rulers,
        outlier_stats, regress_covariates, parse_contrasts,
    )
    from .plotting import (
        plot_pg_counts, plot_pg_hist, plot_quan_boxplots, plot_pca_3d, plot_mds_se,
        plot_volcano, plot_turnover_curves, plot_turnover_k_scatter,
        plot_synthesis_degradation, plot_growth_rate_fit,
        plot_id_depth_by_condition, plot_run_cut,
        plot_id_counts, plot_missingness_heatmap, plot_cv, plot_rank_abundance,
        plot_sample_corr, plot_pval_hist, plot_ma, plot_se_trend, plot_de_overlap,
        plot_de_heatmap, plot_enrich_dot, plot_norm_compare, plot_outliers,
        plot_cluster_profiles, plot_cell_sizes, plot_id_overlap, OVERLAP_LABEL_MAX,
        plot_compartments, plot_complexes, plot_string_network,
        _segments as plotting_segments,
    )
    from .impute_plots import (plot_truth_vs_imputed, plot_runs_per_protein,
                               plot_missingness_vs_median)
    from . import rna
    from .rna import run_limma as run_rna_limma, run_deseq2 as run_rna_deseq2
except ImportError:
    # Running as a standalone script (python process.py ...)
    import sys as _sys
    _sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from proteomeio import options as opt  # type: ignore[no-redef]
    from proteomeio import hits  # type: ignore[no-redef]
    from proteomeio.processing import (  # type: ignore[no-redef]
        fromreport, cleanreport, remove_contam_precursors, assign_metadata,
        combine_reports, strip_source,
        build_pcadf, feature_cut_smooth_min, run_limpa_pipeline,
        run_id_counts, run_cut_smooth_min, run_cut_gmm,
        limma_covariate_correct, propagate_batch_correction_se, run_limpa_mds,
        go_enrichment, go_enrichment_clusterprofiler, id_incidence, overlap_from_incidence,
        detect_channels, normalize_to_channel, split_channels, sum_channels_report,
        fraction_new, fit_turnover, compare_turnover, CHANNEL_SEP,
        turnover_rates, compare_rates, estimate_growth_rate,
        knn_impute, iterative_impute, normalize_median, normalize_quantile, normalize_vsn,
        size_slopes_for, normalize_size_rulers,
        outlier_stats, regress_covariates, parse_contrasts,
    )
    from proteomeio.plotting import (  # type: ignore[no-redef]
        plot_pg_counts, plot_pg_hist, plot_quan_boxplots, plot_pca_3d, plot_mds_se,
        plot_volcano, plot_turnover_curves, plot_turnover_k_scatter,
        plot_synthesis_degradation, plot_growth_rate_fit,
        plot_id_depth_by_condition, plot_run_cut,
        plot_id_counts, plot_missingness_heatmap, plot_cv, plot_rank_abundance,
        plot_sample_corr, plot_pval_hist, plot_ma, plot_se_trend, plot_de_overlap,
        plot_de_heatmap, plot_enrich_dot, plot_norm_compare, plot_outliers,
        plot_cluster_profiles, plot_cell_sizes, plot_id_overlap, OVERLAP_LABEL_MAX,
        plot_compartments, plot_complexes, plot_string_network,
        _segments as plotting_segments,
    )
    from proteomeio.impute_plots import (  # type: ignore[no-redef]
        plot_truth_vs_imputed, plot_runs_per_protein, plot_missingness_vs_median,
    )
    from proteomeio import rna  # type: ignore[no-redef]
    from proteomeio.rna import (  # type: ignore[no-redef]
        run_limma as run_rna_limma, run_deseq2 as run_rna_deseq2)


_ORGDB_MAP = {
    'hsapiens':     'org.Hs.eg.db',
    'mmusculus':    'org.Mm.eg.db',
    'rnorvegicus':  'org.Rn.eg.db',
    'drerio':       'org.Dr.eg.db',
    'dmelanogaster':'org.Dm.eg.db',
    'celegans':     'org.Ce.eg.db',
}


class StageError(RuntimeError):
    """A stage failed; the message names it (details in stages/run.json)."""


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


def _save_fig(obj, path: str, remap=None):
    """Save a matplotlib Figure (or (fig, ...) tuple) to path. Returns the
    name of its hit map (``<name>.hits.json`` beside it, see
    :mod:`proteomeio.hits`) when it has selectable marks, else None."""
    fig = obj[0] if isinstance(obj, tuple) else obj
    if not hasattr(fig, 'savefig'):
        return None
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    try:
        h = hits.save(fig, path, dpi=150, remap=remap)
    finally:
        plt.close(fig)
    if not h:
        return None
    out = os.path.splitext(path)[0] + '.hits.json'
    hits.write(h, out)
    return os.path.basename(out)


def _map_uniprot_to_symbols(uniprot_cols: list) -> dict:
    """Map UniProt protein group IDs to uppercase gene symbols via mygene."""
    try:
        import mygene
    except ImportError:
        return {}
    mg = mygene.MyGeneInfo()
    primary = [strip_source(s.split(';')[0]).split('-')[0].split('.')[0]
               for s in uniprot_cols]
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
    import re as _re

    rna = pd.read_csv(rna_path, index_col=0)

    # Z-score each gene across samples for both matrices. The two inputs have
    # opposite orientation, so the axis differs:
    #   corrected is samples(runs) × proteins  → z-score each column (protein).
    #   rna is genes × samples                 → z-score each row (gene).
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
    # Try direct match first, then strip the -batch|condition suffix, then
    # fall back to the condition token only.
    def _run_to_sample(rid):
        return rid.split('|')[-1] if '|' in str(rid) else str(rid)

    rna_cols_set = set(rna_z.columns)

    def _strip_meta(rid):
        s = str(rid).split('|')[0]
        s = _re.sub(r'-[^-]+$', '', s) if s not in rna_cols_set else s
        return s

    common_samples = prot_z.index.intersection(rna_z.columns)
    if len(common_samples) == 0:
        prot_z.index = pd.Index([_strip_meta(r) for r in prot_z.index])
        common_samples = prot_z.index.intersection(rna_z.columns)
    if len(common_samples) == 0:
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
        print('  RNA correlation: fewer than 10 finite pairs; skipping.')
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


def _run_turnover(ch_res, ms_meta, turnover, out_dir, reference_condition=None,
                  pval_thresh=0.05, n_example=12):
    """Fraction new, per-protein turnover fits and condition comparisons."""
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
    time_ = ms_meta['time'].astype(float)
    cond = ms_meta['condition']
    frac.to_csv(os.path.join(out_dir, 'fraction_new.csv'))
    frac_se.to_csv(os.path.join(out_dir, 'fraction_new_se.csv'))

    fits = fit_turnover(frac, frac_se, time_, cond,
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
        _save_fig(plot_turnover_curves(frac, frac_se, time_, cond, fits, examples),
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


def _run_fingerprints(df, run_col='Run'):
    """md5 of each run's (precursor, channel, quantity) content."""
    cols = [c for c in ('Precursor.Id', 'Channel', 'Precursor.Quantity') if c in df.columns]
    out = {}
    for run, g in df.groupby(run_col, sort=True):
        s = g[cols].sort_values(cols[:-1]).reset_index(drop=True)
        out[run] = hashlib.md5(
            pd.util.hash_pandas_object(s, index=False).values.tobytes()).hexdigest()
    return pd.Series(out, dtype=object)


def _duplicates(fps):
    """{run: first run with identical content} for every later duplicate."""
    dup = {}
    for _, runs in fps.groupby(fps).groups.items():
        runs = sorted(runs)
        for r in runs[1:]:
            dup[r] = runs[0]
    return dup


def _selection_matrix(pcadf, samples, multiplexed):
    """QC matrix at the level run decisions are made on: per MS run for
    multiplexed data (a protein counts as present in a run if any channel has
    it), else as is."""
    if not multiplexed:
        return pcadf
    runid_to_ms = samples.set_index('RunID')['MS.Run'].reindex(pcadf.index)
    return pcadf.groupby(runid_to_ms).max()


# ---------------------------------------------------------------------------
# Node context
# ---------------------------------------------------------------------------

class StageContext:
    """What a step function sees: its node's parameters, the outputs of the
    nodes it reads (by artifact) and where to write. Plots and tables
    registered here go into the manifest."""

    def __init__(self, out, tree, keys, node_id, workdir, rscript):
        self.out = out
        self.tree = tree
        self.keys = keys
        self.node_id = node_id
        n = tree['nodes'][node_id]
        self.node = n
        self.id = n['step']
        self.params = n['params']
        self.dir = workdir
        self.rscript = rscript
        self.plots, self.tables, self.summary, self.skipped = [], [], {}, []
        self.providers = {a: p for a, p in n['providers'].items() if p}
        self._remap = None

    # -- inputs -----------------------------------------------------------------
    def has(self, art):
        return art in self.providers

    def provider(self, art):
        """(step id, params, node id) of the node providing an artifact."""
        if art not in self.providers:
            raise StageError(f'{self.id}: nothing above provides {art!r}')
        p = self.tree['nodes'][self.providers[art]]
        return p['step'], p['params'], p['id']

    def inp(self, art, *parts):
        """Path to a file of the node providing *art*."""
        sid, _, nid = self.provider(art)
        return os.path.join(opt.node_dir(self.out, sid, self.keys[nid]), *parts)

    def rec(self, art):
        """The record (summary, ...) of the node providing *art*."""
        sid, _, nid = self.provider(art)
        return opt.record(self.out, sid, self.keys[nid]) or {}

    def ancestor_rec(self, step_id):
        """Record of the nearest active ancestor of a step (or {})."""
        for a in opt.ancestors(self.tree['nodes'], self.node_id):
            n = self.tree['nodes'][a]
            if n['step'] == step_id and n['active'] and self.keys.get(a):
                return opt.record(self.out, step_id, self.keys[a]) or {}
        return {}

    @property
    def stream(self):
        """'channels' / 'total' below a channel split, else 'main'."""
        for a in opt.ancestors(self.tree['nodes'], self.node_id, inclusive=True):
            n = self.tree['nodes'][a]
            if n['step'] == 'channel_split' and n['active']:
                return n['params']['stream']
        return 'main'

    @property
    def per_channel(self):
        return self.stream == 'channels'

    @property
    def read_summary(self):
        return self.ancestor_rec('read').get('summary', {})

    # -- outputs -----------------------------------------------------------------
    def path(self, *parts):
        """A file path in this node's output (parent folders created)."""
        p = os.path.join(self.dir, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def subdir(self, *parts):
        p = os.path.join(self.dir, *parts)
        os.makedirs(p, exist_ok=True)
        return p

    def run_remap(self):
        """{'run': {sample or RunID: (run of the samples table, label)}} below
        a QC matrix, so that hit maps name runs as the samples table does
        (multiplexed: the MS run, labelled with the channel sample)."""
        if self._remap is None:
            self._remap = {}
            if self.has('qcmat'):
                try:
                    s = _samples(self)
                except (OSError, KeyError, ValueError):
                    return self._remap
                mx = self.per_channel
                m = {}
                for _, r in s.iterrows():
                    v = (str(r['MS.Run']), str(r['Run'])) if mx else (str(r['Run']), None)
                    m[str(r['RunID'])] = m[str(r['Run'])] = v
                self._remap = {'run': m}
        return self._remap

    def fig(self, fig, name, title, caption='', info=''):
        """*info*: what the axes, colours and sizes show, for an expandable
        note in the UI."""
        h = _save_fig(fig, self.path(name), remap=self.run_remap())
        if os.path.exists(os.path.join(self.dir, name)):
            entry = {'file': name, 'title': title, 'caption': caption, 'info': info}
            if h:
                entry['hits'] = os.path.join(os.path.dirname(name), h)
            self.plots.append(entry)

    def plot(self, make, name, title, caption='', info=''):
        """ctx.fig(make(), ...), but a plot that fails is logged and skipped."""
        try:
            fig = make()
        except Exception as exc:
            plt.close('all')
            print(f'  Warning: plot {name} skipped: {type(exc).__name__}: {exc}')
            self.skipped.append({'file': name, 'title': title,
                                 'reason': f'{type(exc).__name__}: {exc}'})
            return
        self.fig(fig, name, title, caption=caption, info=info)

    def table(self, df, name, title, index=True, caption='', info='', item=None):
        """*info*: what the columns mean, for an expandable note in the UI.
        *item*: (kind, column), the column naming a run ('run') or protein
        group ('protein') per row, so the UI can select rows (column None: the
        index)."""
        df.to_csv(self.path(name), sep='\t' if name.endswith('.tsv') else ',', index=index)
        entry = {'file': name, 'title': title, 'caption': caption, 'info': info,
                 'rows': int(len(df))}
        if item:
            col = item[1] or (df.index.name if index else None) or '(index)'
            entry['item'] = {'kind': item[0], 'column': col}
        self.tables.append(entry)

    def manifest(self):
        """Registered plots/tables, plus any other plot or table a helper wrote."""
        known = {p['file'] for p in self.plots} | {t['file'] for t in self.tables}
        for root, _, files in os.walk(self.dir):
            for f in sorted(files):
                rel = os.path.relpath(os.path.join(root, f), self.dir)
                if rel in known:
                    continue
                if f.endswith('.png'):
                    self.plots.append({'file': rel, 'title': f[:-4].replace('_', ' '),
                                       'caption': ''})
        return {'plots': self.plots, 'tables': self.tables}


def _capture_figs(fn, *args, **kwargs):
    """Call fn, returning (result, [figures it opened])."""
    before = set(plt.get_fignums())
    res = fn(*args, **kwargs)
    return res, [plt.figure(n) for n in sorted(set(plt.get_fignums()) - before)]


def _read_parquet(path):
    return pd.read_parquet(path)


# -- artifact readers -------------------------------------------------------------

def _report(ctx):
    """The (multiplexed: possibly normalised / split) report."""
    sid, params, _ = ctx.provider('report')
    if sid == 'read':
        df = _read_reports(params)[0]
        excluded = set(ctx.rec('report').get('summary', {}).get('excluded_by_keyword', []))
        if excluded:
            df = df[~df['Run'].astype(str).isin(excluded)]
        return df
    return _read_parquet(ctx.inp('report', 'report.parquet'))


def _clean(ctx):
    return _read_parquet(ctx.inp('clean', 'clean.parquet'))


def _runs(ctx):
    r = pd.read_csv(ctx.inp('runs', 'runs.csv'),
                    dtype={'Run': str, 'duplicate_of': str, 'batch': str, 'condition': str,
                           'subject': str, 'forced': str, 'reason': str})
    r = r.set_index('Run')
    for c in ('forced', 'reason'):
        if c in r:
            r[c] = r[c].fillna('')
    return r


def _samples(ctx):
    """Per-sample metadata (qc matrix), raw Run (sample) as index."""
    s = pd.read_csv(ctx.inp('qcmat', 'samples.csv'),
                    dtype={'Run': str, 'MS.Run': str, 'Batch': str, 'Condition': str,
                           'BioCondition': str, 'Channel': str, 'Subject': str})
    s.index = s['Run'].values
    return s


def _qcmat(ctx):
    return _read_parquet(ctx.inp('qcmat', 'pcadf_qc.parquet'))


def _kept_proteins(ctx, columns=None):
    """Proteins kept by the feature cut; every protein (of *columns*) without one."""
    if not ctx.has('features'):
        return pd.Index(columns if columns is not None else _qcmat(ctx).columns)
    p = pd.read_csv(ctx.inp('features', 'proteins.csv'), dtype={'Protein.Group': str})
    return pd.Index(p.loc[p['kept'], 'Protein.Group'])


def _quant(ctx):
    return (_read_parquet(ctx.inp('quant', 'quant.parquet')),
            _read_parquet(ctx.inp('quant', 'quant_se.parquet')))


def _best_matrix(ctx):
    """(matrix, se, label): the corrected matrix when a correction is above,
    else the quantified one."""
    if ctx.has('matrix'):
        return (_read_parquet(ctx.inp('matrix', 'corrected.parquet')),
                _read_parquet(ctx.inp('matrix', 'corrected_se.parquet')), 'corrected')
    q, se = _quant(ctx)
    return q, se, 'uncorrected'


def _contrasts(ctx):
    return opt.read_json(ctx.inp('de', 'contrasts.json'), {}) or {}


def _side(weights):
    """A readable name for one side of a contrast, from {condition: weight > 0}."""
    items = sorted(weights.items(), key=lambda x: (-x[1], x[0]))
    if not items:
        return ''
    if len(items) == 1 and np.isclose(items[0][1], 1):
        return items[0][0]
    ws = [w for _, w in items]
    names = ', '.join(c for c, _ in items)
    if np.allclose(ws, ws[0]):
        if np.isclose(sum(ws), 1):
            return f'the mean of {names}'
        if np.isclose(ws[0], 1):
            return ' + '.join(c for c, _ in items)
    return ' + '.join(f'{w:g}·{c}' for c, w in items)


def _direction(key, weights=None):
    """What the sign of Coef.cond means for comparison *key*:
    {'up': ..., 'down': ...}, each a phrase such as 'higher in A than in B'
    (up: Coef.cond > 0, the ORA "up" list; down: Coef.cond < 0).

    *weights* ({condition: weight}) describes a custom contrast; otherwise
    the key is read: ``A_vs_B``, ``A_vs_others``, and the per-channel
    ``A_vs_B__ch`` (within), ``A_vs_B__b_over_a`` (interaction) and
    ``b_vs_a__C`` (between)."""
    if weights:
        pos = _side({c: w for c, w in weights.items() if w > 0})
        neg = _side({c: -w for c, w in weights.items() if w < 0})
        if not neg:
            return {'up': f'{pos} above zero', 'down': f'{pos} below zero'}
        if not pos:
            return {'up': f'{neg} below zero', 'down': f'{neg} above zero'}
        return {'up': f'higher in {pos} than in {neg}', 'down': f'higher in {neg} than in {pos}'}
    head, _, tail = key.partition('__')
    a, sep, b = head.partition('_vs_')
    if not sep or not a or not b:
        return {'up': f'{key} positive', 'down': f'{key} negative'}
    if b == 'others':
        b = 'the mean of the other conditions'
        up, down = f'higher in {a} than {b}', f'lower in {a} than {b}'
    else:
        up, down = f'higher in {a} than in {b}', f'higher in {b} than in {a}'
    if '_over_' in tail:
        hi, lo = tail.split('_over_', 1)
        r = f'log({hi}/{lo})'
        if b.startswith('the mean'):
            return {'up': f'{r} larger in {a} than {b}', 'down': f'{r} smaller in {a} than {b}'}
        return {'up': f'{r} larger in {a} than in {b}', 'down': f'{r} larger in {b} than in {a}'}
    if tail:
        return {'up': f'{up} ({tail})', 'down': f'{down} ({tail})'}
    return {'up': up, 'down': down}


def _directions(ctx):
    """{comparison: _direction(...)} for the DE step above."""
    info = _contrasts(ctx)
    saved = info.get('directions') or {}
    return {k: saved.get(k) or _direction(k) for k in info.get('keys', [])}


def _sign_note(d, what='Coef.cond'):
    return f'{what} > 0: {d["up"]}; {what} < 0: {d["down"]}.'


def _de_table_info(d, design_terms, p_adjust='BH'):
    terms = ', '.join(design_terms) or 'none'
    return (f'Coef.cond: the fold change of this comparison, as a natural log (divide by '
            f'ln 2 = 0.693 for log2). {_sign_note(d)}\n'
            'SE.cond: its standard error. t.cond: moderated t statistic (Coef.cond / SE.cond, '
            'with the variance shrunk across proteins).\n'
            f'P.value.cond: moderated t-test p-value; adj.P.Val.cond: adjusted for multiple '
            f'testing across proteins ({p_adjust}).\n'
            f'Other Coef.<term> columns: the fitted effect of each other design term (natural '
            f'log). Covariates in the design: {terms}; a condition column is that condition '
            f'against the reference absorbed in the intercept.')


def _dea_tables(ctx, kept=None):
    out = {}
    for key in _contrasts(ctx).get('keys', []):
        df = pd.read_csv(ctx.inp('de', f'dea_{key}.tsv'), sep='\t', index_col=0)
        out[key] = df if kept is None else df.loc[df.index.intersection(kept)]
    return out


def _clean_for_samples(ctx, samples):
    """The clean report restricted to the QC-passed samples, with their metadata."""
    clean = _clean(ctx)
    clean = clean[clean['Run'].astype(str).isin(samples.index)]
    meta = {r: {'batch': row['Batch'], 'condition': row['Condition']}
            for r, row in samples.iterrows()}
    clean = assign_metadata(clean, meta)
    if 'BioCondition' in samples.columns and samples['BioCondition'].notna().any():
        clean['BioCondition'] = clean['Run'].astype(str).map(samples['BioCondition'])
    return clean


def _ms_unit(clean, per_channel):
    return 'MS.Run' if per_channel and 'MS.Run' in clean.columns else 'Run'


# ---------------------------------------------------------------------------
# Steps: report
# ---------------------------------------------------------------------------

def _read_reports(p, verbose=False):
    """(report, info): the Read step's report, or its reports combined
    (combine_reports) when it lists further ones."""
    srcs = opt.report_sources(p)
    frames = []
    for label, path in srcs:
        if not os.path.exists(path):
            raise FileNotFoundError(f'report not found: {path}')
        if verbose:
            print(f'  Reading {path}' + (f' ({label})' if len(srcs) > 1 else ''))
        frames.append((label, fromreport(path, contamkw=[])))
    return combine_reports(frames, p.get('combine') or 'merge')


_OVERVIEW_Q = 0.01
_OVERVIEW_MIN_ORG = 10
# DIA-NN's per-run statistics (<report>.stats.tsv), as columns of the runs table.
_STATS_COLS = {'Total.Quantity': 'total_quantity', 'MS1.Signal': 'ms1_signal',
               'MS2.Signal': 'ms2_signal', 'FWHM.RT': 'fwhm_rt',
               'Median.Mass.Acc.MS1': 'mass_acc_ms1', 'Median.Mass.Acc.MS2': 'mass_acc_ms2',
               'Median.RT.Prediction.Acc': 'rt_prediction_acc'}


def _stats_path(path):
    for ext in ('.parquet', '.tsv'):
        if path.endswith(ext):
            return path[:-len(ext)] + '.stats.tsv'
    return path + '.stats.tsv'


def _run_overview(df, srcs, combined):
    """Per run: identifications at 1% (precursors, peptides, protein groups,
    and protein groups per organism when the report has several), and
    DIA-NN's run statistics when the report has its .stats.tsv beside it."""
    run = df['Run'].astype(str)
    ok = pd.Series(True, index=df.index)
    for c in ('Q.Value', 'PG.Q.Value'):
        if c in df:
            ok &= df[c] <= _OVERVIEW_Q
    d, r = df[ok], run[ok]
    out = pd.DataFrame(index=pd.Index(sorted(run.unique()), name='Run'))
    for col, name in (('Precursor.Id', 'precursors_id'), ('Stripped.Sequence', 'peptides_id'),
                      ('Protein.Group', 'protein_groups_id')):
        if col in d:
            out[name] = d.groupby(r)[col].nunique().reindex(out.index).fillna(0).astype(int)
    if 'Protein.Names' in d and 'Protein.Group' in d and len(d):
        pg = d['Protein.Group'].astype(str)
        org = _organisms(d['Protein.Names'].astype(str).groupby(pg).first())
        size = org[(org != '') & ~org.str.contains('+', regex=False)].value_counts()
        orgs = sorted(size.index[size >= _OVERVIEW_MIN_ORG])
        if len(orgs) >= 2:
            per = pd.DataFrame({'Run': r, 'org': pg.map(org)}).assign(pg=pg.values)
            for o in orgs:
                n = per[per['org'] == o].groupby('Run')['pg'].nunique()
                out[f'protein_groups_{o}'] = n.reindex(out.index).fillna(0).astype(int)
    if 'Precursor.Quantity' in d:
        out['median_precursor_quantity'] = d.groupby(r)['Precursor.Quantity'].median().reindex(out.index)
    if 'RT' in d:
        out['rt_min'] = d.groupby(r)['RT'].min().reindex(out.index)
        out['rt_max'] = d.groupby(r)['RT'].max().reindex(out.index)
    # DIA-NN stats, keyed on the raw file name (as the report's Run is).
    distinct = combined.get('mode') == 'distinct' and len(srcs) > 1
    stats = []
    for label, path in srcs:
        sp = _stats_path(path)
        if not os.path.exists(sp):
            continue
        try:
            s = pd.read_csv(sp, sep='\t')
        except Exception as exc:
            print(f'  Note: could not read {sp}: {exc}')
            continue
        if 'File.Name' not in s:
            continue
        base = s['File.Name'].astype(str).str.replace('\\', '/', regex=False).str.rsplit('/', n=1).str[-1]
        base = base.str.replace(r'\.(raw|d|mzML|wiff|dia)$', '', regex=True, flags=re.I)
        s.index = (label + '/' + base) if distinct else base
        stats.append(s[[c for c in _STATS_COLS if c in s]].rename(columns=_STATS_COLS))
    if stats:
        st = pd.concat(stats)
        st = st[~st.index.duplicated()]
        out = out.join(st, how='left')
    return out


def step_read(ctx):
    p = ctx.params
    df, combined = _read_reports(p, verbose=True)
    if len(combined['sources']) > 1:
        if combined['mode'] == 'merge':
            some = combined['runs_in_some_sources']
            print(f'  Merged {len(combined["sources"])} reports on run names: '
                  f'{combined["runs_in_every_source"]} run(s) in every report'
                  + ''.join(f'; {len(v)} only in some ({k}: {", ".join(v[:5])}'
                            f'{" ..." if len(v) > 5 else ""})' for k, v in some.items()))
            print(f'  {combined["shared_protein_groups"]} protein group(s) and '
                  f'{combined["shared_precursor_ids"]} precursor(s) found by more than one '
                  'search (kept per search, flagged)')
        else:
            print(f'  {len(combined["sources"])} reports as distinct runs (label/run)')
    all_runs = sorted(df['Run'].astype(str).unique())
    kws = p['contam_keywords']
    excluded = [r for r in all_runs if any(k in r for k in kws)]
    if excluded:
        print(f'  Excluding {len(excluded)} run(s) by name ({", ".join(kws)})')
        df = df[~df['Run'].astype(str).isin(excluded)]
    if df.empty:
        raise ValueError(f'every run was excluded by the run-name keywords {kws}')
    found = detect_channels(df)
    fps = _run_fingerprints(df)
    dups = _duplicates(fps)
    if dups:
        print(f'  {len(dups)} duplicate run(s) (identical content): '
              + ', '.join(f'{r} = {k}' for r, k in dups.items()))
    runs = pd.DataFrame({'n_precursors': df.groupby('Run')['Precursor.Id'].nunique()
                         if 'Precursor.Id' in df else df.groupby('Run').size()})
    runs.index = runs.index.astype(str)
    runs.index.name = 'Run'
    runs = runs.join(_run_overview(df, opt.report_sources(p), combined))
    runs['duplicate_of'] = pd.Series(dups, dtype=object).reindex(runs.index)
    caption = ('Runs left after the name filter. n_precursors: every precursor in the report; '
               f'the _id counts are at Q.Value and PG.Q.Value <= {_OVERVIEW_Q:g}. '
               'duplicate_of names a run with identical content.')
    if 'Source' in df:
        order = {lab: i for i, lab in enumerate(combined['sources'])}
        runs['Source'] = (df.groupby('Run')['Source']
                          .agg(lambda x: ','.join(sorted(set(x), key=order.get)))
                          .reindex(runs.index))
        caption += ' Source: the report(s) the run is in.'
    ctx.table(runs, 'runs.csv', 'Runs in the report', caption=caption, item=('run', None),
              info='precursors_id / peptides_id / protein_groups_id: identified at Q.Value and '
                   f'PG.Q.Value <= {_OVERVIEW_Q:g}. protein_groups_<ORG>: of those, the groups of '
                   'each organism (UniProt species code; shown when the report has two or more '
                   f'with {_OVERVIEW_MIN_ORG}+ groups). median_precursor_quantity, rt_min / '
                   'rt_max: of the identified precursors. total_quantity, ms1_signal, ms2_signal, '
                   'fwhm_rt (min), mass_acc_ms1 / mass_acc_ms2 (ppm), rt_prediction_acc: '
                   "DIA-NN's run statistics (the report's .stats.tsv), when it is beside the report.")
    multiplexed = len(found) >= 2
    print(f'  {len(runs)} runs, {df["Protein.Group"].nunique()} protein groups'
          + (f'; multiplexed, channels {found}' if multiplexed else '; label-free'))
    ctx.summary = {'multiplexed': multiplexed, 'channels_found': list(found),
                   'excluded_by_keyword': excluded, 'duplicates': dups,
                   'n_runs': int(len(runs)),
                   'protein_groups': int(df['Protein.Group'].nunique())}
    if len(combined['sources']) > 1:
        ctx.summary['combined'] = combined


def step_channel_norm(ctx):
    p = ctx.params
    df = _report(ctx)
    found = detect_channels(df)
    nc = p['normalize_channel']
    if nc not in found:
        raise ValueError(f'normalize_channel {nc!r} is not in the report (channels: {found})')
    df, shifts = normalize_to_channel(df, nc, channel_qval=p['channel_qval'])
    df.to_parquet(ctx.path('report.parquet'), index=False)
    ctx.table(shifts, 'channel_normalization_shifts.csv', 'Per-run normalisation shifts',
              caption=f'Log shift from channel {nc}.')
    ctx.summary = {'normalize_channel': nc,
                   'shift_range': [float(shifts['precursor'].min()),
                                   float(shifts['precursor'].max())]}


def step_channel_split(ctx):
    p = ctx.params
    df = _report(ctx)
    found = detect_channels(df)
    if len(found) < 2:
        raise ValueError('the report is not multiplexed (no Channel values)')
    nc = ''
    if ctx.has('report') and ctx.provider('report')[0] == 'channel_norm':
        nc = ctx.rec('report').get('summary', {}).get('normalize_channel', '')
    if p['stream'] == 'channels':
        keep = list(p['channels']) or list(found)
        bad = [c for c in keep if c not in found]
        if bad:
            raise ValueError(f'channels {bad} not in the report (channels present: {found})')
        out = split_channels(df, keep, channel_qval=p['channel_qval'])
        ctx.summary = {'stream': 'channels', 'channels_analysed': keep,
                       'dea_channels': [c for c in keep if c != nc], 'normalize_channel': nc}
    else:
        summ = list(p['sum_channels'])
        bad = [c for c in summ if c not in found]
        if bad:
            raise ValueError(f'sum_channels {bad} not in the report (channels: {found})')
        out = sum_channels_report(df, summ)
        ctx.summary = {'stream': 'total', 'sum_channels': summ, 'normalize_channel': nc}
    out.to_parquet(ctx.path('report.parquet'), index=False)
    ctx.summary['rows'] = int(len(out))


def step_precursor_filter(ctx):
    p = ctx.params
    df = _report(ctx)
    n0 = len(df)
    clean = cleanreport(df, lib_pg_qval=p['lib_pg_qval'], qval=p['qval'])
    del df
    clean['Run'] = clean['Run'].astype(str)
    if 'MS.Run' in clean.columns:
        clean['MS.Run'] = clean['MS.Run'].astype(str)
    clean.to_parquet(ctx.path('clean.parquet'), index=False)
    print(f'  {len(clean)}/{n0} precursor rows pass; '
          f'{clean["Protein.Group"].nunique()} protein groups')
    ctx.summary = {'rows': int(len(clean)), 'rows_before': int(n0),
                   'protein_groups': int(clean['Protein.Group'].nunique())}


def step_peptide_filter(ctx):
    p = ctx.params
    clean = _clean(ctx)
    n_pg0, n0 = clean['Protein.Group'].nunique(), len(clean)
    steps = {}
    if p['proteotypic_only'] and 'Proteotypic' in clean:
        clean = clean[clean['Proteotypic'].astype(float) > 0]
        steps['proteotypic'] = int(len(clean))
    if p['exclude_modified'] and 'Modified.Sequence' in clean:
        mods = clean['Modified.Sequence'].astype(str).str.replace(r'\(UniMod:4\)', '', regex=True)
        clean = clean[~mods.str.contains(r'[\(\[]', regex=True)]
        steps['unmodified'] = int(len(clean))
    if p['charges'] and 'Precursor.Charge' in clean:
        ch = {int(c) for c in p['charges']}
        clean = clean[clean['Precursor.Charge'].astype(int).isin(ch)]
        steps['charge'] = int(len(clean))
    if p['min_peptides'] > 1:
        pep = 'Stripped.Sequence' if 'Stripped.Sequence' in clean else 'Precursor.Id'
        n = clean.groupby('Protein.Group')[pep].nunique()
        clean = clean[clean['Protein.Group'].isin(n.index[n >= p['min_peptides']])]
        steps['min_peptides'] = int(len(clean))
    clean.to_parquet(ctx.path('clean.parquet'), index=False)
    print(f'  {len(clean)}/{n0} rows, {clean["Protein.Group"].nunique()}/{n_pg0} protein groups')
    ctx.summary = {'rows': int(len(clean)), 'rows_before': int(n0),
                   'protein_groups': int(clean['Protein.Group'].nunique()),
                   'protein_groups_before': int(n_pg0), 'rows_after_each_filter': steps}


def step_contaminants(ctx):
    clean = _clean(ctx)
    n0 = clean['Protein.Group'].nunique()
    tag = _resolve_contam_tag(clean, ctx.params['contam_tag'])
    if tag is not None:
        clean = remove_contam_precursors(clean, contam_tag=tag)
        print(f'  contaminant removal ({tag!r}): {n0} -> '
              f'{clean["Protein.Group"].nunique()} protein groups')
    clean.to_parquet(ctx.path('clean.parquet'), index=False)
    ctx.summary = {'contaminant_tag': tag, 'protein_groups_before': int(n0),
                   'protein_groups': int(clean['Protein.Group'].nunique())}


# Organism of a UniProt entry name (ALBU_HUMAN -> HUMAN).
_ORGANISM_CODE = re.compile(r'_([A-Z0-9]{3,5})$')


def _organisms(names):
    """Organism of each protein group from its Protein.Names: the species
    codes of its entries joined by + ('' when none has one)."""
    def one(v):
        codes = {m.group(1) for n in str(v).split(';')
                 if (m := _ORGANISM_CODE.search(n.strip()))}
        return '+'.join(sorted(codes))
    return names.map(one)


def _groups_table(clean, id_qval, contam_tag):
    """One row per protein group of the clean report: names, genes,
    organism, source, identification counts, contaminant and shared flags."""
    pg = clean['Protein.Group'].astype(str)
    first = lambda col: (clean[col].astype(str).groupby(pg).first() if col in clean
                         else pd.Series('', index=pg.unique()))
    t = pd.DataFrame({'Protein.Names': first('Protein.Names'), 'Genes': first('Genes')})
    t.index.name = 'Protein.Group'
    t['organism'] = _organisms(t['Protein.Names'])
    if 'Source' in clean:
        src = clean.groupby(pg)['Source'].agg(lambda x: '+'.join(sorted(set(map(str, x)))))
        t['source'] = src.reindex(t.index).fillna('')
        no_org = t['organism'] == ''
        t.loc[no_org, 'organism'] = t.loc[no_org, 'source']
    else:
        t['source'] = ''
    t.loc[t['organism'] == '', 'organism'] = 'unknown'
    ok = pd.Series(True, index=clean.index)
    for c in ('Q.Value', 'PG.Q.Value'):
        if c in clean:
            ok &= clean[c].astype(float) <= id_qval
    idd = clean[ok]
    ipg = pg[ok]
    pep = 'Stripped.Sequence' if 'Stripped.Sequence' in clean else 'Precursor.Id'
    prec = 'Precursor.Original' if 'Precursor.Original' in clean else 'Precursor.Id'
    for col, src_col in (('n_peptides', pep), ('n_precursors', prec), ('n_runs', 'Run')):
        t[col] = idd.groupby(ipg)[src_col].nunique().reindex(t.index).fillna(0).astype(int)
    t['contaminant'] = t.index.str.contains(contam_tag, regex=False) if contam_tag else False
    if 'Shared.Sources' in clean:
        t['shared'] = (clean['Shared.Sources'] != '').groupby(pg).any().reindex(t.index) \
            .fillna(False).astype(bool)
    else:
        t['shared'] = False
    return t


def _group_runs(clean, id_qval):
    """Per run and protein group: identified peptides and precursors (at
    Q.Value and PG.Q.Value <= id_qval), for per-run counts by set."""
    ok = pd.Series(True, index=clean.index)
    for c in ('Q.Value', 'PG.Q.Value'):
        if c in clean:
            ok &= clean[c].astype(float) <= id_qval
    d = clean[ok]
    pep = 'Stripped.Sequence' if 'Stripped.Sequence' in d else 'Precursor.Id'
    prec = 'Precursor.Original' if 'Precursor.Original' in d else 'Precursor.Id'
    g = d.groupby([d['Run'].astype(str), d['Protein.Group'].astype(str)])
    out = pd.DataFrame({'n_peptides': g[pep].nunique(), 'n_precursors': g[prec].nunique()})
    if 'PG.MaxLFQ' in d:   # natural log (precursor filter); 0 / missing: not quantified
        out['log_maxlfq'] = g['PG.MaxLFQ'].max().replace(0, np.nan)
    return out.reset_index()


def _eval_set(tree, t, sets):
    """Boolean Series (over the groups table t) of one set rule's tree."""
    kind = tree[0]
    if kind == 'or':
        return _eval_set(tree[1], t, sets) | _eval_set(tree[2], t, sets)
    if kind == 'and':
        return _eval_set(tree[1], t, sets) & _eval_set(tree[2], t, sets)
    if kind == 'not':
        return ~_eval_set(tree[1], t, sets)
    if kind == 'cmp':
        _, what, op, num = tree
        v = t[f'n_{what}']
        return {'<=': v <= num, '>=': v >= num, '<': v < num, '>': v > num, '=': v == num}[op]
    _, atom, val = tree
    if atom == 'organism':
        return t['organism'].str.upper() == val.upper()
    if atom == 'source':
        return t['source'].str.split('+').map(lambda xs: val in xs)
    if atom in ('contains', 'regex'):
        text = pd.Series(t.index, index=t.index) + ' ' + t['Protein.Names'] + ' ' + t['Genes']
        if atom == 'contains':
            return text.str.lower().str.contains(val.lower(), regex=False)
        return text.str.contains(val, regex=True)
    if atom == 'ids':
        ids = {x.strip() for x in val.split(',') if x.strip()}
        return pd.Series([g in ids or bool({strip_source(a) for a in g.split(';')} & ids)
                          for g in t.index], index=t.index)
    if atom == 'set':
        if val not in sets:
            raise ValueError(f'set:{val}: no set of that name (defined above it, or automatic)')
        return sets[val]
    return t[atom].astype(bool)   # contaminant, shared


def _match_pairs(q, r, p):
    """(query row, reference row) index pairs of precursors that match:
    same precursor id, or m/z within ppm and RT.Start / RT.Stop each within
    rt_tol; within the same run or across all runs (p['within'])."""
    prec = 'Precursor.Original' if 'Precursor.Original' in q else 'Precursor.Id'
    if p['match'] == 'precursor':
        on = [prec] + (['Run'] if p['within'] == 'run' else [])
        m = q[on].reset_index().merge(r[on].reset_index(), on=on, suffixes=('_q', '_r'))
        return m['index_q'].to_numpy(), m['index_r'].to_numpy()
    cols = ['Precursor.Mz', 'RT.Start', 'RT.Stop']
    missing = [c for c in cols if c not in q]
    if missing:
        raise ValueError(f'matching by m/z and RT needs report columns {missing}')
    tol, rt = p['ppm'] * 1e-6, p['rt_tol']
    blocks = (q.groupby('Run').groups.items() if p['within'] == 'run'
              else [(None, q.index)])
    r_by_run = r.groupby('Run').groups if p['within'] == 'run' else None
    out_q, out_r = [], []
    for run, qidx in blocks:
        ridx = r.index if run is None else r_by_run.get(run)
        if ridx is None or not len(ridx):
            continue
        rr = r.loc[ridx, cols].dropna().sort_values('Precursor.Mz')
        rmz, rs, re_ = (rr[c].to_numpy(float) for c in cols)
        rid = rr.index.to_numpy()
        qq = q.loc[qidx, cols].dropna()
        for start in range(0, len(qq), 200_000):   # bounded memory
            c = qq.iloc[start:start + 200_000]
            qmz, qs, qe = (c[col].to_numpy(float) for col in cols)
            lo = np.searchsorted(rmz, qmz * (1 - tol), side='left')
            hi = np.searchsorted(rmz, qmz * (1 + tol), side='right')
            cnt = hi - lo
            if not cnt.sum():
                continue
            qi = np.repeat(np.arange(len(c)), cnt)
            ri = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt) + np.repeat(lo, cnt)
            ok = (np.abs(rs[ri] - qs[qi]) <= rt) & (np.abs(re_[ri] - qe[qi]) <= rt)
            out_q.append(c.index.to_numpy()[qi[ok]])
            out_r.append(rid[ri[ok]])
    if not out_q:
        return np.array([], dtype=int), np.array([], dtype=int)
    return np.concatenate(out_q), np.concatenate(out_r)


def _sharing(clean, t, query, ref, p):
    """Per protein group of *query*: (category, n_precursors, n_matched,
    partner, partner_shared) against the precursors of *ref*'s groups (a
    group in both sets is not compared with itself)."""
    pg = clean['Protein.Group'].astype(str)
    prec = 'Precursor.Original' if 'Precursor.Original' in clean else 'Precursor.Id'
    qg = set(t.index[query])
    q = clean[pg.isin(qg)]
    r = clean[pg.isin(set(t.index[ref]))]
    qi, ri = _match_pairs(q, r, p)
    pairs = pd.DataFrame({'q': pg.loc[qi].to_numpy(), 'prec': clean.loc[qi, prec].to_numpy(),
                          'r': pg.loc[ri].to_numpy()})
    pairs = pairs[pairs['q'] != pairs['r']].drop_duplicates()
    n_prec = q.groupby(pg.loc[q.index])[prec].nunique()
    n_hit = pairs.groupby('q')['prec'].nunique()
    res = pd.DataFrame({'n_precursors': n_prec}).reindex(sorted(qg)).fillna(0).astype(int)
    res['n_matched'] = n_hit.reindex(res.index).fillna(0).astype(int)
    res['category'] = np.where(res['n_matched'] == 0, 'clean',
                               np.where(res['n_matched'] >= res['n_precursors'], 'degen', 'mixed'))
    res.loc[t.loc[res.index, 'contaminant'].astype(bool).to_numpy(), 'category'] = 'contaminant'
    top = pairs.groupby(['q', 'r'])['prec'].nunique().reset_index()
    top = top.sort_values(['q', 'prec', 'r'], ascending=[True, False, True]).drop_duplicates('q')
    top = top.set_index('q')
    res['partner'] = top['r'].reindex(res.index).fillna('')
    res['partner_shared'] = top['prec'].reindex(res.index).fillna(0).astype(int)
    return res


_AUTO_COMPARE_MIN = 10


def _auto_comparisons(t, sets, how):
    """The comparisons of the organisms when none is given: [(query,
    reference, prefix)]. Organisms with at least _AUTO_COMPARE_MIN protein
    groups that are not contaminants; two are compared both ways, more each
    against all the others (a set not_<organism>, added to *sets*)."""
    real = t[~t['contaminant'].astype(bool)]
    n = real['organism'].value_counts()
    orgs = sorted(o for o, k in n.items()
                  if k >= _AUTO_COMPARE_MIN and o != 'unknown' and '+' not in o
                  and opt.SET_NAME.fullmatch(o))
    small = sorted(o for o, k in n.items() if k < _AUTO_COMPARE_MIN and o != 'unknown')
    if len(orgs) < 2:
        return []
    if small:
        print(f'  organisms not compared (under {_AUTO_COMPARE_MIN} protein groups): '
              + ', '.join(small[:8]) + (' ...' if len(small) > 8 else ''))
    for o in orgs:
        if o not in sets:
            sets[o], how[o] = t['organism'] == o, f'organism:{o}'
    if len(orgs) == 2:
        a, b = orgs
        pairs = [(a, b, a), (b, a, b)]
    else:
        codes = t['organism'].str.split('+')
        notc = ~t['contaminant'].astype(bool)
        pairs = []
        for o in orgs:
            name = f'not_{o}'
            if name not in sets:
                sets[name] = notc & codes.map(
                    lambda xs, o=o: any(x != o and x != 'unknown' for x in xs))
                how[name] = f'not contaminant & organism other than {o}'
            pairs.append((o, name, o))
    print('  comparing the organisms: ' + '; '.join(f'{q} vs {r}' for q, r, _ in pairs))
    return pairs


def step_protein_sets(ctx):
    p = ctx.params
    clean = _clean(ctx)
    tag = _resolve_contam_tag(clean, p['contam_tag'])
    t = _groups_table(clean, p['id_qval'], tag)
    _group_runs(clean, p['id_qval']).to_parquet(ctx.path('group_runs.parquet'), index=False)
    rules = opt.parse_sets(p['sets'])
    given = {name for name, _ in rules}
    sets, how = {}, {}
    if p['auto_sets']:
        for org in sorted(set(t['organism'])):
            if org not in given and org != 'unknown' and '+' not in org:
                sets[org], how[org] = t['organism'] == org, f'organism:{org}'
        for src in sorted({x for v in t['source'] for x in v.split('+') if x}):
            if src not in given and src not in sets:
                sets[src], how[src] = t['source'].str.split('+').map(lambda xs: src in xs), \
                    f'source:{src}'
    pending = opt.parse_compare(p['compare'])
    if not pending and p['auto_compare']:
        pending = _auto_comparisons(t, sets, how)
    compared = {}

    def run_comparisons():
        # Every comparison whose two sets now exist; its category sets follow.
        for q, r, prefix in list(pending):
            if q in sets and r in sets:
                res = _sharing(clean, t, sets[q], sets[r], p)
                compared[f'{q} vs {r}'] = res
                col = res['category'].reindex(t.index).fillna('')
                for cat in opt.SHARING:
                    sets[f'{prefix}.{cat}'] = col == cat
                    how[f'{prefix}.{cat}'] = f'{q} vs {r}: {cat}'
                pending.remove((q, r, prefix))
                c = res['category'].value_counts()
                print(f'  {q} vs {r}: ' + ', '.join(f'{k} {int(c.get(k, 0))}' for k in opt.SHARING))
    run_comparisons()
    for (name, tree), line in zip(rules, p['sets']):
        sets[name] = _eval_set(tree, t, sets).astype(bool)
        how[name] = line.partition('=')[2].strip()
        run_comparisons()
    if pending:
        raise ValueError('compare: no set named ' + ', '.join(
            sorted({x for q, r, _ in pending for x in (q, r) if x not in sets})))
    for key, res in compared.items():
        t[key] = res['category'].reindex(t.index)
        t[key + ' matched'] = res['n_matched'].reindex(t.index).astype('Int64')
        t[key + ' partner'] = res['partner'].reindex(t.index)
    names = list(sets)
    t['sets'] = [';'.join(n for n in names if sets[n].iat[i]) for i in range(len(t))]
    out = t.reset_index()
    ctx.table(out, 'protein_sets.csv', 'Protein groups and their sets', index=False,
              item=('protein', 'Protein.Group'),
              info='organism: species code(s) of the UniProt entry names (else the source '
                   'report). source: the report(s) the group is in. n_peptides / n_precursors / '
                   f'n_runs: identified at Q.Value and PG.Q.Value <= {p["id_qval"]:g}. '
                   'contaminant: tagged by the contaminant FASTA. shared: a precursor also '
                   'found by another search in the same run. sets: the named sets it is in. '
                   '"A vs B": the group\'s category against set B (clean / mixed / degen / '
                   'contaminant; blank if not in A); "A vs B matched": its precursors matching '
                   'one of B; "A vs B partner": the group of B sharing most of them.')
    sizes = pd.DataFrame({'set': names, 'rule': [how[n] for n in names],
                          'protein_groups': [int(sets[n].sum()) for n in names]})
    ctx.table(sizes, 'set_sizes.csv', 'Protein sets', index=False)
    orgs = t['organism'].value_counts()
    print(f'  {len(t)} protein groups; organisms: '
          + ', '.join(f'{k} {v}' for k, v in orgs.head(8).items())
          + ('' if len(orgs) <= 8 else ' ...'))
    for n in names:
        print(f'  set {n}: {int(sets[n].sum())} protein groups ({how[n]})')
    ctx.summary = {'protein_groups': int(len(t)), 'organisms': {k: int(v) for k, v in orgs.items()},
                   'sets': {n: int(sets[n].sum()) for n in names}, 'contaminant_tag': tag,
                   'comparisons': {k: {c: int((v['category'] == c).sum()) for c in opt.SHARING}
                                   for k, v in compared.items()}}


def _psets(ctx):
    """The Protein sets step's table, indexed by Protein.Group."""
    t = pd.read_csv(ctx.inp('psets', 'protein_sets.csv'), dtype={'Protein.Group': str, 'sets': str},
                    keep_default_na=False)
    return t.set_index('Protein.Group')


def _set_names(ctx):
    """The set names of the Protein sets step above (empty without one)."""
    if not ctx.has('psets'):
        return set()
    known = set(n for v in _psets(ctx)['sets'] for n in v.split(';') if n)
    sizes = pd.read_csv(ctx.inp('psets', 'set_sizes.csv'), keep_default_na=False)
    return known | set(sizes['set'].astype(str))


def _set_members(ctx, names):
    """Protein groups in any of the named sets (Protein sets step above)."""
    if not ctx.has('psets'):
        raise ValueError('choosing protein sets needs a Protein sets step above')
    t = _psets(ctx)
    known = _set_names(ctx)
    bad = [n for n in names if n not in known]
    if bad:
        raise ValueError(f'no protein set named {", ".join(bad)} (sets: {", ".join(sorted(known))})')
    want = set(names)
    return set(t.index[[bool(want & set(v.split(';'))) for v in t['sets']]])


def step_protein_select(ctx):
    """Protein groups removed by hand from the clean report (every precursor
    of theirs), before any run counts, normalisation or quantification."""
    p = ctx.params
    clean = _clean(ctx)
    pg = clean['Protein.Group'].astype(str)
    groups = pd.Index(pg.unique())
    members = {g: set(g.split(';')) for g in groups} if p['match'] == 'member' else None

    def matching(ids):
        ids = {str(x) for x in ids}
        if members is not None:   # a whole group given counts by its accessions
            ids = {a for x in ids for a in x.split(';') if a}
            return groups[[bool(ids & members[g]) for g in groups]], \
                sorted(ids - set().union(*members.values()))
        return groups[groups.isin(ids)], sorted(ids - set(groups))
    only, drop = p['only_proteins'], p['drop_proteins']
    keep, nf_only = matching(only) if only else (groups, [])
    gone, nf_drop = matching(drop)
    reason = pd.Series('', index=groups, dtype=object)
    if only:
        reason[~groups.isin(keep)] = 'not in the chosen set'
    if p.get('keep_sets'):
        reason[(reason == '') & ~groups.isin(_set_members(ctx, p['keep_sets']))] = \
            'not in the chosen protein sets'
    if p.get('drop_sets'):
        reason[groups.isin(_set_members(ctx, p['drop_sets']))] = 'in a removed protein set'
    reason[groups.isin(gone)] = 'removed by hand'
    removed = reason[reason != '']
    out = clean[~pg.isin(removed.index)]
    if out.empty:
        raise ValueError('every protein group was removed')
    not_found = sorted(set(nf_only) | set(nf_drop))
    if not_found:
        print(f'  Warning: {len(not_found)} id(s) match no protein group of the report: '
              f'{not_found[:10]}{" ..." if len(not_found) > 10 else ""}')
    out.to_parquet(ctx.path('clean.parquet'), index=False)
    n_prec = pg[pg.isin(removed.index)].groupby(pg).size()
    t = pd.DataFrame({'Protein.Group': removed.index, 'reason': removed.to_numpy(),
                      'rows': n_prec.reindex(removed.index).fillna(0).astype(int).to_numpy()})
    ctx.table(t, 'removed_proteins.csv', 'Protein groups removed', index=False,
              item=('protein', 'Protein.Group'),
              info='Every protein group taken out of the data here, why, and how many report '
                   'rows (precursors x runs) went with it.')
    print(f'  manual protein removal: {len(groups)} -> {len(groups) - len(removed)} '
          'protein groups')
    ctx.summary = {'protein_groups_before': int(len(groups)),
                   'protein_groups': int(len(groups) - len(removed)),
                   'removed': int(len(removed))}
    if not_found:
        ctx.summary['not_found'] = not_found


# ---------------------------------------------------------------------------
# Steps: runs
# ---------------------------------------------------------------------------

def _qc_metadata(runs, p):
    """Per-run metadata from the samples table or the substring mappings; runs
    absent from the samples table are excluded."""
    runs = [str(r) for r in runs]
    if p['samples'] is not None:
        rows = {r['run']: r for r in p['samples']}
        unknown = sorted(set(rows) - set(runs))
        if unknown:
            print(f'  Warning: {len(unknown)} sample(s) not in the report: {unknown[:5]}')
        covs = sorted({k for r in p['samples'] for k in (r.get('covariates') or {})})
        recs = []
        for r in runs:
            x = rows.get(r, {})
            rec = {'Run': r, 'batch': x.get('batch', 'all'),
                   'condition': x.get('condition', 'unknown'), 'time': x.get('time'),
                   'subject': x.get('subject', ''), 'include': x.get('include', False),
                   'in_samples': r in rows}
            for c in covs:
                rec[f'cov.{c}'] = (x.get('covariates') or {}).get(c)
            recs.append(rec)
        return pd.DataFrame(recs).set_index('Run')
    bmap, cmap = p['batch_substrings'], p['condition_substrings']
    batch = _match_substrings(runs, bmap) if bmap else {r: 'all' for r in runs}
    bad = [r for r, v in batch.items() if v is None]
    if bad:
        raise ValueError(f'No batch substring matched these runs: {bad[:5]}')
    cond = _match_substrings(runs, cmap) if cmap else {r: 'unknown' for r in runs}
    bad = [r for r, v in cond.items() if v is None]
    if bad:
        raise ValueError(f'No condition substring matched these runs: {bad[:5]}')
    return pd.DataFrame({'batch': batch, 'condition': cond, 'time': None, 'subject': '',
                         'include': True, 'in_samples': True}).rename_axis('Run')


def step_samples(ctx):
    p = ctx.params
    clean = _clean(ctx)
    info = pd.read_csv(ctx.inp('runinfo', 'runs.csv'), dtype={'Run': str, 'duplicate_of': str})
    info = info.set_index('Run')
    per_channel = ctx.per_channel
    unit = _ms_unit(clean, per_channel)

    counts = run_id_counts(clean, qval=p['id_qval'], pg_qval=p['id_qval'])
    quantified = (clean[clean['PG.MaxLFQ'] > 0].groupby('Run')['Protein.Group']
                  .nunique().reindex(counts.index).fillna(0).astype(int))
    counts['n_quantified'] = quantified
    if unit == 'MS.Run':
        counts = counts.join(clean.drop_duplicates('Run').set_index('Run')[['MS.Run']])
    ctx.table(counts, 'id_counts.csv', 'Identifications per sample',
              item=('run', 'MS.Run' if unit == 'MS.Run' else None))

    runs = run_id_counts(clean, run_col=unit, qval=p['id_qval'], pg_qval=p['id_qval'])
    runs['n_quantified'] = (counts.groupby(unit)['n_quantified'].max() if unit == 'MS.Run'
                            else counts['n_quantified'])
    runs.index = runs.index.astype(str)
    # Runs that lost every identification still appear (zero counts).
    runs = runs.reindex(sorted(set(runs.index) | set(info.index))).fillna(0).astype(int)
    runs.index.name = 'Run'
    runs['duplicate_of'] = info['duplicate_of'].reindex(runs.index)
    t = runs.join(_qc_metadata(runs.index, p))
    if 'Source' in info:
        t['source'] = info['Source'].reindex(t.index).fillna('')
    t['forced'] = ''
    t['kept'] = t['include'].astype(bool)
    t['reason'] = np.where(t['kept'], '', np.where(t['in_samples'], 'excluded in samples',
                                                   'not in samples table'))
    for r in p['force_drop']:
        if r in t.index:
            t.loc[r, ['kept', 'reason', 'forced']] = [False, 'forced drop', 'drop']
    for r in p['force_keep']:
        if r in t.index:
            was = t.loc[r, 'reason']
            t.loc[r, ['kept', 'reason', 'forced']] = [
                True, 'forced keep' + (f' (was: {was})' if was else ''), 'keep']
    missing = sorted(set(p['force_keep'] + p['force_drop']) - set(t.index))
    if missing:
        print(f'  Warning: override(s) for runs not in the report: {missing}')
    t = t.drop(columns=['in_samples'])
    ctx.table(t, 'runs.csv', 'Runs and their metadata', item=('run', None),
              caption=f'Counts at Q.Value and PG.Q.Value <= {p["id_qval"]}; n_quantified is '
                      'protein groups with PG.MaxLFQ (best channel when multiplexed).')
    kept = t[t['kept']]
    print(f'  {len(kept)}/{len(t)} runs included')
    ctx.summary = {'n_runs': int(len(t)), 'n_included': int(len(kept)),
                   'conditions': sorted(kept['condition'].unique().tolist()),
                   'batches': sorted(kept['batch'].unique().tolist()),
                   'unit': 'MS run' if unit == 'MS.Run' else 'run'}


def _drop(t, mask, reason):
    """Drop runs (not forced kept) under mask; returns how many."""
    mask = mask & t['kept'] & (t['forced'] != 'keep')
    t.loc[mask, 'reason'] = reason if isinstance(reason, str) else reason[mask]
    t.loc[mask, 'kept'] = False
    return int(mask.sum())


def _finish_runs(ctx, t, what, extra=None):
    kept = int(t['kept'].sum())
    if not kept:
        best = int(t['n_quantified'].max()) if len(t) else 0
        raise ValueError(f'No runs are left after {what} (reasons in the runs table). '
                         f'The highest per-run protein count is {best}.')
    ctx.table(t, 'runs.csv', 'Run decisions', item=('run', None),
              caption='Every run, its metadata, and whether it goes forward.')
    reasons = t.loc[~t['kept'], 'reason'].str.replace(r' \(.*| of .*', '', regex=True)
    print(f'  Keeping {kept}/{len(t)} runs')
    ctx.summary = dict({'n_runs': int(len(t)), 'n_kept': kept,
                        'dropped': reasons.value_counts().to_dict()}, **(extra or {}))


def step_run_filter(ctx):
    p = ctx.params
    t = _runs(ctx)
    n = {}
    if p['drop_duplicates']:
        n['duplicates'] = _drop(t, t['duplicate_of'].notna(),
                                'duplicate of ' + t['duplicate_of'].fillna(''))
    n['few_proteins'] = _drop(t, t['n_quantified'] < p['min_proteins_per_run'],
                              f'fewer than {p["min_proteins_per_run"]} proteins')
    _finish_runs(ctx, t, 'the run filters', {'dropped_here': n})


def step_run_cut(ctx):
    p = ctx.params
    t = _runs(ctx)
    metric, method = p['run_cut_metric'], p['run_cut']
    by = {'all': None, 'condition': 'condition', 'batch': 'batch'}[p['run_cut_by']]
    cand = t[t['kept']]
    groups = [('all runs', cand)] if by is None else list(cand.groupby(by))
    ncol = min(3, len(groups))
    nrow = int(np.ceil(len(groups) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.5 * ncol, 4.5 * nrow), squeeze=False)
    for ax in axes.ravel()[len(groups):]:
        ax.set_visible(False)
    label = {'n_peptides': 'identified peptides per run',
             'n_protein_groups': 'identified protein groups per run'}[metric]
    cuts = []
    for ax, (g, sub) in zip(axes.ravel(), groups):
        x = sub[metric].astype(float)
        if method == 'smooth-min':
            cut = run_cut_smooth_min(x, bw_method=p['run_cut_bw'])
        elif method == 'gmm':
            cut = run_cut_gmm(x)
        else:
            cut = {'cutoff': float(p['run_cut_threshold']), 'reason': ''}
        c = cut['cutoff']
        plot_run_cut(x, method, cut, label=label, ax=ax,
                     title=f'{g}: run cut ({method})' if by else None)
        below = sub.index[x < c] if np.isfinite(c) else []
        n = _drop(t, t.index.isin(below), f'run cut ({metric} < {c:.0f})'
                  if np.isfinite(c) else '')
        cuts.append({'group': str(g), 'cutoff': None if not np.isfinite(c) else float(c),
                     'dropped': n, 'reason': cut.get('reason', '')})
        print(f'  Run cut ({method}, {g}): '
              + (f'cutoff {c:.0f} {metric}; dropping {n}/{len(sub)}'
                 if np.isfinite(c) else f'no cut ({cut.get("reason", "")})'))
    ctx.fig(fig, f'run_cut_{method}.png', 'Run cut',
            caption=f'{label}, {p["run_cut_by"]}: the fit and the cutoff.',
            info=f'x: {label}. y: density (a histogram of the runs, scaled to area 1). The '
                 'curves are the fitted distribution (its components, or a smoothed density); '
                 'runs left of the vertical cutoff line are dropped.')
    _finish_runs(ctx, t, 'the run cut', {'run_cut': cuts})


def step_qc_matrix(ctx):
    t = _runs(ctx)
    clean = _clean(ctx)
    per_channel = ctx.per_channel
    unit = _ms_unit(clean, per_channel)
    km = t[t['kept']]
    kept = km.index.tolist()
    clean = clean[clean[unit].astype(str).isin(kept)]
    if clean.empty:
        raise ValueError('none of the kept runs has precursors in the filtered report')
    channels = (ctx.rec('stream').get('summary', {}).get('channels_analysed', [])
                if ctx.has('stream') else [])
    if per_channel:
        if not channels:
            channels = sorted(clean['Channel'].astype(str).unique())
        meta = {f'{r}{CHANNEL_SEP}{ch}': {'batch': row['batch'],
                                          'condition': f'{row["condition"]}_{ch}'}
                for r, row in km.iterrows() for ch in channels}
    else:
        meta = {r: {'batch': row['batch'], 'condition': row['condition']}
                for r, row in km.iterrows()}
    clean = assign_metadata(clean, meta)
    fullprotdf, pcadf = build_pcadf(clean, min_runs=0)
    pcadf.index.name = 'RunID'
    pcadf.to_parquet(ctx.path('pcadf_qc.parquet'))
    s = fullprotdf.drop_duplicates('Run').set_index('Run').rename_axis(None)
    ms = s['MS.Run'] if per_channel else pd.Series(s.index, index=s.index)
    samples = pd.DataFrame({
        'Run': s.index, 'RunID': s['RunID'], 'MS.Run': ms.values,
        'Channel': s['Channel'] if per_channel else '',
        'Batch': s['Batch'], 'Condition': s['Condition'],
        'BioCondition': ms.map(km['condition']).values if per_channel else s['Condition'],
        'Time': ms.map(km['time']).values,
        'Subject': ms.map(km['subject']).values if 'subject' in km else '',
    })
    for c in [c for c in km.columns if c.startswith('cov.')]:
        samples[c] = ms.map(km[c]).values
    samples = samples.sort_values('Run')
    ctx.table(samples, 'samples.csv', 'Samples', index=False)
    print(f'  {pcadf.shape[0]} samples x {pcadf.shape[1]} protein groups')
    ctx.summary = {'samples': int(pcadf.shape[0]), 'protein_groups': int(pcadf.shape[1]),
                   'missing_fraction': round(float(pcadf.isna().to_numpy().mean()), 4),
                   'conditions': sorted(samples['Condition'].unique().tolist()),
                   'batches': sorted(samples['Batch'].unique().tolist()),
                   'multiplexed': per_channel}


def step_outlier_qc(ctx):
    p = ctx.params
    t = _runs(ctx)
    pcadf = _qcmat(ctx)
    samples = _samples(ctx)
    per_channel = ctx.per_channel
    sel = _selection_matrix(pcadf, samples, per_channel)
    if per_channel:
        groups = t['condition'].reindex(sel.index) if p['within'] == 'condition' else None
    else:
        rid = samples.set_index('RunID')
        groups = rid['Condition'].reindex(sel.index) if p['within'] == 'condition' else None
    stats = outlier_stats(sel, groups)
    crit = {'correlation': ['corr'], 'pca': ['pca'], 'both': ['corr', 'pca']}[p['method']]
    flag = pd.Series(False, index=stats.index)
    if 'corr' in crit:
        flag |= stats['corr_z'] < -p['mad']
    if 'pca' in crit:
        flag |= stats['pca_z'] > p['mad']
    stats['outlier'] = flag
    # Map flagged rows (RunID or MS run) back to runs.
    if per_channel:
        run_of = pd.Series(stats.index, index=stats.index)
    else:
        run_of = samples.set_index('RunID')['Run'].reindex(stats.index)
    stats.index = run_of.values
    stats.index.name = 'Run'
    ctx.table(stats, 'outlier_stats.csv', 'Outlier statistics per run', item=('run', None))
    ctx.plot(lambda: plot_outliers(stats, p['mad']), 'outliers.png', 'Outlier criteria',
             info='One bar per sample (red: flagged as an outlier).\n'
                  'robust z: (value - median over samples) / (1.4826 × median absolute '
                  'deviation), a z-score that a few outliers cannot inflate.\n'
                  'Median correlation: each sample\'s median Pearson correlation with the other '
                  'samples' + (' of its condition' if p['within'] == 'condition' else '')
                  + '; strongly negative z = unlike the others. PCA distance: distance from '
                  'the centre in the first 3 principal components; strongly positive z = far '
                  f'out. Dotted line: the cutoff (±{p["mad"]:g}).')
    bad = stats.index[stats['outlier']]
    n = _drop(t, t.index.isin(bad), f'outlier ({p["method"]})')
    keep_runs = set(t.index[t['kept']])
    unit = 'MS.Run' if per_channel else 'Run'
    keep_samples = samples[samples[unit].astype(str).isin(keep_runs)]
    pcadf = pcadf.loc[pcadf.index.isin(keep_samples['RunID'])]
    pcadf.to_parquet(ctx.path('pcadf_qc.parquet'))
    ctx.table(keep_samples, 'samples.csv', 'Samples', index=False)
    _finish_runs(ctx, t, 'outlier removal', {'outliers': sorted(map(str, bad)),
                                             'dropped_here': n,
                                             'samples': int(len(keep_samples))})


# ---------------------------------------------------------------------------
# Steps: proteins and quantification
# ---------------------------------------------------------------------------

def step_feature_cut(ctx):
    p = ctx.params
    pcadf = _qcmat(ctx)
    samples = _samples(ctx)
    sel = _selection_matrix(pcadf, samples, ctx.per_channel)
    n_missing = (sel.isna() | (sel == 0)).sum(axis=0)
    nan_counts = sel.isna().sum(axis=0)
    cols = pd.Index(sel.columns.astype(str))
    mode = p['feature_cut_mode']
    only = [str(x) for x in p.get('only_proteins') or []]
    drop = [str(x) for x in p.get('drop_proteins') or []]
    if only:
        # A hand-picked set replaces the automatic cut.
        auto = cols
        threshold = None
    elif mode == 'smooth-min':
        keep, figs = _capture_figs(feature_cut_smooth_min, sel, plot=True,
                                   sigma=p['smooth_sigma'])
        for f in figs[:1]:
            var = sel.var(axis=0, skipna=True)
            ok = np.isfinite(var.to_numpy(float))
            hits.points(f.axes[0], nan_counts[ok].to_numpy(float), var[ok].to_numpy(float),
                        'protein', cols[ok])
            ctx.fig(f, 'feature_cut_smoothed_variance.png', 'Smooth-min feature cut',
                    caption='Variance vs missing runs per protein; the dotted line is the '
                            'cutoff.',
                    info='x: number of runs in which the protein is missing. y: variance of '
                         'its measured log abundances (smoothed over x). Proteins right of the '
                         'dotted line (missing in more runs) are left out of later steps.')
        auto = pd.Index(keep).astype(str)
        threshold = int(nan_counts.set_axis(cols)[auto].max()) if len(auto) else 0
    elif mode == 'max-missing':
        auto = cols[(n_missing <= p['feature_cut_n']).to_numpy()]
        threshold = p['feature_cut_n']
    else:   # 'none': only the lists below
        auto = cols
        threshold = None
    plt.close('all')
    reason = pd.Series('', index=cols, dtype=object)
    if only:
        reason[~cols.isin(only)] = 'not in the chosen set'
    else:
        reason[~cols.isin(auto)] = 'automatic cut'
    if p.get('keep_sets'):
        reason[(reason == '').to_numpy() & ~cols.isin(_set_members(ctx, p['keep_sets']))] = \
            'not in the chosen protein sets'
    if p.get('drop_sets'):
        reason[cols.isin(_set_members(ctx, p['drop_sets']))] = 'in a dropped protein set'
    reason[cols.isin(drop)] = 'dropped by hand'
    kept = cols[(reason == '').to_numpy()]
    not_found = sorted(set(only + drop) - set(cols))
    if not_found:
        print(f'  Warning: {len(not_found)} protein group(s) chosen by hand are not in the '
              f'QC matrix: {not_found[:10]}{" ..." if len(not_found) > 10 else ""}')
    table = pd.DataFrame({'Protein.Group': cols, 'n_missing': n_missing.to_numpy(),
                          'kept': cols.isin(kept), 'reason': reason.to_numpy()})
    ctx.table(table, 'proteins.csv', 'Proteins and the feature cut', index=False,
              item=('protein', 'Protein.Group'),
              info='reason: why a protein is left out of later steps (automatic cut, dropped '
                   'by hand, or not in the hand-picked set); blank when kept.')
    how = 'hand-picked set' if only else mode
    print(f'  feature cut ({how}): keeping {len(kept)}/{sel.shape[1]} proteins')
    ctx.summary = {'mode': mode, 'kept': int(len(kept)), 'total': int(sel.shape[1]),
                   'max_missing': threshold}
    if only:
        ctx.summary['only'] = len(only)
    if drop:
        ctx.summary['dropped_by_hand'] = int(cols.isin(drop).sum())
    if not_found:
        ctx.summary['not_found'] = not_found


def step_normalize(ctx):
    p = ctx.params
    samples = _samples(ctx)
    clean = _clean(ctx)
    clean = clean[clean['Run'].astype(str).isin(samples.index)].copy()
    # Precursor.Normalised is natural log in the clean report.
    logmat = (clean.drop_duplicates(['Precursor.Id', 'Run'])
              .pivot(index='Precursor.Id', columns='Run', values='Precursor.Normalised'))
    logmat = logmat.where(np.isfinite(logmat))
    method = p['method']
    extra = {}
    if method == 'median':
        norm, shifts = normalize_median(logmat, reference=p['reference'])
        ctx.table(shifts.rename('shift').to_frame(), 'shifts.csv', 'Per-sample shifts (log)')
        extra['shift_range'] = [float(shifts.min()), float(shifts.max())]
    elif method == 'quantile':
        norm = normalize_quantile(logmat)
    elif method == 'size_rulers':
        groups = clean.drop_duplicates('Protein.Group')
        slopes = size_slopes_for(groups, reference=p['ruler_ref'])
        pg = clean.drop_duplicates('Precursor.Id').set_index('Precursor.Id')['Protein.Group']
        norm, logsize, rulers = normalize_size_rulers(
            logmat, pg, slopes['slope'], n_rulers=p['n_rulers'], reference=p['reference'])
        genes = groups.set_index('Protein.Group').get('Genes')
        rulers.insert(0, 'reference_protein', slopes['entry_name'].reindex(rulers.index))
        if genes is not None:
            rulers.insert(0, 'Genes', genes.reindex(rulers.index))
        ctx.table(rulers.rename_axis('Protein.Group'), 'size_rulers.csv',
                  'Size-ruler proteins',
                  info='slope: log2 concentration vs log2 cell volume in bulk (Lanz et al. '
                       '2022; negative = diluted in larger cells, as histones are). present: '
                       'fraction of samples it was measured in. median_corr: median '
                       'correlation of the cell sizes it implies with those of the other '
                       'candidates (the rulers are the candidates that agree best).')
        sizes = pd.DataFrame({'log2_size': logsize / np.log(2),
                              'relative_size': np.exp(logsize)}).rename_axis('Run')
        sizes['Condition'] = cond_of = samples['Condition'].reindex(sizes.index)
        ctx.table(sizes, 'cell_sizes.csv', 'Estimated relative cell size per sample',
                  info='Relative to the geometric mean of the samples (log2_size 0, '
                       'relative_size 1), from the size-ruler proteins.')
        ctx.plot(lambda: plot_cell_sizes(sizes['log2_size'], cond_of),
                 'cell_sizes.png', 'Estimated cell size',
                 info='Each point is a sample: its estimated log2 cell size relative to the '
                      'average sample, from the size-ruler proteins, by condition.')
        extra.update({'matched': int(len(slopes)), 'rulers': list(rulers['reference_protein']),
                      'log2_size_range': [float(sizes['log2_size'].min()),
                                          float(sizes['log2_size'].max())]})
    else:
        norm = normalize_vsn(logmat, ctx.subdir('vsn'), rscript=ctx.rscript)
    cond = samples['Condition']
    ctx.plot(lambda: plot_norm_compare(logmat / np.log(2), norm / np.log(2), cond, method),
             'normalisation.png', 'Before and after normalisation',
             info='Top: density of the log2 precursor intensities of each sample (one line '
                  'per sample, coloured by condition); after normalisation the curves should '
                  'line up. Bottom: the same per sample as boxes (median, quartiles, whiskers '
                  'at 1.5 × the interquartile range; outliers hidden).')
    long = norm.stack().rename('_norm').reset_index()
    clean = clean.merge(long, on=['Precursor.Id', 'Run'], how='left')
    clean['Precursor.Normalised'] = clean['_norm'].where(clean['_norm'].notna(),
                                                         clean['Precursor.Normalised'])
    clean = clean.drop(columns='_norm')
    clean.to_parquet(ctx.path('clean.parquet'), index=False)
    print(f'  {method} normalisation of {logmat.shape[0]} precursors x {logmat.shape[1]} samples')
    ctx.summary = dict({'method': method, 'precursors': int(logmat.shape[0]),
                        'samples': int(logmat.shape[1])}, **extra)


def step_quant(ctx):
    p = ctx.params
    samples = _samples(ctx)
    to_id = samples.set_index('Run')['RunID'].to_dict()
    pcadf = _qcmat(ctx)
    if p['method'] == 'limpa':
        clean = _clean_for_samples(ctx, samples)
        cols = [c for c in ['Run', 'Precursor.Id', 'Protein.Group', 'Protein.Names',
                            'Genes', 'Proteotypic', 'Precursor.Normalised',
                            'Q.Value', 'Lib.Q.Value', 'Lib.PG.Q.Value']
                if c in clean.columns]
        # Natural-scale (unlogged) precursor report for limpa's readDIANN.
        limpa_input = clean[cols].copy()
        limpa_input['Precursor.Normalised'] = np.exp(
            limpa_input['Precursor.Normalised'].astype('float'))
        inp = ctx.path('limpa_input_report.parquet')
        limpa_input.to_parquet(inp, index=False)
        del clean, limpa_input
        res = run_limpa_pipeline(inp, ctx.subdir('limpa'), [], rscript=ctx.rscript)
        os.remove(inp)
        quant = res['protein_quant'].rename(index=to_id)
        quant_se = res['protein_se'].rename(index=to_id)
        res['peptide_quant'].to_parquet(ctx.path('peptide_quant.parquet'))
        res['peptide_se'].to_parquet(ctx.path('peptide_se.parquet'))
        genes = res['protein_genes']
        for f in ('protein_quant.csv', 'protein_se.csv', 'precursor_impute.csv',
                  'precursor_se.csv'):
            os.remove(ctx.path('limpa', f))  # same data as the parquet files
    else:
        m = pcadf.dropna(axis=1, how='all')
        if p['method'] == 'knn':
            quant = knn_impute(m, n_neighbors=p['knn_k'])
        else:
            quant = iterative_impute(m)
        quant = quant.dropna(axis=1, how='any')
        quant_se = pd.DataFrame(np.nan, index=quant.index, columns=quant.columns)
        genes = pd.DataFrame({'NObs': m[quant.columns].notna().sum(),
                              'PropObs': m[quant.columns].notna().mean()})
        genes.index.name = 'Protein.Group'
        # Proteins x samples (raw run names), natural log: the input for limma.
        to_run = {v: k for k, v in to_id.items()}
        quant.rename(index=to_run).T.to_csv(ctx.path('quant_matrix.csv'))
    quant.index.name = quant_se.index.name = 'RunID'
    quant.to_parquet(ctx.path('quant.parquet'))
    quant_se.to_parquet(ctx.path('quant_se.parquet'))
    ctx.table(genes, 'protein_genes.csv', 'Protein annotation', item=('protein', None))
    print(f'  {p["method"]}: {quant.shape[1]} proteins x {quant.shape[0]} samples')
    ctx.summary = {'method': p['method'], 'proteins': int(quant.shape[1]),
                   'samples': int(quant.shape[0])}


def _fit_input(ctx):
    sid, params, _ = ctx.provider('quant')
    if params['method'] == 'limpa':
        return ctx.inp('quant', 'limpa', 'y_protein.rds')
    return ctx.inp('quant', 'quant_matrix.csv')


def _extra_covariates(p):
    """Extra covariates as a DataFrame indexed by MS run name, or None."""
    if p.get('covariates_csv'):
        df = pd.read_csv(p['covariates_csv'])
        df.columns = [str(c) for c in df.columns]
        run_col = next((c for c in df.columns if c.lower() == 'run'), None)
        if run_col is None:
            raise ValueError(f'{p["covariates_csv"]} needs a "run" column')
        return df.set_index(df[run_col].astype(str)).drop(columns=[run_col]).astype(float)
    if p.get('extra_covariates'):
        return pd.DataFrame.from_dict(p['extra_covariates'], orient='index').astype(float)
    return None


def _missingness(pcadf, samples, per_channel):
    """Per-sample global missingness of the QC matrix (per MS run for
    multiplexed data, broadcast to its channel-samples), by RunID."""
    sel = _selection_matrix(pcadf, samples, per_channel)
    miss = (sel.isna() | (sel == 0)).mean(axis=1)
    if per_channel:
        return samples.set_index('RunID')['MS.Run'].map(miss).rename('global_missingness')
    return miss.rename('global_missingness')


def _covariate_frame(ctx, samples, pcadf, missingness=True, batch=True, covariates=True,
                     extra=None):
    """Design terms other than the conditions, indexed by raw Run (sample)."""
    per_channel = ctx.per_channel
    run_to_runid = samples['RunID'].to_dict()
    cov = pd.DataFrame(index=sorted(samples.index))
    if missingness:
        miss = _missingness(pcadf, samples, per_channel)
        cov['global_missingness'] = (miss.rename(index={v: k for k, v in run_to_runid.items()})
                                     .reindex(cov.index).fillna(0.0))
    batches = sorted(samples['Batch'].dropna().unique().tolist())
    if batch:
        for bt in batches[1:]:
            cov[bt] = (samples['Batch'].reindex(cov.index) == bt).astype(float)
    cols = []
    if covariates:
        for c in [c for c in samples.columns if c.startswith('cov.')]:
            vals = pd.to_numeric(samples[c], errors='coerce').reindex(cov.index)
            if vals.isna().any():
                raise ValueError(f'covariate {c[4:]!r} has no value for '
                                 f'{vals.index[vals.isna()][0]} (samples table)')
            cov[c[4:]] = vals.astype(float)
            cols.append(c[4:])
    if extra is not None:
        key = samples['MS.Run'] if per_channel else samples['Run']
        for col in extra.columns:
            vals = key.map(extra[col]).reindex(cov.index)
            if vals.isna().any():
                raise ValueError(f'covariate {col!r} has no value for '
                                 f'{vals.index[vals.isna()][0]}')
            cov[col] = vals.astype(float)
            cols.append(col)
    return cov, batches, cols


def step_de_fit(ctx):
    p = ctx.params
    mx = ctx.per_channel
    samples = _samples(ctx)
    pcadf = _qcmat(ctx)
    quant, _ = _quant(ctx)
    conditions = sorted(samples['Condition'].dropna().unique().tolist())
    cov_frame, batches, extra_cols = _covariate_frame(
        ctx, samples, pcadf, missingness=p['missingness_covariate'],
        covariates=p['sample_covariates'], extra=_extra_covariates(p))
    limma_batches = batches[1:]

    def _build_design(focals):
        d = cov_frame.copy()
        for c in focals:
            d[c] = (samples['Condition'].reindex(d.index) == c).astype(float)
        return d

    block = None
    if p['block_subject']:
        subj = samples['Subject'].fillna('').astype(str).reindex(cov_frame.index)
        if (subj == '').any():
            raise ValueError('block on subject: give every sample a subject (samples table)')
        if mx:
            print('  Note: multiplexed data is already blocked on the MS run; subject '
                  'blocking is not applied')
        else:
            block = subj
    groups, group_focals, mx_keys, involved, custom_w = [], {}, [], {}, {}
    reference = p['reference_condition'] if p['dea_scheme'] == 'reference' else None
    vs_mean = p['dea_scheme'] == 'vs-mean'
    meaningful = [c for c in conditions if c != 'unknown']
    if mx:
        if p['dea_scheme'] == 'custom':
            raise ValueError('custom contrasts are not available for the per-channel '
                             'analysis; use the channel contrasts')
        groups, mx_keys = _channel_contrast_groups(
            cov_frame, samples, (ctx.rec('stream').get('summary', {}) or {})
            .get('dea_channels', []), tuple(p['channel_contrasts']),
            reference_condition=reference, dea_vs_mean=vs_mean)
    elif len(meaningful) < 2:
        print(f'  fewer than 2 conditions ({meaningful}); no DE')
    elif p['dea_scheme'] == 'custom':
        weights = parse_contrasts(p['contrasts'], conditions)
        d = _build_design(conditions[1:])
        coefs = ['(Intercept)'] + list(d.columns)
        cmat = {}
        for name, w in weights.items():
            vec = pd.Series(0.0, index=coefs)
            for c, v in w.items():
                vec['(Intercept)'] += v
                if c != conditions[0]:
                    vec[c] += v
            cmat[name] = vec
            involved[name] = list(w)
            custom_w[name] = dict(w)
        groups.append({'name': 'custom', 'design': d, 'conditions': list(d.columns),
                       'contrasts': pd.DataFrame(cmat)})
        mx_keys = list(cmat)
    else:
        if reference and reference not in conditions:
            raise ValueError(f'reference condition {reference!r} is not among the '
                             f'conditions {conditions}')
        if vs_mean:
            for focal in conditions:
                name = f'{focal}_vs_others'
                d = _build_design([focal])
                groups.append({'name': name, 'design': d, 'conditions': list(d.columns)})
                group_focals[name] = [(focal, f'non_{focal}')]
                involved[name] = conditions
        else:
            if reference:
                pairs = [(c, reference) for c in conditions if c != reference]
            else:
                pairs = [(bb, a) for i, a in enumerate(conditions) for bb in conditions[i + 1:]]
            for ref in sorted({r for _, r in pairs}):
                focals = [f for f, r in pairs if r == ref]
                name = f'vs_{ref}'
                d = _build_design(focals)
                groups.append({'name': name, 'design': d, 'conditions': list(d.columns)})
                group_focals[name] = [(f, ref) for f in focals]
                for f in focals:
                    involved[f'{f}_vs_{ref}'] = [f, ref]
    for g in groups:
        if block is not None:
            g['block'] = block
        if p['treat_lfc']:
            g['treat_lfc'] = p['treat_lfc']
        g['p_adjust'] = p['p_adjust']

    dea = {}
    if groups:
        res = run_limpa_pipeline(_fit_input(ctx), ctx.subdir('limpa'), groups,
                                 rscript=ctx.rscript)
        full0 = res['dea'][groups[0]['name']]
        full0.to_csv(ctx.path('fit_full.tsv'), sep='\t')

        def _extract(full_df, cond, drop=()):
            names = {f'Coef.{cond}': 'Coef.cond', f'P.value.{cond}': 'P.value.cond',
                     f'adj.P.Val.{cond}': 'adj.P.Val.cond', f'SE.{cond}': 'SE.cond',
                     f't.{cond}': 't.cond'}
            keep = [c for c in full_df.columns
                    if c in names or (c.startswith('Coef.') and c[5:] not in drop)]
            return full_df[keep].rename(columns=names)

        if mx_keys:
            for key in mx_keys:
                dea[key] = _extract(full0, key, drop=set(mx_keys) - {key})
        else:
            for g in groups:
                for focal, ref in group_focals[g['name']]:
                    key = f'{focal}_vs_others' if vs_mean else f'{focal}_vs_{ref}'
                    dea[key] = _extract(res['dea'][g['name']], focal)
    if p['min_obs'] > 0 and dea:
        obs = pcadf.notna()
        cond_of = samples.set_index('RunID')['Condition'].reindex(obs.index)
        for key, df in dea.items():
            conds = involved.get(key)
            if not conds:
                continue
            n_min = pd.concat([obs[cond_of == c].sum() for c in conds], axis=1).min(axis=1)
            ok = n_min.index[n_min >= p['min_obs']]
            n0 = len(df)
            dea[key] = df.loc[df.index.intersection(ok)]
            print(f'  {key}: {len(dea[key])}/{n0} proteins observed in >= {p["min_obs"]} '
                  'samples of each side')
    cov_frame.to_csv(ctx.path('design_terms.csv'))
    directions = {k: _direction(k, custom_w.get(k)) for k in dea}
    n_sig = {}
    for key, df in dea.items():
        df.index.name = 'Protein.Group'
        d = directions[key]
        ctx.table(df, f'dea_{key}.tsv', f'DE: {key} (positive = {d["up"]})', item=('protein', None),
                  caption=f'All quantified proteins (the feature cut is applied by later '
                          f'steps). {_sign_note(d)}',
                  info=_de_table_info(d, list(cov_frame.columns), p['p_adjust']))
        n_sig[key] = int((df['adj.P.Val.cond'] < 0.05).sum()) if 'adj.P.Val.cond' in df else None
    opt.write_json(ctx.path('contrasts.json'), {
        'keys': list(dea), 'scheme': p['dea_scheme'], 'reference_condition': reference or '',
        'conditions': conditions, 'batches': batches, 'involved': involved,
        'design_terms': list(cov_frame.columns), 'extra_covariates': extra_cols,
        'directions': directions})
    print(f'  {len(dea)} comparison(s)'
          + (': ' + ', '.join(f'{k} ({v} at adj.P < 0.05)' for k, v in n_sig.items())
             if dea else ''))
    ctx.summary = {'comparisons': n_sig, 'design_terms': list(cov_frame.columns),
                   'method': 'limpa dpcDE' if _fit_input(ctx).endswith('.rds') else 'limma',
                   'treat_lfc': p['treat_lfc'] or None}


def step_correct(ctx):
    p = ctx.params
    samples = _samples(ctx)
    pcadf = _qcmat(ctx)
    quant, quant_se = _quant(ctx)
    corrected, corrected_se = quant.copy(), quant_se.copy()
    run_to_runid = samples['RunID'].to_dict()
    removed = []
    if p['method'] == 'de_fit':
        if not ctx.has('de'):
            raise ValueError('coefficients from the DE fit: there is no differential-'
                             'abundance step above (use "Own regression" instead)')
        info = _contrasts(ctx)
        fpath = ctx.inp('de', 'fit_full.tsv')
        if not os.path.exists(fpath):
            print('  no DE fit (fewer than two conditions); nothing to correct')
        else:
            full0 = pd.read_csv(fpath, sep='\t', index_col=0)
            design = pd.read_csv(ctx.inp('de', 'design_terms.csv'), index_col=0)
            for term in info.get('design_terms', []):
                if f'Coef.{term}' not in full0.columns:
                    continue
                vec = (design[term].rename(index=run_to_runid).reindex(quant.index)
                       .fillna(0.0))
                corrected = limma_covariate_correct(corrected, full0, vec, f'Coef.{term}')
                if f'SE.{term}' in full0.columns:
                    corrected_se = propagate_batch_correction_se(
                        corrected_se, full0[f'SE.{term}'], vec)
                removed.append(term)
    else:
        terms = set(p['terms'])
        cov, _, _ = _covariate_frame(ctx, samples, pcadf, missingness='missingness' in terms,
                                     batch='batch' in terms, covariates='covariates' in terms)
        remove = list(cov.columns)
        if remove:
            conds = sorted(samples['Condition'].unique())
            design = cov.copy()
            for c in conds[1:]:
                design[f'cond:{c}'] = (samples['Condition'].reindex(design.index) == c
                                       ).astype(float)
            design.index = [run_to_runid[r] for r in design.index]
            corrected, coef, coef_se = regress_covariates(quant, design, remove)
            for term in remove:
                corrected_se = propagate_batch_correction_se(corrected_se, coef_se[term],
                                                             design[term])
            removed = remove
    corrected.to_parquet(ctx.path('corrected.parquet'))
    corrected_se.to_parquet(ctx.path('corrected_se.parquet'))
    print(f'  removed: {", ".join(removed) or "nothing"}')
    ctx.summary = {'method': p['method'], 'removed': removed}


# ---------------------------------------------------------------------------
# Steps: downstream analyses
# ---------------------------------------------------------------------------

_KEGG_ORG = {'hsapiens': 'hsa', 'mmusculus': 'mmu', 'rnorvegicus': 'rno', 'drerio': 'dre',
             'dmelanogaster': 'dme', 'celegans': 'cel'}
_REACTOME_ORG = {'hsapiens': 'human', 'mmusculus': 'mouse', 'rnorvegicus': 'rat',
                 'drerio': 'zebrafish', 'dmelanogaster': 'fly', 'celegans': 'celegans'}


def _run_enrich_r(ctx, mode, df, prefix, universe=None, p=None):
    p = p or ctx.params
    work = ctx.subdir('work')
    inp = os.path.join(work, f'{prefix}_input.csv')
    df.to_csv(inp, index=False)
    uni = ''
    if universe is not None:
        uni = os.path.join(work, 'universe.csv')
        pd.DataFrame({'gene': list(universe)}).to_csv(uni, index=False)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'enrich.r')
    cmd = [ctx.rscript, script, mode, p['database'], inp, os.path.join(work, prefix),
           _ORGDB_MAP.get(p['go_organism'], 'org.Hs.eg.db'), p['go_ontology'], 'BH',
           str(p['qval_cutoff']), uni, '1' if p['simplify'] else '0',
           _KEGG_ORG[p['go_organism']], _REACTOME_ORG[p['go_organism']]]
    import subprocess
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr)
        err = r.stderr[r.stderr.rfind('Error'):] if 'Error' in r.stderr else r.stderr
        err = ' '.join(err.replace('Execution halted', '').split())
        raise RuntimeError(f'enrich.r failed (exit {r.returncode}): {err[-400:]}')
    rd = lambda f: (pd.read_csv(f) if os.path.exists(f) and os.path.getsize(f) > 3  # noqa: E731
                    else pd.DataFrame())
    if mode == 'ora':
        return (rd(os.path.join(work, f'{prefix}_up.csv')),
                rd(os.path.join(work, f'{prefix}_down.csv')))
    return rd(os.path.join(work, f'{prefix}_gsea.csv'))


def _ora_info(p):
    if p.get('go_method') == 'gprofiler':
        return ('Over-representation analysis by g:Profiler: is a term more common among the '
                'selected proteins than expected?\n'
                'p_value: g:SCS-adjusted p; term_size: proteins annotated with the term; '
                'intersection_size: selected proteins with the term; precision / recall: '
                'intersection over the query / over the term.')
    return ('Over-representation analysis: is a term more common among the selected '
            'proteins than among all quantified proteins (the universe)?\n'
            'GeneRatio: selected proteins annotated with the term / selected proteins with any '
            'annotation. BgRatio: the same for the universe. Count: selected proteins with the '
            'term.\n'
            'pvalue: hypergeometric test; p.adjust: Benjamini-Hochberg across terms; qvalue: '
            'Storey q-value. geneID: the selected proteins with the term.')


def _gsea_info(d, p):
    rank = ('the moderated t statistic' if p.get('rank_by') == 't'
            else 'sign(fold change) × -log10 p')
    return (f'Gene-set enrichment: proteins are ranked by {rank}, from {d["up"]} at the top '
            f'to {d["down"]} at the bottom.\n'
            'enrichmentScore: running-sum statistic of the set along the ranking; NES: that '
            'score normalised for set size (> 0: set concentrated at the top, < 0: at the '
            'bottom). setSize: proteins in the set.\n'
            'pvalue: permutation p; p.adjust: Benjamini-Hochberg across sets. '
            'core_enrichment: the leading-edge proteins that drive the score.')


def _genemap(ctx, key, ldf, prefix, up=(), down=()):
    """genemap_<key>.tsv: the proteins enrich.r mapped, with the gene symbol
    the result tables name them by and their fold change, for drawing terms
    with their proteins (enrich.r's <prefix>_map.csv; nothing without it)."""
    f = os.path.join(ctx.dir, 'work', f'{prefix}_map.csv')
    if not os.path.exists(f) or os.path.getsize(f) < 4:
        return
    m = pd.read_csv(f, dtype=str).dropna(subset=['symbol'])
    m = m[m['gene'].isin(ldf.index)].drop_duplicates('gene')
    if m.empty:
        return
    t = ldf.loc[m['gene']]
    side = pd.Series('', index=t.index)
    side[side.index.isin(up)] = 'up'
    side[side.index.isin(down)] = 'down'
    out = pd.DataFrame({'Protein.Group': m['gene'].values, 'symbol': m['symbol'].values,
                        'log2FC': (t['Coef.cond'] / np.log(2)).values,
                        'P.value': t['P.value.cond'].values,
                        'adj.P.Val': t['adj.P.Val.cond'].values if 'adj.P.Val.cond' in t
                        else np.nan,
                        'list': side.values})
    ctx.table(out, f'genemap_{key}.tsv', f'Proteins and gene symbols: {key}', index=False,
              caption='The proteins of the enrichment with the gene symbol the term tables '
                      'list them by.',
              info='symbol: the gene symbol the term tables name the protein by. log2FC, '
                   'P.value, adj.P.Val: from the differential-abundance table. list: the '
                   'over-representation list the protein is in (up / down; blank: neither, '
                   'or GSEA).',
              item=('protein', 'Protein.Group'))


def _enrich_detected(ctx, ids):
    """The Enrichment step's 'detected' analysis: the detected protein groups
    against the organism's whole proteome (clusterProfiler with no universe:
    every gene the OrgDb annotates; g:Profiler: its annotated genome)."""
    p = ctx.params
    ids = list(ids)
    if p['go_method'] == 'gprofiler':
        if p['database'] != 'GO':
            raise ValueError('g:Profiler runs GO only here; use clusterProfiler '
                             f'for {p["database"]}')
        import scanpy as sc
        res = sc.queries.enrich(ids, org=p['go_organism'],
                                gprofiler_kwargs={'user_threshold': float(p['qval_cutoff'])})
    else:
        res, _ = _run_enrich_r(ctx, 'ora', pd.DataFrame({'gene': _enrich_ids(ids),
                                                          'direction': 'up'}), 'detected')
    if not res.empty:
        ctx.table(res, 'enrich_detected.tsv',
                  f'{p["database"]}: detected proteins vs the proteome', index=False,
                  caption=f'Terms over-represented among the {len(ids)} detected protein '
                          f'groups, against every annotated gene of {p["go_organism"]}.',
                  info=_ora_info(p).replace('all quantified proteins (the universe)',
                                            'the whole proteome (every annotated gene)')
                  .replace('BgRatio: the same for the universe',
                           'BgRatio: the same for the proteome'))
    print(f'  {len(ids)} detected protein groups -> {len(res)} terms against the proteome')
    return {'proteins': int(len(ids)), 'terms': int(len(res))}


def step_enrich(ctx):
    p = ctx.params
    universe = list(_qcmat(ctx).columns)
    kept = _kept_proteins(ctx, universe)
    if p['analysis'] == 'sets':
        out, uni = _set_enrichment(ctx, p['set_lists'], p['set_background'], p['set_universe'],
                                   p['set_per'], p['go_organism'],
                                   dict(p, go_method='clusterprofiler'))
        shutil.rmtree(os.path.join(ctx.dir, 'work'), ignore_errors=True)
        ctx.summary = {'analysis': 'sets', 'database': p['database'], 'lists': out,
                       'background': uni, 'comparisons': {}}
        return
    if p['go_organism'] == 'auto':
        raise ValueError('organism "auto" is for protein sets only; choose the organism')
    if p['analysis'] == 'detected':
        res = _enrich_detected(ctx, kept)
        shutil.rmtree(os.path.join(ctx.dir, 'work'), ignore_errors=True)
        ctx.summary = {'analysis': 'detected', 'database': p['database'], 'detected': res,
                       'comparisons': {}}
        return
    if not ctx.has('de'):
        raise ValueError('up / down lists and GSEA need a differential-abundance step above; '
                         'choose "Detected proteins vs the whole proteome" to run without one')
    dirs = _directions(ctx)
    out = {}
    for key, ldf in _dea_tables(ctx, kept).items():
        if 'Coef.cond' not in ldf.columns:
            continue
        d = dirs.get(key) or _direction(key)
        try:
            if p['analysis'] == 'gsea':
                if p['rank_by'] == 't' and 't.cond' in ldf:
                    score = ldf['t.cond']
                else:
                    score = np.sign(ldf['Coef.cond']) * -np.log10(
                        ldf['P.value.cond'].clip(lower=1e-300))
                res = _run_enrich_r(ctx, 'gsea',
                                    pd.DataFrame({'gene': ldf.index, 'score': score.values}),
                                    f'gsea_{key}')
                _genemap(ctx, key, ldf, f'gsea_{key}')
                if not res.empty:
                    ctx.table(res, f'gsea_{key}.tsv', f'GSEA {p["database"]}: {key}', index=False,
                              caption=f'NES > 0: the set is enriched among proteins {d["up"]}; '
                                      f'NES < 0: among proteins {d["down"]}.',
                              info=_gsea_info(d, p))
                out[key] = {'sets': int(len(res))}
                print(f'  {key}: {len(res)} enriched sets')
                continue
            log2fc = ldf['Coef.cond'] / np.log(2)
            sig = ldf['P.value.cond'] < p['pval_thresh']
            up = ldf.index[(log2fc > p['fc_min']) & (log2fc < p['fc_max']) & sig]
            down = ldf.index[(log2fc < -p['fc_min']) & (log2fc > -p['fc_max']) & sig]
            if p['go_method'] == 'gprofiler':
                if p['database'] != 'GO':
                    raise ValueError('g:Profiler runs GO only here; use clusterProfiler '
                                     f'for {p["database"]}')
                eu, ed = go_enrichment(ldf, conditions_col='Coef.cond', pval_col='P.value.cond',
                                       fc_range=(p['fc_min'], p['fc_max']),
                                       pval_thresh=p['pval_thresh'], organism=p['go_organism'])
            elif not len(up) and not len(down):
                eu = ed = pd.DataFrame()
            else:
                genes = pd.DataFrame({'gene': list(up) + list(down),
                                      'direction': ['up'] * len(up) + ['down'] * len(down)})
                eu, ed = _run_enrich_r(ctx, 'ora', genes, f'ora_{key}', universe=universe)
                _genemap(ctx, key, ldf, f'ora_{key}', up, down)
        except Exception as exc:
            print(f'  {key} failed: {exc}')
            out[key] = 'failed'
            continue
        for side, df in (('up', eu), ('down', ed)):
            if not df.empty:
                ctx.table(df, f'enrich_{key}_{side}.tsv',
                          f'{p["database"]} {side}: {key}, {d[side]}', index=False,
                          caption=f'Terms over-represented among the proteins {d[side]} '
                                  f'(log2 FC {">" if side == "up" else "<"} '
                                  f'{"" if side == "up" else "-"}{p["fc_min"]:g}, p < '
                                  f'{p["pval_thresh"]:g}).',
                          info=_ora_info(p))
        out[key] = {'up': int(len(eu)), 'down': int(len(ed)), 'genes_up': int(len(up)),
                    'genes_down': int(len(down))}
        print(f'  {key}: {len(up)} up / {len(down)} down proteins -> '
              f'{len(eu)} / {len(ed)} terms')
    shutil.rmtree(os.path.join(ctx.dir, 'work'), ignore_errors=True)
    if not out:
        print('  no DE comparisons; nothing to enrich')
    ctx.summary = {'analysis': p['analysis'], 'database': p['database'], 'comparisons': out}


_SPECIES_ORGANISM = {'HUMAN': 'hsapiens', 'MOUSE': 'mmusculus', 'RAT': 'rnorvegicus',
                     'DANRE': 'drerio', 'DROME': 'dmelanogaster', 'CAEEL': 'celegans'}


def _run_groups(ctx, per, kept_only=True):
    """{group label: [runs]} for per = run / condition / batch / source (from
    the runs table above), or None for 'none' / 'all'."""
    if per in ('none', 'all'):
        return None
    if not ctx.has('runs'):
        raise ValueError(f'one list per {per} needs the Samples step above')
    r = _runs(ctx)
    if kept_only and 'kept' in r:
        r = r[r['kept'].astype(bool)]
    if per == 'run':
        return {str(x): [str(x)] for x in r.index}
    if per not in r:
        raise ValueError(f'the runs table has no {per} column')
    col = r[per].fillna('').astype(str).replace('', 'unknown')
    return {g: list(map(str, idx)) for g, idx in col.groupby(col).groups.items()}


def _enrich_ids(groups):
    """Identifiers for enrich.r: each group's accessions without a source prefix."""
    return [';'.join(strip_source(a) for a in str(g).split(';') if a) for g in groups]


_ORGANISM_CODES = {}
for _c, _o in _SPECIES_ORGANISM.items():
    _ORGANISM_CODES.setdefault(_o, set()).add(_c)


def _set_enrichment(ctx, lists_, background, universe_set, per, organism, rp):
    """Over-representation of protein sets: one list per set (and per group
    of runs with *per*), each against *background*: 'identified' (every
    identified group of the list's organism), 'set' (the set *universe_set*)
    or 'proteome' (every annotated gene of the organism). Writes
    enrich_<list>.tsv and set_enrich.json; returns (summary of the lists,
    background size or 'proteome')."""
    if not lists_:
        raise ValueError('give the protein sets to test')
    t = _psets(ctx)
    gr = pd.read_parquet(ctx.inp('psets', 'group_runs.parquet'))
    proteome = background == 'proteome'
    if background == 'set':
        if not universe_set.strip():
            raise ValueError('name the background set')
        universe = _set_members(ctx, [universe_set])
    else:
        universe = set(gr['Protein.Group'].astype(str))
    groups = _run_groups(ctx, per)
    lists = {}
    for name in lists_:
        members = _set_members(ctx, [name]) & universe
        if groups is None:
            lists[name] = members
            continue
        for g, rs in groups.items():
            seen = set(gr.loc[gr['Run'].isin(rs), 'Protein.Group'].astype(str))
            lists[f'{name} {g}'] = members & seen
    codes_of = t['organism'].astype(str).str.upper().str.split('+') if 'organism' in t else None
    out, files = {}, {}
    for label, members in lists.items():
        org = organism
        if org == 'auto':
            codes = t.loc[t.index.isin(members), 'organism'].value_counts()
            org = next((_SPECIES_ORGANISM[c] for c in codes.index if c in _SPECIES_ORGANISM), None)
            if org is None:
                print(f'  {label}: no known organism ({", ".join(codes.index[:3])}); skipped')
                out[label] = 'no organism'
                continue
        if not members:
            print(f'  {label}: empty')
            out[label] = {'proteins': 0, 'terms': 0}
            continue
        # The identified background of the list's organism only: other
        # organisms' groups (e.g. human in a fly sample) are not its genes.
        uni = universe
        if background == 'identified' and codes_of is not None and org in _ORGANISM_CODES:
            mine = set(t.index[codes_of.apply(lambda c: bool(set(c) & _ORGANISM_CODES[org]))])
            if universe & mine:
                uni = (universe & mine) | members
        safe = re.sub(r'[^A-Za-z0-9_.+-]+', '_', label)
        try:
            res, _ = _run_enrich_r(ctx, 'ora',
                                   pd.DataFrame({'gene': _enrich_ids(sorted(members)),
                                                 'direction': 'up'}),
                                   f'set_{safe}',
                                   universe=None if proteome else _enrich_ids(sorted(uni)),
                                   p=dict(rp, go_organism=org))
        except Exception as exc:
            msg = ' '.join(str(exc).split())[-300:]
            print(f'  {label} failed: {msg}')
            out[label] = f'failed: {msg}'
            continue
        if not res.empty:
            name = f'enrich_{safe}.tsv'
            against = ('the whole proteome (every annotated gene)' if proteome else
                       f'{universe_set} ({len(uni)})' if background == 'set' else
                       f'every protein group identified of {org} ({len(uni)})')
            ctx.table(res, name, f'{rp["database"]}: {label}', index=False,
                      caption=f'Terms over-represented among the {len(members)} protein groups '
                              f'of {label}, against {against}; {org}.',
                      info=_ora_info(rp))
            files[label] = name
        out[label] = {'proteins': int(len(members)), 'terms': int(len(res)), 'organism': org,
                      'background': 'proteome' if proteome else int(len(uni))}
        print(f'  {label}: {len(members)} protein groups vs {out[label]["background"]} '
              f'-> {len(res)} terms ({org})')
    opt.write_json(ctx.path('set_enrich.json'), {'lists': list(lists), 'files': files})
    return out, 'proteome' if proteome else int(len(universe))


def step_set_enrich(ctx):
    p = ctx.params
    bg = ('proteome' if p.get('background') == 'proteome'
          else 'set' if p['universe'].strip() else 'identified')
    out, uni = _set_enrichment(ctx, p['lists'], bg, p['universe'], p['per'], p['go_organism'],
                               dict(p, go_method='clusterprofiler'))
    shutil.rmtree(os.path.join(ctx.dir, 'work'), ignore_errors=True)
    ctx.summary = {'lists': out, 'universe': uni}


def _columns_of(ctx, per, kept_only):
    """[(column label, runs)] for the set plots: runs (identified ones, kept
    when there is a runs table) or groups of them."""
    gr_runs = sorted(pd.read_parquet(ctx.inp('psets', 'group_runs.parquet'),
                                     columns=['Run'])['Run'].astype(str).unique())
    if ctx.has('runs'):
        groups = _run_groups(ctx, per if per != 'all' else 'none', kept_only)
        if per == 'all':
            r = _runs(ctx)
            rs = [x for x in r.index if not kept_only or bool(r.loc[x].get('kept', True))]
            return [('all', list(map(str, rs)))]
        return [(g, [x for x in rs if x in set(gr_runs)]) for g, rs in groups.items()]
    if per not in ('run', 'all'):
        raise ValueError(f'columns per {per} need the Samples step above')
    return [('all', gr_runs)] if per == 'all' else [(x, [x]) for x in gr_runs]


def plot_step_set_heatmap(ctx):
    p = ctx.params
    if not p['sets']:
        raise ValueError('give the protein sets to show')
    t = _psets(ctx)
    members = _set_members(ctx, p['sets'])
    gr = pd.read_parquet(ctx.inp('psets', 'group_runs.parquet'))
    gr = gr[gr['Protein.Group'].astype(str).isin(members)]
    cols = _columns_of(ctx, p['per'], p['kept_only'])
    qty, prec = {}, {}
    for label, rs in cols:
        sub = gr[gr['Run'].isin(rs)]
        g = sub.groupby('Protein.Group')
        if 'log_maxlfq' in sub:
            qty[label] = g['log_maxlfq'].mean() / np.log(2)
        prec[label] = g['n_precursors'].sum() if p['per'] == 'run' else \
            sub.groupby('Protein.Group')['n_precursors'].max()
    labels = [c for c, _ in cols]
    Q = pd.DataFrame(qty).reindex(columns=labels) if qty else pd.DataFrame(columns=labels)
    P = pd.DataFrame(prec).reindex(columns=labels).fillna(0).astype(int)
    rows = sorted(members & set(P.index))
    Q, P = Q.reindex(rows), P.reindex(rows)
    meta = t.reindex(rows)
    wide = pd.DataFrame(index=pd.Index(rows, name='Protein.Group'))
    for c in ('Protein.Names', 'Genes', 'organism', 'source', 'sets'):
        if c in meta:
            wide[c] = meta[c]
    for c in [c for c in meta.columns if ' vs ' in c]:
        wide[c] = meta[c]
    wide['n_columns'] = (P > 0).sum(axis=1)
    wide['mean_log2_maxlfq'] = Q.mean(axis=1)
    for c in labels:
        wide[f'log2 MaxLFQ {c}'] = Q[c] if c in Q else np.nan
        wide[f'precursors {c}'] = P[c]
    if p['order'] == 'name':
        order = sorted(rows)
    elif p['order'] == 'presence':
        order = wide.sort_values(['n_columns', 'mean_log2_maxlfq'], ascending=False).index
    else:
        order = wide.sort_values('mean_log2_maxlfq', ascending=False).index
    wide = wide.loc[order]
    ctx.table(wide, 'set_quantities.csv', f'Protein groups of {", ".join(p["sets"])}',
              item=('protein', None),
              info='Per column (a run, or a group of runs: the mean over the runs identifying '
                   'the protein group): log2 PG.MaxLFQ and the precursors identified (summed '
                   'over runs for a run column, the most in any run for a group). n_columns: '
                   'columns identifying it. "A vs B" columns: its shared-precursor category '
                   '(Protein sets step).')
    shown = list(order[:p['top_n']] if p['top_n'] else order)
    if not shown:
        print('  no protein groups to show')
        return

    def make():
        H = Q.reindex(index=shown, columns=labels)
        lab_col = {'genes': 'Genes', 'names': 'Protein.Names'}.get(p['label'])
        ylab = [(str(meta.loc[g, lab_col]) if lab_col and str(meta.loc[g, lab_col]) not in
                 ('', 'nan') else g) for g in shown]
        fig, ax = plt.subplots(figsize=(max(5, 0.35 * len(labels) + 3),
                                        max(3, 0.16 * len(shown) + 1.5)))
        im = ax.imshow(H.to_numpy(float), aspect='auto', cmap='Blues', interpolation='nearest')
        ax.set_facecolor('white')
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(shown)), ylab, fontsize=6 if len(shown) > 40 else 8)
        ax.grid(False)
        hits.tag_grid(ax, im, rows=('protein', shown),
                      cols=('run', labels) if p['per'] == 'run' else None)
        fig.colorbar(im, ax=ax, label='log2 PG.MaxLFQ', shrink=0.6)
        ax.set_title(f'{", ".join(p["sets"])}: {len(shown)} of {len(order)} protein groups',
                     fontsize=10)
        fig.tight_layout()
        return fig
    ctx.plot(make, 'set_heatmap.png', 'Protein set quantities',
             caption='White: not identified in that column.',
             info='log2 PG.MaxLFQ per protein group (rows) and run or group of runs (columns); '
                  'the full table is set_quantities.csv.')


def plot_step_set_summary(ctx):
    p = ctx.params
    t = _psets(ctx)
    gr = pd.read_parquet(ctx.inp('psets', 'group_runs.parquet'))
    sizes = pd.read_csv(ctx.inp('psets', 'set_sizes.csv'), keep_default_na=False)
    cat, cats, what = _stack_of(ctx, t, sizes, p['compare'] or '')
    if ' vs ' not in what:
        why = 'no shared-precursor comparison in the Protein sets step (one organism?)'
        print(f'  Precursors per protein group skipped: {why}')
        ctx.skipped.append({'file': 'precursors_per_group.png',
                            'title': 'Precursors per protein group', 'reason': why})
        return
    cat = cat.dropna()
    gr = gr[gr['Protein.Group'].isin(cat.index)]
    per = p['per']
    if per not in ('run', 'all') and not ctx.has('runs'):
        # Attached to the Protein sets step (above Samples): all runs together.
        print(f'  rows per {per} need the Samples step above; all runs together')
        per = 'all'
    rows = []
    for label, rs in _columns_of(ctx, per, p['kept_only']):
        sub = gr[gr['Run'].isin(rs)]
        n = sub.groupby('Protein.Group')['n_precursors'].max()
        for c in cats:
            v = n[n.index.map(cat) == c].to_numpy(float)
            v = v[v > 0]
            rows.append({'group': label, 'category': c, 'protein_groups': int(len(v)),
                         'geomean_precursors': float(np.exp(np.log(v).mean())) if len(v) else
                         np.nan, 'median_precursors': float(np.median(v)) if len(v) else np.nan})
    tab = pd.DataFrame(rows)
    ctx.table(tab, 'precursors_per_group.csv', 'Precursors per protein group', index=False,
              info='Per group of runs and category: protein groups identified, and the '
                   'geometric mean / median of their precursors (the most in any run of the '
                   'group).')
    cats = [c for c in cats if tab.loc[tab['category'] == c, 'protein_groups'].sum()]

    def make():
        M = tab.pivot(index='group', columns='category', values='geomean_precursors')
        M = M.reindex(columns=cats)
        fig, ax = plt.subplots(figsize=(1.3 * len(cats) + 3, 0.4 * len(M) + 1.6))
        im = ax.imshow(M.to_numpy(float), aspect='auto', cmap='YlOrRd')
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.iat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8)
        ax.set_xticks(range(len(cats)), cats)
        ax.set_yticks(range(len(M)), M.index, fontsize=8)
        ax.grid(False)
        fig.colorbar(im, ax=ax, label='geometric mean', shrink=0.7)
        ax.set_title(f'{what.split(":")[0]}: precursors per protein group', fontsize=10)
        fig.tight_layout()
        return fig
    ctx.plot(make, 'precursors_per_group.png', 'Precursors per protein group',
             info='Geometric mean of the precursors identified per protein group, by '
                  'shared-precursor category (columns) and group of runs (rows).')


def _set_enrich_art(ctx):
    """The artifact holding protein-set enrichment: the old Set enrichment
    step's, or an Enrichment step's on protein sets."""
    if ctx.has('set_enrich'):
        return 'set_enrich'
    if ctx.has('enrich') and (ctx.rec('enrich').get('summary') or {}).get('analysis') == 'sets':
        return 'enrich'
    raise ValueError('needs an Enrichment step on protein sets above')


def plot_step_set_enrich(ctx):
    p = ctx.params
    art = _set_enrich_art(ctx)
    info = opt.read_json(ctx.inp(art, 'set_enrich.json'), {}) or {}
    terms = {}
    for label in info.get('lists', []):
        f = info.get('files', {}).get(label)
        terms[label] = (pd.read_csv(ctx.inp(art, f), sep='\t') if f
                        else pd.DataFrame(columns=['ID', 'Description', 'p.adjust']))
    labels = [k for k in terms]
    if not labels:
        raise ValueError('no lists in the Set enrichment step')
    ids = {k: set(v['ID']) if 'ID' in v else set() for k, v in terms.items()}
    n = len(labels)
    M = np.array([[len(ids[a] & ids[b]) / len(ids[a]) if ids[a] else 0 for b in labels]
                  for a in labels])
    ctx.table(pd.DataFrame(M, index=labels, columns=labels), 'term_overlap.csv',
              'Shared terms between lists',
              info='Row, column: the fraction of the row list\'s terms also significant for '
                   'the column list.')

    def make_overlap():
        fig, ax = plt.subplots(figsize=(0.9 * n + 3, 0.8 * n + 1.8))
        im = ax.imshow(M, vmin=0, vmax=1, cmap='Blues')
        for i in range(n):
            for j in range(n):
                ax.text(j, i, str(len(ids[labels[i]] & ids[labels[j]])), ha='center',
                        va='center', fontsize=8, color='white' if M[i, j] > 0.55 else 'black')
        ax.set_xticks(range(n), labels, rotation=45, ha='right', fontsize=8)
        ax.set_yticks(range(n), [f'{k} ({len(ids[k])})' for k in labels], fontsize=8)
        ax.grid(False)
        fig.colorbar(im, ax=ax, label='fraction of row terms in column', shrink=0.7)
        ax.set_title('Shared significant terms (cells: count)', fontsize=10)
        fig.tight_layout()
        return fig
    ctx.plot(make_overlap, 'term_overlap.png', 'Shared terms between lists',
             info='Cell (row, column): the fraction of the row list\'s significant terms that '
                  'are also significant for the column list; the number is the count.')

    def make_top():
        rows = []
        for k in labels:
            d = terms[k]
            if d.empty or 'p.adjust' not in d:
                continue
            for _, r in d.nsmallest(p['top_n'], 'p.adjust').iterrows():
                rows.append((k, str(r.get('Description', r.get('ID'))), float(r['p.adjust'])))
        if not rows:
            raise ValueError('no significant terms')
        fig, ax = plt.subplots(figsize=(9, 0.25 * len(rows) + 1.5))
        y = np.arange(len(rows))
        ax.barh(y, [-np.log10(max(v, 1e-300)) for _, _, v in rows],
                color=[plt.get_cmap('tab10')(labels.index(k) % 10) for k, _, _ in rows])
        ax.set_yticks(y, [f'{d[:60]}  [{k}]' for k, d, _ in rows], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel('-log10 adjusted p')
        ax.grid(axis='y', visible=False)
        fig.tight_layout()
        return fig
    ctx.plot(make_top, 'top_terms.png', 'Top terms per list',
             info=f'The {p["top_n"]} most significant terms of each list.')


def step_cluster_profiles(ctx):
    p = ctx.params
    samples = _samples(ctx)
    mat, _, label = _best_matrix(ctx)
    kept = _kept_proteins(ctx, mat.columns)
    tables = _dea_tables(ctx, kept)
    sig = set()
    for df in tables.values():
        if 'adj.P.Val.cond' in df:
            sig |= set(df.index[df['adj.P.Val.cond'] < p['adj_p']])
    sig = [x for x in mat.columns if x in sig]
    if len(sig) < p['k']:
        raise ValueError(f'only {len(sig)} proteins at adj. p < {p["adj_p"]}; fewer than '
                         f'{p["k"]} clusters')
    cond = samples.set_index('RunID')['Condition'].reindex(mat.index)
    order = p['conditions'] or sorted(cond.dropna().unique())
    means = mat[sig].groupby(cond).mean().reindex(order).T
    z = means.sub(means.mean(axis=1), axis=0).div(means.std(axis=1).replace(0, np.nan), axis=0)
    z = z.fillna(0)
    if p['method'] == 'kmeans':
        from sklearn.cluster import KMeans
        lab = KMeans(n_clusters=p['k'], n_init=10, random_state=0).fit_predict(z.to_numpy()) + 1
    else:
        from scipy.cluster.hierarchy import linkage, fcluster
        lab = fcluster(linkage(z.to_numpy(), 'ward'), p['k'], criterion='maxclust')
    clusters = pd.Series(lab, index=z.index, name='cluster')
    table = z.join(clusters)
    table.index.name = 'Protein.Group'
    ctx.table(table, 'clusters.csv', 'Proteins, z-scored condition means and clusters',
              item=('protein', None))
    ctx.plot(lambda: plot_cluster_profiles(z, clusters, order), 'cluster_profiles.png',
             'Cluster profiles',
             info=f'Proteins significant (adj. p < {p["adj_p"]}) in any comparison, clustered '
                  f'by their condition profile ({p["method"]}, k = {p["k"]}).\n'
                  f'x: condition. y: the protein\'s mean abundance in each condition ({label} '
                  'matrix) as a z-score across conditions: 0 is the protein\'s mean over the '
                  'conditions, ±1 one standard deviation. Grey: single proteins; coloured: '
                  'the cluster mean.')
    ctx.summary = {'proteins': len(sig), 'matrix': label,
                   'sizes': {str(k): int(v) for k, v in clusters.value_counts().sort_index().items()}}


# ---------------------------------------------------------------------------
# Steps: RNA
# ---------------------------------------------------------------------------

def _protein_conditions(samples):
    """Condition of each protein sample (RunID) as RNA conditions are matched
    to it: the biological condition (without the channel) below a split."""
    s = samples.set_index(samples['RunID'].astype(str))
    if 'BioCondition' in s and s['BioCondition'].notna().any():
        return s['BioCondition'].astype(str)
    return s['Condition'].astype(str)


def _rna(ctx):
    """(log2 genes x samples, RNA samples table, protein -> gene map)."""
    log = _read_parquet(ctx.inp('rna', 'rna_log.parquet'))
    st = pd.read_csv(ctx.inp('rna', 'rna_samples.csv'), dtype=str, keep_default_na=False)
    gmap = pd.read_csv(ctx.inp('rna', 'protein_symbols.csv'), index_col=0, dtype=str)
    return log, st, gmap


def step_rna_load(ctx):
    p = ctx.params
    raw, info = rna.read_table(p['rna_path'], p['gene_column'])
    samples = _samples(ctx)
    runs = set(samples['Run'].astype(str))
    rows = p['rna_samples']
    if rows is None:
        rows = [{'sample': c, 'include': True, 'condition': '', 'run': c if c in runs else ''}
                for c in raw.columns]
    absent = [r['sample'] for r in rows if r['include'] and r['sample'] not in raw.columns]
    if absent:
        raise ValueError(f'{len(absent)} sample(s) of the RNA samples table are not numeric '
                         f'columns of the table: {", ".join(absent[:6])}')
    use = [r for r in rows if r['include']]
    log, counts = rna.log_expression(raw[[r['sample'] for r in use]], p['rna_values'],
                                     p['min_counts'], p['min_samples'])
    # The protein sample of each RNA sample: by run name (per channel: a
    # run+channel sample name, or a run with one channel left).
    by_run = dict(zip(samples['Run'].astype(str), samples['RunID'].astype(str)))
    by_ms = (samples.groupby(samples['MS.Run'].astype(str))['RunID'].agg(list).to_dict()
             if 'MS.Run' in samples else {})
    pcond = _protein_conditions(samples)
    table, unresolved = [], []
    for r in use:
        rid = by_run.get(r['run'], '')
        if r['run'] and not rid:
            ids = by_ms.get(r['run'], [])
            rid = str(ids[0]) if len(ids) == 1 else ''
            if not rid:
                unresolved.append(r['run'])
        table.append({'sample': r['sample'], 'condition': r['condition'], 'run': r['run'],
                      'RunID': rid, 'protein_condition': pcond.get(rid, '') if rid else ''})
    st = pd.DataFrame(table)
    if unresolved:
        print(f'  Warning: {len(unresolved)} matched run(s) are not among the protein samples '
              f'here (dropped by a run filter, or misnamed): {", ".join(unresolved[:6])}')
    quant, _ = _quant(ctx)
    gmap, source = rna.protein_gene_map(ctx.inp('quant', 'protein_genes.csv'), quant.columns,
                                        fallback=_map_uniprot_to_symbols)
    log.index.name = 'gene'
    log.to_parquet(ctx.path('rna_log.parquet'))
    if counts is not None:
        counts.index.name = 'gene'
        counts.to_parquet(ctx.path('rna_counts.parquet'))
    ctx.table(st, 'rna_samples.csv', 'RNA samples', index=False,
              caption='RunID: the matched protein sample; protein_condition: its condition.')
    ctx.table(gmap, 'protein_symbols.csv', 'Protein groups and their genes',
              caption=f'Symbols from {source}; key: upper-cased symbol, used to join with RNA.')
    rconds = sorted({c for c in st['condition'] if c})
    pconds = sorted(set(pcond) - {'unknown'})
    shared_c = sorted(set(rconds) & set(pconds))
    shared_g = len(set(rna.gene_key(log.index)) & set(gmap['key'].dropna()))
    n_cond = {str(k): int(v) for k, v in
              st[st['condition'] != ''].groupby('condition').size().items()}
    cond = st.set_index('sample')['condition']
    ctx.plot(lambda: rna.plot_rna_pca(log, cond), 'rna_pca.png', 'RNA PCA',
             caption='log2 expression, the 2000 most variable genes.')
    print(f'  {log.shape[0]} genes x {log.shape[1]} samples ({p["rna_values"]}; symbols from '
          f'column {info["symbol_column"]!r}); {shared_g} genes also among the proteins '
          f'({int(gmap["key"].notna().sum())}/{len(gmap)} protein groups named, {source})')
    print(f'  RNA conditions: {", ".join(f"{k} ({v})" for k, v in n_cond.items()) or "none"}; '
          f'shared with the proteins: {", ".join(shared_c) or "none"}; '
          f'{int((st["RunID"] != "").sum())} sample(s) matched to a protein run')
    ctx.summary = {'genes': int(log.shape[0]), 'samples': int(log.shape[1]),
                   'values': p['rna_values'], 'symbol_column': info['symbol_column'],
                   'conditions': n_cond, 'protein_conditions': pconds,
                   'shared_conditions': shared_c, 'shared_genes': shared_g,
                   'matched_samples': int((st['RunID'] != '').sum()),
                   'unresolved_runs': unresolved, 'protein_symbols': source}


def step_rna_corr(ctx):
    p = ctx.params
    m = p['method']
    log, st, gmap = _rna(ctx)
    mat, _, label = _best_matrix(ctx)
    kept = _kept_proteins(ctx, mat.columns).intersection(mat.columns)
    prot, best = rna.protein_by_gene(mat[kept], gmap)
    rk = rna.by_key(log)
    common = prot.columns.intersection(rk.index)
    print(f'  {len(common)} genes in both ({prot.shape[1]} protein genes, {rk.shape[0]} RNA '
          f'genes); protein matrix: {label}')
    if len(common) < 10:
        raise ValueError(f'only {len(common)} genes in both: are the RNA rows gene symbols, and '
                         'does the report name genes (Genes column)?')
    prot, rk = prot[common], rk.loc[common]
    genes = pd.DataFrame({'protein_group': best.reindex(common)}, index=common)
    summary = {'genes': int(len(common)), 'matrix': label, 'method': m}

    # Mean abundance across all samples.
    ab = rna.mean_abundance(prot, rk)
    genes = genes.join(ab)
    r, _, n = rna.corr(ab['rna_mean'], ab['protein_mean'], m)
    summary['abundance'] = {'r': round(r, 3), 'n': n}
    print(f'  mean abundance: {m} {r:.3f} (n = {n})')
    ctx.plot(lambda: rna.plot_abundance(ab, m, label), 'rna_abundance.png',
             'Mean abundance: protein vs RNA',
             caption='Per gene: mean log2 protein abundance over all protein samples against '
                     'mean log2 RNA expression over all RNA samples.')

    # Condition fold changes against the mean of the other shared conditions.
    samples = _samples(ctx)
    pcond = _protein_conditions(samples).reindex(prot.index)
    rcond = st.set_index('sample')['condition']
    shared = sorted((set(rcond[rcond != '']) & set(pcond.dropna())) - {'unknown'})
    summary['shared_conditions'] = shared
    if len(shared) >= 2:
        pm, rm = rna.condition_means(prot, pcond, rk, rcond, shared)
        pfc, rfc = rna.fc_vs_others(pm), rna.fc_vs_others(rm)
        stats = {}
        for c in shared:
            ra, _, na = rna.corr(rfc[c], pfc[c], m)
            ch = ((rfc[c].abs() >= 1) | (pfc[c].abs() >= 1)).to_numpy()
            rc, _, nc = rna.corr(rfc[c][ch], pfc[c][ch], m)
            stats[c] = {'r_all': ra, 'n_all': na, 'r_changing': rc, 'n_changing': nc}
        stats = pd.DataFrame(stats).T
        stats.index.name = 'condition'
        ctx.table(stats, 'condition_fc_corr.csv', 'Condition fold-change correlation')
        genes = genes.join(pfc.add_prefix('protein_fc_')).join(rfc.add_prefix('rna_fc_'))
        ctx.plot(lambda: rna.plot_condition_fc(pfc, rfc, m), 'rna_condition_fc.png',
                 'Condition fold changes: protein vs RNA',
                 caption='Each shared condition\'s mean minus the mean of the other shared '
                         'conditions\' means (log2), per gene.')
        ctx.plot(lambda: rna.plot_fc_summary(stats, m), 'rna_condition_fc_summary.png',
                 'Condition fold-change correlation',
             info='One pair of bars per shared condition: the correlation over genes between '
                  'the protein and the RNA fold change (that condition against the mean of the '
                  'other shared conditions, log2). Left bar: all genes; right bar: genes with '
                  '|log2 FC| ≥ 1 in either modality.')
        summary['condition_fc'] = {c: round(float(v), 3) for c, v in stats['r_all'].items()}
        print('  condition FC: ' + ', '.join(f'{c} {v:.2f}' for c, v in stats['r_all'].items()))
    else:
        print(f'  condition fold changes: {len(shared)} condition(s) shared '
              f'({", ".join(shared) or "none"}); name the RNA conditions as the protein ones '
              'to compare them')

    # Samples measured for both.
    pairs = [(s, rid) for s, rid in zip(st['sample'], st['RunID'])
             if rid and rid in prot.index and s in rk.columns]
    summary['matched_pairs'] = len(pairs)
    if len(pairs) >= 3:
        obs, null = rna.matched_gene_corr(prot, rk, pairs, m)
        genes['matched_r'] = obs
        cm = rna.pair_matrix(prot, rk, pairs, p['pca_genes'])
        ranks = [int(cm.loc[s].rank(ascending=False, method='min')[rid]) for s, rid in pairs]
        own_best = float(np.mean([x == 1 for x in ranks]))
        ctx.table(cm, 'sample_pair_corr.csv', 'RNA sample x protein sample correlation')
        ctx.plot(lambda: rna.plot_matched_genes(obs, null, m), 'rna_matched_genes.png',
                 'Per-gene correlation across matched samples',
                 caption='Null: the same genes with the RNA samples shuffled among the pairs.')
        ctx.plot(lambda: rna.plot_pair_matrix(cm, pairs, rcond.to_dict()),
                 'rna_sample_pairs.png', 'Sample matching',
                 caption='Correlation across genes (each gene centred within its modality). '
                         'A mislabelled pair shows as a box that is not the best in its row.')
        summary['matched'] = {'median_gene_r': round(float(obs.median()), 3),
                              'own_best_fraction': round(own_best, 3)}
        print(f'  {len(pairs)} matched samples: median per-gene {m} {obs.median():.3f}; '
              f'{own_best:.0%} of RNA samples correlate best with their own protein sample')
    elif pairs:
        print(f'  {len(pairs)} matched sample(s): at least 3 are needed for sample-level '
              'comparisons')

    # Principal components, by their gene loadings.
    try:
        res = rna.pc_alignment(prot, rk, p['n_pcs'], p['pca_genes'])
    except ValueError as exc:
        print(f'  PC alignment skipped: {exc}')
    else:
        ctx.table(res['loadings_corr'], 'pc_loadings_corr.csv', 'PC loading correlation')
        ctx.plot(lambda: rna.plot_pc_alignment(res), 'rna_pc_alignment.png',
                 'Principal components: protein vs RNA',
                 caption='PCA of each modality on the same genes (z-scored within each). Left: '
                         'correlation of gene loadings (signs are arbitrary). Right: cosines of '
                         'the principal angles between the two top-k loading subspaces.')
        summary['pcs'] = {'genes': res['genes'],
                          'cosines': [round(float(x), 3) for x in res['cosines']],
                          'null95': [round(float(x), 3) for x in res['cosines_null95']]}
        print('  PC subspace cosines: ' + ' '.join(f'{x:.2f}' for x in res['cosines'])
              + ' (shuffled 95%: ' + ' '.join(f'{x:.2f}' for x in res['cosines_null95']) + ')')
    genes.index.name = 'gene'
    ctx.table(genes, 'rna_protein_genes.tsv', 'Genes in both',
              caption='log2 values; protein_fc_* / rna_fc_*: condition vs the other shared '
                      'conditions; matched_r: correlation across matched samples.')
    ctx.summary = summary


def step_rna_de(ctx):
    p = ctx.params
    log, st, _ = _rna(ctx)
    cond = st.set_index('sample')['condition']
    cond = cond[cond != '']
    conds = sorted(cond.unique())
    if len(conds) < 2:
        raise ValueError('RNA differential expression needs at least 2 RNA conditions (set '
                         'them in the RNA table step)')
    if len(cond) <= len(conds):
        raise ValueError('one RNA sample per condition: no replicates to estimate variance')
    dropped = []
    if p['dea_scheme'] == 'protein':
        if not ctx.has('de'):
            raise ValueError('comparisons "as the protein differential abundance": there is no '
                             'differential-abundance step above; choose a comparison scheme')
        _, de_params, _ = ctx.provider('de')
        info = _contrasts(ctx)
        weights, dropped = rna.protein_contrasts(info, de_params, conds, parse=parse_contrasts)
        if dropped:
            print(f'  left out (they use a condition the RNA lacks): {", ".join(dropped)}')
        if not weights:
            raise ValueError(f'no protein comparison ({", ".join(info.get("keys") or []) or "none"}) '
                             f'uses only RNA conditions ({", ".join(conds)}): name the RNA '
                             'conditions as the protein ones, or choose a comparison scheme')
    else:
        weights = rna.scheme_contrasts(p['dea_scheme'], conds, p['reference_condition'])
    counts_path = ctx.inp('rna', 'rna_counts.parquet')
    method = p.get('de_method') or 'deseq2'
    if os.path.exists(counts_path):
        expr, mode = _read_parquet(counts_path), ('deseq2' if method == 'deseq2' else 'voom')
    else:
        expr, mode = log, 'trend'
        if method == 'deseq2':
            print('  the RNA values are not counts: limma-trend instead of DESeq2')
    if mode == 'deseq2':
        tables = run_rna_deseq2(expr, cond, weights, p['p_adjust'])
    else:
        tables = run_rna_limma(expr, cond, weights, mode, p['p_adjust'], ctx.subdir('work'),
                               rscript=ctx.rscript)
    n_sig = {}
    rdirs = {k: _direction(k, weights.get(k)) for k in tables}
    for key, t in tables.items():
        t.index.name = 'gene'
        ctx.table(t, f'rna_dea_{key}.tsv', f'RNA DE: {key} (positive = {rdirs[key]["up"]})',
                  caption=('DESeq2 (Wald test; t is the Wald statistic, AveExpr the log2 mean '
                           'normalised count)' if mode == 'deseq2' else f'limma ({mode})')
                  + f'; log2FC is the log2 fold change. {_sign_note(rdirs[key], "log2FC")}')
        sig = t['adj.P.Val'] < 0.05
        n_sig[key] = {'up': int((sig & (t['log2FC'] > 0)).sum()),
                      'down': int((sig & (t['log2FC'] < 0)).sum())}
    opt.write_json(ctx.path('rna_contrasts.json'),
                   {'keys': list(tables), 'weights': weights, 'conditions': conds,
                    'dropped': dropped, 'mode': mode})
    ctx.plot(lambda: rna.plot_rna_volcanoes(tables), 'rna_volcano.png', 'RNA volcano plots',
             info='One panel per comparison. x: log2 fold change of the gene; y: -log10 '
                  'unadjusted p-value. Coloured: adj. p < 0.05.\n'
                  + '\n'.join(f'{k}: {_sign_note(d, "log2FC")}' for k, d in rdirs.items()))
    print('  ' + ', '.join(f'{k}: {v["up"]} up / {v["down"]} down' for k, v in n_sig.items())
          + ' (adj. p < 0.05)')

    enrich = {}
    ep = ctx.provider('enrich')[1] if p['enrich'] and ctx.has('enrich') else None
    if ep and ep['analysis'] in ('detected', 'sets'):
        print('  the Enrichment step above tests the detected proteins or protein sets, not '
              'comparisons: no RNA enrichment')
    elif ep:
        if ep['analysis'] == 'ora' and ep['go_method'] == 'gprofiler':
            print('  Note: the protein enrichment used g:Profiler; the RNA runs clusterProfiler '
                  'with the same database and thresholds')
        universe = list(log.index)
        errors = []
        print(f'  enrichment: {ep["database"]} ({ep["go_organism"]}), lists at p < '
              f'{ep["pval_thresh"]} and {ep["fc_min"]} < |log2 FC| < {ep["fc_max"]}'
              if ep['analysis'] == 'ora' else f'  enrichment: GSEA {ep["database"]} '
              f'({ep["go_organism"]})')
        for key, t in tables.items():
            try:
                if ep['analysis'] == 'gsea':
                    score = (t['t'] if ep['rank_by'] == 't' else
                             np.sign(t['log2FC']) * -np.log10(t['P.Value'].clip(lower=1e-300)))
                    res = _run_enrich_r(ctx, 'gsea', pd.DataFrame({'gene': t.index,
                                                                   'score': score.to_numpy()}),
                                        f'rna_gsea_{key}', p=ep)
                    if not res.empty:
                        ctx.table(res, f'rna_gsea_{key}.tsv', f'RNA GSEA: {key}', index=False,
                                  caption=f'NES > 0: enriched among genes {rdirs[key]["up"]}; '
                                          f'NES < 0: among genes {rdirs[key]["down"]}.',
                                  info=_gsea_info(rdirs[key], ep))
                    enrich[key] = {'sets': int(len(res))}
                    continue
                up, down = rna.ora_lists(t, ep['pval_thresh'], ep['fc_min'], ep['fc_max'])
                if not len(up) and not len(down):
                    eu = ed = pd.DataFrame()
                else:
                    genes = pd.DataFrame({'gene': list(up) + list(down),
                                          'direction': ['up'] * len(up) + ['down'] * len(down)})
                    eu, ed = _run_enrich_r(ctx, 'ora', genes, f'rna_ora_{key}', universe=universe,
                                           p=ep)
            except Exception as exc:
                print(f'  {key} enrichment failed: {exc}')
                enrich[key] = 'failed'
                errors.append(f'{key}: {exc}')
                continue
            for side, df in (('up', eu), ('down', ed)):
                if not df.empty:
                    ctx.table(df, f'rna_enrich_{key}_{side}.tsv',
                              f'RNA {ep["database"]} {side}: {key}, {rdirs[key][side]}',
                              index=False, info=_ora_info({}),
                              caption=f'Terms over-represented among the genes '
                                      f'{rdirs[key][side]}.')
            enrich[key] = {'up': int(len(eu)), 'down': int(len(ed)),
                           'genes_up': int(len(up)), 'genes_down': int(len(down))}
            print(f'  {key}: {len(up)} up / {len(down)} down genes -> {len(eu)} / {len(ed)} terms')
        if errors and len(errors) == len(tables):
            raise ValueError('RNA enrichment failed for every comparison: '
                             + errors[0].replace('\n', ' ')[-400:])
    elif p['enrich']:
        print('  no Enrichment step above: no RNA enrichment')
    shutil.rmtree(os.path.join(ctx.dir, 'work'), ignore_errors=True)
    ctx.summary = {'mode': mode, 'comparisons': n_sig, 'dropped': dropped,
                   'enrichment': enrich or None}


def _turnover_inputs(ctx, use_imputed):
    samples = _samples(ctx)
    quant, quant_se = _quant(ctx)
    pcadf = _qcmat(ctx)
    kept = _kept_proteins(ctx, quant.columns)
    k = lambda m: m[kept.intersection(m.columns)]  # noqa: E731
    qfc = k(quant)
    smeta = samples.set_index('RunID')[['MS.Run', 'Channel', 'BioCondition', 'Batch',
                                        'Condition', 'Time']].reindex(qfc.index)
    ch_res = {'pcadf': qfc, 'se': k(quant_se), 'samples': smeta,
              'missing_mask': pcadf.isna().reindex(index=qfc.index, columns=qfc.columns)}
    runs = _runs(ctx)
    ms_meta = runs.loc[runs['kept'], ['time', 'condition']]
    if ms_meta['time'].isna().all():
        raise ValueError('turnover needs a numeric pulse time per run (samples table)')
    return ch_res, ms_meta


def step_turnover_fit(ctx):
    p = ctx.params
    ch_res, ms_meta = _turnover_inputs(ctx, p['turnover_use_imputed'])
    reference = _contrasts(ctx).get('reference_condition') if ctx.has('de') else None
    turnover = {'new': p['turnover_new'], 'old': p['turnover_old'],
                'use_imputed': p['turnover_use_imputed'], 'doubling_time': None,
                'min_points': p['min_points'], 'min_times': p['min_times']}
    res = _run_turnover(ch_res, ms_meta, turnover, ctx.dir,
                        reference_condition=reference or None, pval_thresh=p['pval_thresh'])
    opt.write_json(ctx.path('turnover.json'), {'reference_condition': reference or ''})
    for f in sorted(os.listdir(ctx.dir)):
        if f.endswith(('.tsv', '.csv')):
            ctx.tables.append({'file': f, 'title': f.rsplit('.', 1)[0].replace('_', ' '),
                               'caption': '', 'rows': None})
    ctx.summary = {'fitted': int(res['fits']['k'].notna().sum()),
                   'comparisons': list(res['comparisons'])}


def step_growth_rate(ctx):
    fits = pd.read_csv(ctx.inp('turnover', 'turnover_fits.tsv'), sep='\t')
    est = estimate_growth_rate(fits, by_condition=ctx.params['by_condition'])
    ctx.table(est, 'growth_rate_estimate.tsv', 'Growth rate estimate', index=False)
    ctx.plot(lambda: plot_growth_rate_fit(fits, est), 'growth_rate_fit.png', 'Growth rate fit',
             info='x: turnover rate k of each protein (fraction new over time; units: 1 / time '
                  'unit of the pulse). The fitted mixture\'s lowest component estimates the '
                  'growth (dilution) rate shared by stable proteins; Td: doubling time.')
    ctx.summary = {r['condition']: {'growth_rate': float(r['growth_rate']),
                                    'doubling_time': float(r['doubling_time'])}
                   for _, r in est.iterrows()}


def step_turnover_rates(ctx):
    p = ctx.params
    tp = ctx.provider('turnover')[1]
    ch_res, ms_meta = _turnover_inputs(ctx, tp['turnover_use_imputed'])
    fits = pd.read_csv(ctx.inp('turnover', 'turnover_fits.tsv'), sep='\t')
    if p['doubling_time'] is not None:
        growth = {'doubling_time': float(p['doubling_time'])}
    elif ctx.has('growth'):
        est = pd.read_csv(ctx.inp('growth', 'growth_rate_estimate.tsv'), sep='\t')
        mu = est.set_index('condition')['growth_rate']
        growth = {'growth_rate': float(mu['all']) if 'all' in mu.index else mu.to_dict()}
    else:
        raise ValueError('give a doubling time, or add a growth-rate estimate above')
    new, old = list(tp['turnover_new']), list(tp['turnover_old'])
    observed = ~ch_res['missing_mask'].fillna(True).astype(bool)
    cond = ms_meta['condition']
    rates = turnover_rates(fits, ch_res['pcadf'], ch_res['se'], ch_res['samples'], cond,
                           channels=new + old, observed=observed,
                           use_imputed=tp['turnover_use_imputed'],
                           min_points=tp['min_points'], **growth)
    ctx.table(rates, 'turnover_rates.tsv', 'Synthesis and degradation rates', index=False)
    ctx.plot(lambda: plot_synthesis_degradation(rates), 'synthesis_degradation.png',
             'Synthesis and degradation',
             info='Left: distribution of protein degradation half-lives (log10 time units). '
                  'Right: degradation rate k_deg against synthesis rate k_syn (abundance units '
                  'per time unit), one point per protein, by condition.')
    conds = sorted(fits['condition'].dropna().unique())
    ref = (opt.read_json(ctx.inp('turnover', 'turnover.json'), {}) or {}).get(
        'reference_condition')
    pairs = [(c, ref) for c in conds if c != ref] if ref in conds else None
    n = {}
    if len(conds) > 1:
        for key, cmp_df in compare_rates(rates, pairs).items():
            ctx.table(cmp_df, f'rates_{key}.tsv', f'Rates: {key}')
            n[key] = {'degradation': int((cmp_df['deg_adj.P.Val'] < tp['pval_thresh']).sum()),
                      'synthesis': int((cmp_df['syn_adj.P.Val'] < tp['pval_thresh']).sum())}
    ok = rates.dropna(subset=['k_deg', 'k_syn'])
    ctx.summary = {'growth': growth, 'with_rates': int(len(ok)), 'comparisons': n}


# ---------------------------------------------------------------------------
# Plot steps
# ---------------------------------------------------------------------------

def _long_from_matrix(pcadf, samples):
    long = (pcadf.reset_index().melt(id_vars='RunID', var_name='Protein.Group',
                                     value_name='PG.MaxLFQ').dropna(subset=['PG.MaxLFQ']))
    long = long.merge(samples[['RunID', 'Run', 'Batch', 'Condition']], on='RunID')
    long['Batch_Condition'] = long['Batch'] + '|' + long['Condition']
    return long


def plot_step_ids(ctx):
    ctx.fig(plot_id_counts(_runs(ctx)), 'ids.png', 'Identifications per run')


def plot_step_quantities(ctx):
    pcadf, samples = _qcmat(ctx), _samples(ctx)
    if ctx.params['kept_only']:
        pcadf = pcadf[_kept_proteins(ctx, pcadf.columns).intersection(pcadf.columns)]
    ctx.fig(plot_quan_boxplots(_long_from_matrix(pcadf, samples), quan_cols=['PG.MaxLFQ'],
                               figsize=(9, max(4, 0.25 * len(samples) + 1))),
            'quantities.png', 'PG.MaxLFQ per sample',
            info='x: PG.MaxLFQ, the DIA-NN protein group quantity, as a natural log (one box '
                 'per sample over its measured proteins; box: quartiles, line: median). '
                 'Colour: batch|condition.')


def _pg_counts(ctx):
    long = _long_from_matrix(_qcmat(ctx), _samples(ctx))
    counts = (long[long['PG.MaxLFQ'] > 0].groupby(['Run', 'Batch_Condition', 'Batch'])
              .size().reset_index(name='n_proteins'))
    return long, counts


def plot_step_pg_counts(ctx):
    long, _ = _pg_counts(ctx)
    ctx.fig(plot_pg_counts(long)[0], 'pg_counts.png', 'Protein groups per sample',
            info='Number of protein groups with a quantity (PG.MaxLFQ > 0) in each run.')


def plot_step_pg_hist(ctx):
    _, counts = _pg_counts(ctx)
    ctx.fig(plot_pg_hist(counts), 'pg_hist.png', 'Protein group count distribution',
            info='One panel per batch. x: protein groups quantified in a run; y: number of '
                 'runs with that many.')


def plot_step_id_depth(ctx):
    samples = _samples(ctx)
    counts = pd.read_csv(ctx.inp('ids', 'id_counts.csv'), dtype={'Run': str}).set_index('Run')
    counts = counts.loc[counts.index.isin(samples.index)]
    counts = counts.drop(columns=[c for c in ('Batch', 'Condition') if c in counts])
    counts = counts.join(samples[['Batch', 'Condition']])
    conds = sorted(set(counts['Condition'].dropna()) - {'unknown'})
    conds += ['unknown'] if (counts['Condition'] == 'unknown').any() else []
    ctx.table(counts, 'id_depth_by_run.csv', 'Identifications per analysed sample')
    ctx.fig(plot_id_depth_by_condition(counts, kind=ctx.params['kind'], conditions=conds),
            'id_depth.png', 'ID depth by condition',
            caption='Protein groups and peptides per sample; Kruskal-Wallis p across '
                    'conditions.',
            info='One point per sample, grouped by condition. The p-value (Kruskal-Wallis '
                 'test) asks whether identification depth differs between conditions; a small '
                 'p means some conditions are measured more deeply, which can bias '
                 'missingness and fold changes.')


def plot_step_missingness(ctx):
    pcadf, samples = _qcmat(ctx), _samples(ctx)
    ctx.fig(plot_missingness_heatmap(pcadf, samples.set_index('RunID')['Condition']),
            'missingness.png', 'Missingness heatmap',
            info='Rows: samples, grouped by condition. Columns: protein groups, from most '
                 'to least often measured. Dark: measured; white: missing.')


def plot_step_missing_vs_intensity(ctx):
    pcadf = _qcmat(ctx)
    plot_missingness_vs_median(pcadf)   # returns the histogram; draws on the current figure
    fig = plt.gcf()
    if fig.axes:
        mat = pcadf.replace(0, np.nan)
        med = mat.median()
        ok = med.notna().to_numpy()
        hits.points(fig.axes[0], mat.isna().sum()[ok].to_numpy(float) + 0.5,
                    med[ok].to_numpy(float), 'protein', mat.columns[ok])
    ctx.fig(fig, 'missing_vs_intensity.png',
            'Missingness vs intensity',
            caption='Proteins missing more often at low intensity suggest missing-not-at-'
                    'random values (detection limit).',
            info='x: number of samples in which the protein is missing. y: median of its '
                 'measured values (natural log).')


def plot_step_cv(ctx):
    pcadf, samples = _qcmat(ctx), _samples(ctx)
    ctx.fig(plot_cv(pcadf, samples.set_index('RunID')['Condition']), 'cv.png',
            'CV per condition',
            info='CV (%): coefficient of variation, the standard deviation over the mean of a '
                 'protein\'s linear-scale quantity in the samples of one condition (proteins '
                 'measured in at least 2). Violins: the distribution over proteins; the bar '
                 'and label: its median. Lower is more reproducible.')


def plot_step_rank_abundance(ctx):
    ctx.fig(plot_rank_abundance(_qcmat(ctx)), 'rank_abundance.png', 'Rank abundance',
            info='x: proteins ranked from most to least abundant. y: mean log10 quantity over '
                 'the samples where measured (1 unit = tenfold).')


def plot_step_sample_corr(ctx):
    samples = _samples(ctx)
    if ctx.has('quant'):
        mat, _, label = _best_matrix(ctx)
        mat = mat[_kept_proteins(ctx, mat.columns).intersection(mat.columns)]
    else:
        mat, label = _qcmat(ctx), 'QC matrix'
    ctx.fig(plot_sample_corr(mat, samples.set_index('RunID')['Condition'],
                             title=f'Sample correlation ({label})'),
            'sample_corr.png', f'Sample correlation ({label})',
            info='Pearson correlation of the log abundances of every pair of samples, over '
                 'the proteins both have. Samples are grouped by condition (colour bar); '
                 'replicates should form bright blocks.')


_SHARING_COLOURS = {'clean': '#4878CF', 'mixed': '#F0A830', 'degen': '#D65F5F',
                    'contaminant': '#AAAAAA', 'other': '#DDDDDD'}


def _psets_full(ctx):
    t = _psets(ctx)
    return t, pd.read_csv(ctx.inp('psets', 'set_sizes.csv'), keep_default_na=False)


def _stack_of(ctx, t, sizes, stack):
    """(category per protein group, category order, title) for plot_set_counts."""
    comps = [c for c in t.columns if ' vs ' in c and not c.endswith((' matched', ' partner'))]
    stack = (stack or '').strip()
    if not stack and comps:
        stack = comps[0]
    if ' vs ' in stack:
        key = ' '.join(stack.split())
        if key not in comps:
            raise ValueError(f'no comparison {key!r} in the Protein sets step '
                             f'(comparisons: {", ".join(comps) or "none"})')
        cat = t[key].fillna('').astype(str)
        return cat.where(cat != '', None), list(opt.SHARING), f'{key}: shared precursors'
    names = stack.split() if stack else sorted(set(t['organism']))
    if not stack:
        cat = t['organism'].astype(str)
        return cat, names, 'organism'
    known = set(sizes['set'].astype(str))
    bad = [n for n in names if n not in known]
    if bad:
        raise ValueError(f'no protein set named {", ".join(bad)}')
    member = t['sets'].str.split(';')
    cat = pd.Series('other', index=t.index, dtype=object)
    for n in reversed(names):
        cat[member.map(lambda xs, n=n: n in xs)] = n
    return cat, names + ['other'], 'protein set'


def plot_step_set_counts(ctx):
    p = ctx.params
    t, sizes = _psets_full(ctx)
    gr = pd.read_parquet(ctx.inp('psets', 'group_runs.parquet'))
    cat, cats, what = _stack_of(ctx, t, sizes, p['stack'])
    if p['only']:
        members = _set_members(ctx, p['only'])
        cat = cat[cat.index.isin(members)]
    gr = gr[gr['Protein.Group'].isin(cat.dropna().index)].copy()
    gr['category'] = gr['Protein.Group'].map(cat)
    gr['single'] = gr['n_peptides'] == 1
    runs = sorted(gr['Run'].unique())
    meta = None
    if ctx.has('runs'):
        meta = _runs(ctx)
        if p['kept_only'] and 'kept' in meta:
            runs = [r for r in runs if r in meta.index and bool(meta.loc[r, 'kept'])]
    block = pd.Series('', index=runs, dtype=object)
    if meta is not None and p['group_by'] != 'none' and p['group_by'] in meta:
        block = meta[p['group_by']].reindex(runs).fillna('').astype(str)
    runs = sorted(runs, key=lambda r: (block[r], r))
    gr = gr[gr['Run'].isin(runs)]
    val = 'n_peptides' if p['unit'] == 'peptides' else None
    agg = (gr.assign(v=gr[val] if val else 1)
             .groupby(['Run', 'category', 'single'])['v'].sum().unstack(fill_value=0))
    for c in (True, False):
        if c not in agg:
            agg[c] = 0
    cats = [c for c in cats if c in set(gr['category'])] + sorted(set(gr['category']) - set(cats))
    colours = dict(_SHARING_COLOURS)
    pal = plt.get_cmap('tab10')
    for i, c in enumerate(x for x in cats if x not in colours):
        colours[c] = pal(i % 10)
    table = agg.reset_index().rename(columns={True: 'single_peptide', False: 'multi_peptide'})
    table['total'] = table['single_peptide'] + table['multi_peptide']
    table['block'] = table['Run'].map(block)
    ctx.table(table, 'set_counts.csv', 'Counts per run and category', index=False,
              item=('run', 'Run'),
              info=f'Per run and {what}: {"peptides" if val else "protein groups"} identified '
                   'in the run, split by whether the group has a single peptide in that run.')

    def make():
        fig, ax = plt.subplots(figsize=(max(8, 0.3 * len(runs) + 3), 5))
        x = np.arange(len(runs))
        bottom = np.zeros(len(runs))
        for c in cats:
            multi = np.array([agg[False].get((r, c), 0) for r in runs], float)
            single = np.array([agg[True].get((r, c), 0) for r in runs], float)
            if not p['single']:
                multi, single = multi + single, np.zeros(len(runs))
            ax.bar(x, multi, bottom=bottom, color=colours[c], label=c, width=0.8)
            bottom += multi
            if single.any():
                ax.bar(x, single, bottom=bottom, color=colours[c], width=0.8, hatch='///',
                       edgecolor='white', linewidth=0)
                bottom += single
        hits.tag_bands(ax, 'x', 'run', runs)
        ax.set_xticks(x, runs, rotation=90, fontsize=6)
        ax.set_xlim(-0.6, len(runs) - 0.4)
        ax.set_ylabel('peptides' if val else 'protein groups')
        top = bottom.max() if len(bottom) else 1
        ax.grid(axis='x', visible=False)
        segs = plotting_segments(list(block[runs]))
        for a, b, v in segs if len(segs) > 1 else []:
            if v:
                if a:
                    ax.axvline(a - 0.5, color='#888888', lw=0.8, ls=':')
                ax.text((a + b - 1) / 2, top * 1.02, v, ha='center', va='bottom', fontsize=8)
        ax.set_ylim(0, top * 1.1 if top else 1)
        handles, labels = ax.get_legend_handles_labels()
        if p['single']:
            from matplotlib.patches import Patch
            handles.append(Patch(facecolor='#BBBBBB', hatch='///', edgecolor='white'))
            labels.append('single peptide in the run')
        ax.legend(handles, labels, fontsize=8, frameon=False, loc='upper left',
                  bbox_to_anchor=(1.0, 1.0))
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_title(f'{"Peptides" if val else "Protein groups"} per run by {what}', fontsize=11)
        fig.tight_layout()
        return fig
    ctx.plot(make, 'set_counts.png', f'Per run by {what}',
             caption='Hatched: protein groups with a single peptide in that run.' if p['single']
             else '',
             info='One bar per run; colours: categories of the protein groups identified in it. '
                  'clean: no precursor matches the reference set; mixed: some do; degen: all '
                  'do; contaminant: from the contaminant FASTA.')


def plot_step_runs_per_protein(ctx):
    sel = _selection_matrix(_qcmat(ctx), _samples(ctx), ctx.per_channel)
    ctx.fig(plot_runs_per_protein(sel), 'runs_per_protein.png', 'Runs per protein',
            info='x: number of runs in which a protein is measured; y: number of proteins. '
                 'Lines: median and quartiles.')


_OVERLAP_LEVELS = (('protein_groups', 'Protein.Group', 'protein groups'),
                   ('precursors', 'Precursor.Id', 'precursors'))


def _overlap_long(frac, shared, n, level, stage):
    idx = frac.index.to_numpy()
    k = len(idx)
    df = pd.DataFrame({'level': level, 'stage': stage,
                       'row': np.repeat(idx, k), 'column': np.tile(idx, k),
                       'shared': shared.reindex(index=idx, columns=idx).to_numpy().ravel(),
                       'fraction': frac.to_numpy().ravel().round(4)})
    df['n_row'] = df['row'].map(n).fillna(0).astype(int)
    df['n_column'] = df['column'].map(n).fillna(0).astype(int)
    return df


def _incidence_rows(m, names, rows):
    """Rows *rows* of incidence matrix *m* (row names *names*); a name not
    in *names* gets an empty row."""
    from scipy import sparse
    idx = pd.Index(names).get_indexer(list(rows))
    ok = np.flatnonzero(idx >= 0)
    sel = sparse.csr_matrix((np.ones(len(ok), np.float32), (ok, idx[ok])),
                            shape=(len(idx), m.shape[0]))
    return sparse.csc_matrix(sel @ m)


OVERLAP_PAIRS_MAX = 150   # more runs: no per-pair CSV (4 n^2 rows), matrices in parquet


def _overlap_run_summary(frac, n, cond, kept, level, stage):
    """Per run: how much of its identifications other runs find, and how much
    of theirs it finds (medians over the other runs; same / other condition)."""
    f = frac.to_numpy(float).copy()
    np.fill_diagonal(f, np.nan)
    runs = frac.index
    c = np.array([cond.get(r, 'unknown') for r in runs])
    same = c[:, None] == c[None, :]

    def med(a, axis):
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.round(np.nanmedian(a, axis=axis), 4)
    return pd.DataFrame({
        'level': level, 'stage': stage, 'run': runs, 'condition': c,
        'kept': [r in kept for r in runs], 'n': n.reindex(runs).to_numpy(),
        'found_in_others': med(f, 0),
        'found_in_same_condition': med(np.where(same, f, np.nan), 0),
        'found_in_other_conditions': med(np.where(~same, f, np.nan), 0),
        'finds_of_others': med(f, 1),
    })


def _overlap_vmin(mats):
    vals = np.concatenate([m.to_numpy(float).ravel() for m in mats])
    vals = vals[np.isfinite(vals)]
    lo = float(vals.min()) if len(vals) else 0.0
    return min(np.floor(lo * 20) / 20, 0.9)


def plot_step_id_overlap(ctx):
    """Shared identifications between runs and between conditions, before
    and after the QC cuts (dropped runs; proteins outside the feature cut)."""
    p = ctx.params
    clean = _clean(ctx)
    restricted = ''
    if p.get('only_sets'):
        members = _set_members(ctx, p['only_sets'])
        clean = clean[clean['Protein.Group'].astype(str).isin(members)]
        restricted = f'only protein groups in {", ".join(p["only_sets"])}'
    unit = _ms_unit(clean, ctx.per_channel)
    runs = _runs(ctx)
    gcol = p.get('group_by') or 'condition'
    cond = (runs[gcol].fillna('unknown').replace('', 'unknown').astype(str) if gcol in runs
            else pd.Series('unknown', index=runs.index))
    gname = {'condition': 'conditions', 'batch': 'batches', 'source': 'sources',
             'subject': 'subjects'}[gcol]
    by_acc = p.get('match') == 'accession'
    kept = runs.index[runs['kept'].astype(bool)]
    dropped = runs.index[~runs['kept'].astype(bool)]
    # One pass over the report per level; every matrix below is a row / column
    # subset of these incidence matrices.
    def frame(col):
        # Accession level: a group counts once per accession (strip any source prefix).
        if col != 'Protein.Group' or not by_acc:
            return clean
        acc = clean['Protein.Group'].astype(str).str.split(';').map(
            lambda xs: sorted({strip_source(a) for a in xs if a}))
        return clean.assign(**{'Protein.Group': acc}).explode('Protein.Group')
    inc = {col: id_incidence(frame(col), unit, col, p['id_qval'], p['id_qval'])
           for _, col, _ in _OVERLAP_LEVELS}
    cuts = [f'{len(dropped)} of {len(runs)} runs dropped']
    if restricted:
        cuts.insert(0, restricted)
    prot = None
    if ctx.has('features'):
        prot = set(map(str, _kept_proteins(ctx)))
        if by_acc:
            prot = {strip_source(a) for g in prot for a in g.split(';') if a}
        pg = inc['Protein.Group'][2]
        cuts.append(f'{int((~pg.isin(prot)).sum())} protein groups removed by '
                    'the feature cut (with their precursors)')
    cuts = '; '.join(cuts)
    stages_ = [('before', 'before QC cuts', runs.index), ('after', 'after QC cuts', kept)]
    order = lambda idx: sorted(map(str, idx), key=lambda r: (cond.get(r, 'unknown'), r))
    unit_name = 'MS run' if unit == 'MS.Run' else 'run'
    long_runs, run_summ, long_cond, cond_panels, summary = [], [], [], {}, {}
    pairs = len(runs) <= OVERLAP_PAIRS_MAX
    kept_set = set(map(str, kept))
    for level, col, what in _OVERLAP_LEVELS:
        m_all, inc_runs, _, protein = inc[col]
        run_panels = []
        for stage, label, idx in stages_:
            o = order(idx)
            m = _incidence_rows(m_all, inc_runs, o)
            if stage == 'after' and prot is not None:
                m = m[:, np.flatnonzero(protein.isin(prot).to_numpy())]
            frac, shared, n = overlap_from_incidence(m, o)
            run_panels.append({'frac': frac, 'n': n, 'conditions': cond,
                               'dropped': dropped if stage == 'before' else (),
                               'title': f'Shared {what} between {unit_name}s, {label}'})
            run_summ.append(_overlap_run_summary(frac, n, cond, kept_set, level, stage))
            shared.astype(np.int32).to_parquet(
                ctx.path(f'overlap_runs_{level}_{stage}.parquet'))
            if pairs:
                long_runs.append(_overlap_long(frac, shared, n, level, stage))
            groups = {r: cond.get(r, 'unknown') for r in o}
            cf, cs, cn = overlap_from_incidence(m, o, groups=groups)
            cond_panels.setdefault(level, []).append(
                {'frac': cf, 'n': cn, 'title': f'{what.capitalize()}, {label}'
                 + (' (by accession)' if by_acc and col == 'Protein.Group' else '')})
            long_cond.append(_overlap_long(cf, cs, cn, level, stage))
            summary[f'{level}_{stage}'] = int((np.asarray(m.sum(axis=0)).ravel() > 0).sum())
        vmin = _overlap_vmin([q['frac'] for q in run_panels])
        for q, (stage, label, _) in zip(run_panels, stages_):
            ctx.plot(lambda q=q: plot_id_overlap([q], what, vmin=vmin, kind='run'),
                     f'overlap_runs_{level}_{stage}.png',
                     f'Shared {what} between {unit_name}s, {label}',
                     caption=(f'{cuts}.' if stage == 'after' else
                              f'Every {unit_name}; grey labels (above '
                              f'{OVERLAP_LABEL_MAX} {unit_name}s, a dark strip): '
                              'dropped by the QC cuts.'),
                     info=f'Cell (row, column): the fraction of the {what} identified in the '
                          f'column {unit_name} that are also identified in the row '
                          f'{unit_name} (Q.Value and PG.Q.Value <= {p["id_qval"]}), so the '
                          'matrix is not symmetric: a shallow run\'s identifications are '
                          'mostly found in a deep run, not the other way round. Labels: '
                          f'{unit_name} and its number of {what}. Colour strips: '
                          'condition. Both plots share one colour scale.')
    allc = [q for v in cond_panels.values() for q in v]
    vmin = _overlap_vmin([q['frac'] for q in allc])
    ctx.plot(lambda: plot_id_overlap(allc, 'identifications', ncol=2, vmin=vmin),
             'overlap_conditions.png', f'Shared identifications between {gname}',
             caption=f'Before and after the QC cuts ({cuts}).',
             info=f'A group of {unit_name}s ({gcol}) identifies a protein group (precursor) '
                  f'when any of its {unit_name}s does. Cell (row, column): the fraction of the '
                  'column group\'s identifications also identified in the row group. '
                  f'Labels: {gcol} and its number of identifications.'
                  + (' Protein groups by accession: groups sharing an accession count as one.'
                     if by_acc else ''))
    ctx.table(pd.concat(long_cond, ignore_index=True), 'overlap_conditions.csv',
              f'Shared identifications between {gname}', index=False,
              info='level: protein_groups or precursors; stage: before or after the QC cuts. '
                   'shared: identified in both row and column; fraction = shared / n_column, '
                   'the fraction of the column condition\'s identifications found in the row '
                   'condition.')
    ctx.table(pd.concat(run_summ, ignore_index=True), 'overlap_runs_summary.csv',
              f'Shared identifications per {unit_name}', index=False, item=('run', 'run'),
              info=f'One row per {unit_name}, level (protein_groups, precursors) and stage '
                   '(before / after the QC cuts). n: its identifications. '
                   'found_in_others: median over the other runs of the fraction of this '
                   'run\'s identifications they also identify (and the same over runs of its '
                   'own / of other conditions); finds_of_others: median fraction of another '
                   'run\'s identifications this run also identifies. A run low on both is '
                   'shallow or off; low found_in_others alone means identifications no other '
                   'run makes. The full matrices (shared counts, the diagonal is n) are in '
                   'overlap_runs_<level>_<stage>.parquet.')
    if pairs:
        ctx.table(pd.concat(long_runs, ignore_index=True), 'overlap_runs.csv',
                  f'Shared identifications between {unit_name}s', index=False,
                  info='As the condition table, per pair of runs.')
    ctx.summary = dict(summary, runs_before=int(len(runs)), runs_after=int(len(kept)))


def plot_step_quant_qc(ctx):
    pcadf = _qcmat(ctx)
    quant, _ = _quant(ctx)
    ctx.fig(plot_truth_vs_imputed(pcadf.fillna(0), quant.reindex(columns=pcadf.columns)),
            'quantification_qc.png', 'QC matrix vs quantification',
            info='One point per sample and protein. x ("Original"): the measured value in the '
                 'QC matrix (DIA-NN PG.MaxLFQ, natural log; 0 where missing). y ("Imputed"): '
                 'the value the quantification step gives it. Points on the dashed y = x line '
                 'agree; the column at x = 0 are values the quantification filled in.')


def _plot_matrices(ctx):
    samples = _samples(ctx)
    mat, se, label = _best_matrix(ctx)
    kept = _kept_proteins(ctx, mat.columns).intersection(mat.columns)
    run_labels = (samples.set_index('RunID')['Batch'] + '|'
                  + samples.set_index('RunID')['Condition'])
    return samples, mat[kept], se[kept], label, run_labels


def _protein_genes(ctx):
    """{protein group: genes} from the quantification step (or {})."""
    if not ctx.has('quant'):
        return {}
    gpath = ctx.inp('quant', 'protein_genes.csv')
    if not os.path.exists(gpath):
        return {}
    g = pd.read_csv(gpath, index_col=0)
    return g['Genes'].dropna().astype(str).to_dict() if 'Genes' in g else {}


def _loadings_table(ctx, cols, name, title, info, axes_tags):
    """Write a per-protein loadings table (*cols*: {column: values over
    proteins}); *axes_tags*: [(ax, 'x'|'y'|'z', column)] open it from the plot."""
    genes = _protein_genes(ctx)
    first = next(iter(cols.values()))
    t = pd.DataFrame({'Protein.Group': first.index.astype(str),
                      'Genes': [genes.get(x, '') for x in first.index]})
    for c, v in cols.items():
        t[c] = np.round(v.to_numpy(float), 5)
    ctx.table(t, name, title, index=False, item=('protein', 'Protein.Group'), info=info)
    for ax, axis, col in axes_tags:
        hits.tag_axis(ax, axis, name, col)


def plot_step_pca(ctx):
    samples, mat, _, label, run_labels = _plot_matrices(ctx)
    ret = plot_pca_3d(mat, sorted(samples['Batch'].unique()), sorted(samples['Condition'].unique()),
                      {}, run_labels=run_labels, title=f'PCA ({label})')
    fig, _, pca = ret
    pcs = [f'PC{i}' for i in range(pca.n_components_)]
    ev = ', '.join(f'{c} {v:.1%}' for c, v in zip(pcs, pca.explained_variance_ratio_))
    _loadings_table(
        ctx, {c: pd.Series(pca.components_[i], index=mat.columns) for i, c in enumerate(pcs)},
        'pca_loadings.csv', 'PCA loadings',
        f'Each protein\'s weight in each principal component (variance explained: {ev}). '
        'Proteins with large positive or negative weights drive that axis of the plot. Click '
        'an axis of the plot to open this table sorted by it.',
        [(ax, a, c) for ax in fig.axes if hasattr(ax, 'zaxis')
         for a, c in zip('xyz', pcs)])
    ctx.fig(fig, 'pca.png', f'PCA, {label}',
            info=f'Principal component analysis of the samples ({label} matrix, kept proteins). '
                 'PC0, PC1, PC2: the first three components (directions of greatest variation; '
                 'the axis values are arbitrary units). The three panels show the same '
                 'positions coloured by batch|condition, by the sample\'s mean abundance, and '
                 'by its number of measured (non-missing) proteins.')


def plot_step_mds(ctx):
    samples, mat, se, label, run_labels = _plot_matrices(ctx)
    if mat.shape[0] < 3:
        raise ValueError('MDS needs at least 3 samples')
    if se.isna().all().all():
        raise ValueError('MDS needs standard errors (limpa quantification)')
    coords = run_limpa_mds(mat, se, ctx.path('mds.csv'), top=ctx.params['mds_top'],
                           rscript=ctx.rscript)
    for f in ('mds_quant_input.csv', 'mds_se_input.csv'):
        if os.path.exists(ctx.path(f)):
            os.remove(ctx.path(f))
    if not coords.index.isin(mat.index).all() and len(coords) == len(mat):
        coords.index = mat.index   # R rewrote the sample names; same order
    fig = plot_mds_se(coords, sorted(samples['Batch'].unique()),
                      sorted(samples['Condition'].unique()), run_labels=run_labels,
                      title=f'SE-weighted MDS ({label})')
    m = mat.reindex(coords.index)
    dims = {d: m.corrwith(coords[d]) for d in ('dim1', 'dim2') if d in coords}
    _loadings_table(
        ctx, dims, 'mds_loadings.csv', 'MDS: protein correlation with each dimension',
        'MDS places samples from their pairwise distances and has no loadings; instead, '
        'each protein\'s Pearson correlation across samples between its abundance and the '
        'samples\' coordinate on that dimension. Click an axis of the plot to open this '
        'table sorted by it.',
        [(fig.axes[0], a, d) for a, d in zip('xy', dims)])
    ctx.fig(fig,
            'mds.png', f'SE-weighted MDS, {label}',
            caption='Distances approximate the leading z-statistic between samples, using '
                    'limpa standard errors.',
            info='Multidimensional scaling: samples placed so that their distances match their '
                 'differences. "Leading z-statistic": for each pair of samples, the typical '
                 'size of the largest per-protein differences, each divided by its standard '
                 'error. Percentages: share of the variation shown by each dimension.')


def _plot_de(ctx):
    kept = _kept_proteins(ctx) if ctx.has('features') else None
    tables = {k: v for k, v in _dea_tables(ctx, kept).items() if 'Coef.cond' in v}
    if not tables:
        raise ValueError('no comparisons (differential abundance needs two conditions)')
    return tables


def _signed_titles(ctx, tables):
    """*tables* keyed '{key}\n+: {what a positive fold change means}'."""
    dirs = _directions(ctx)
    return {f'{k}\n+: {(dirs.get(k) or _direction(k))["up"]}': v for k, v in tables.items()}


def _sign_lines(ctx, keys, what):
    dirs = _directions(ctx)
    return '\n'.join(f'{k}: {_sign_note(dirs.get(k) or _direction(k), what)}' for k in keys)


def plot_step_volcano(ctx):
    p = ctx.params
    dirs = _directions(ctx)
    for key, ldf in _plot_de(ctx).items():
        d = dirs.get(key) or _direction(key)
        ctx.plot(lambda: plot_volcano(ldf, coef_col='Coef.cond', pval_col='P.value.cond',
                                      title=key, xlim=(-p['volcano_xlim'], p['volcano_xlim']),
                                      ylim=(-1, p['volcano_ylim']),
                                      xlabel=f'Coef.cond (ln FC); > 0: {d["up"]}'),
                 f'volcano_{key}.png', f'Volcano: {key}',
                 caption=f'Right: {d["up"]}; left: {d["down"]}.',
                 info='x: Coef.cond, the fold change of this comparison as a natural log '
                      '(ln 2 = 0.69 is a two-fold change). '
                      f'{_sign_note(d, "x")}\n'
                      'y: -log10 of the unadjusted moderated t-test p-value (2 is p = 0.01, '
                      '3 is p = 0.001). Points outside the axis limits (step settings) are '
                      'not shown.')


def plot_step_pval_hist(ctx):
    ctx.fig(plot_pval_hist(_plot_de(ctx)), 'pval_hist.png', 'P-value histograms',
            info='One panel per comparison: the distribution of unadjusted p-values over '
                 'proteins (40 bins from 0 to 1; y: proteins per bin).\n'
                 'Proteins with no change give a flat floor; real changes add a peak near 0. '
                 'A peak near 1 or a hump in the middle suggests a mis-specified model (for '
                 'example a missing covariate).')


def plot_step_ma(ctx):
    quant, _ = _quant(ctx)
    tables = _plot_de(ctx)
    ctx.fig(plot_ma(_signed_titles(ctx, tables), quant.mean(), ctx.params['adj_p']), 'ma.png',
            'MA plots',
            info='x: mean log2 abundance of the protein over all samples (the quantified '
                 'matrix).\n'
                 'y: log2 fold change of the comparison (Coef.cond / ln 2). Red: significant '
                 f'with log2 FC > 0, blue: significant with log2 FC < 0 (adj. p < '
                 f'{ctx.params["adj_p"]}).\n' + _sign_lines(ctx, tables, 'log2 FC'))


def plot_step_se_trend(ctx):
    quant, _ = _quant(ctx)
    ctx.fig(plot_se_trend(_plot_de(ctx), quant.mean()), 'se_trend.png', 'SE vs abundance',
            info='x: mean log2 abundance of the protein over all samples.\n'
                 'y: standard error of its log2 fold change in this comparison. The red line '
                 'is the median in 20 abundance bins: low-abundance proteins are usually '
                 'less precise, which the moderated test takes into account.')


def plot_step_de_overlap(ctx):
    ctx.fig(plot_de_overlap(_plot_de(ctx), ctx.params['adj_p']), 'de_overlap.png',
            'DE overlap',
            info=f'Proteins significant (adj. p < {ctx.params["adj_p"]}, either direction) in '
                 'each comparison.\n'
                 'Bars: proteins significant in exactly the comparisons marked by the black '
                 'dots below (connected dots: shared by several). Row labels: comparison '
                 '(proteins significant in it).')


def plot_step_de_heatmap(ctx):
    p = ctx.params
    samples, mat, _, label, _ = _plot_matrices(ctx)
    best = pd.Series(dtype=float)
    for df in _plot_de(ctx).values():
        if 'adj.P.Val.cond' in df:
            best = pd.concat([best, df['adj.P.Val.cond']]).groupby(level=0).min()
    top = best[best < p['adj_p']].sort_values().head(p['top_n']).index.tolist()
    note = f'adj. p < {p["adj_p"]}'
    if len(top) < 2:
        top = best.sort_values().head(p['top_n']).index.tolist()
        note = f'none at adj. p < {p["adj_p"]}: smallest p'
    labels = {}
    gpath = ctx.inp('quant', 'protein_genes.csv')
    if os.path.exists(gpath):
        g = pd.read_csv(gpath, index_col=0)
        if 'Genes' in g:
            labels = g['Genes'].dropna().astype(str).to_dict()
    ctx.fig(plot_de_heatmap(mat, samples.set_index('RunID')['Condition'], top,
                            title=f'Top {len(top)} DE proteins ({note}, {label})',
                            labels=labels),
            'de_heatmap.png', 'Top DE heatmap',
            info=f'Rows: the {len(top)} proteins with the smallest adjusted p in any '
                 f'comparison ({note}), clustered by the correlation of their profiles. '
                 'Columns: samples, grouped by condition (colour bar on top).\n'
                 f'Colour: the protein\'s abundance ({label} matrix) as a z-score across '
                 'samples, so red is above and blue below that protein\'s own mean (in '
                 'standard deviations); colours compare samples within a row, not proteins.')


def plot_step_enrich_dot(ctx):
    d = os.path.dirname(ctx.inp('enrich', 'stage.json'))
    summ = ctx.rec('enrich').get('summary', {}) or {}
    gsea = summ.get('analysis') == 'gsea'
    if summ.get('analysis') == 'sets':
        info = opt.read_json(os.path.join(d, 'set_enrich.json'), {}) or {}
        tables, titled = {}, {}
        for label in info.get('lists', []):
            f = (info.get('files') or {}).get(label)
            res = (summ.get('lists') or {}).get(label)
            tables[label] = pd.read_csv(os.path.join(d, f), sep='\t') if f else pd.DataFrame()
            if isinstance(res, str):
                titled[label] = res if len(res) < 80 else res[:77] + '…'
            elif not f:
                titled[label] = 'no terms'
        if not tables:
            titled[''] = 'No protein sets were tested'
        info = (f'One panel per protein set: the top {ctx.params["top_n"]} terms by adjusted p '
                'against the step\'s background.\nx: gene ratio, the fraction of the set\'s '
                'annotated proteins that carry the term. Dot size: proteins of the set with the '
                'term. Colour: -log10 adjusted p (brighter / yellow is more significant).')
        items = list(tables.items())
        for i in range(0, max(len(items), 1), 8):
            ctx.fig(plot_enrich_dot(dict(items[i:i + 8]), ctx.params['top_n'], titled),
                    f'enrich_dot{"" if i == 0 else f"_{i // 8 + 1}"}.png', 'Enrichment dot plot',
                    info=info)
        return
    # One panel per list the enrich step ran, in its order: a list with no
    # terms has no table, so it gets an empty panel rather than vanishing.
    names, notes = [], {}
    for key, res in (summ.get('comparisons') or {}).items():
        lists = [f'gsea_{key}'] if gsea else [f'enrich_{key}_up', f'enrich_{key}_down']
        names += lists
        if res == 'failed':
            notes.update({n: 'enrichment failed' for n in lists})
        elif not gsea and isinstance(res, dict):
            for side in ('up', 'down'):
                if not res.get(f'genes_{side}', 1):
                    notes[f'enrich_{key}_{side}'] = 'no proteins pass the cutoffs'
    for f in sorted(os.listdir(d)):
        if f.endswith('.tsv') and (f.startswith('enrich_') or f.startswith('gsea_')) \
                and f[:-4] not in names:
            names.append(f[:-4])
    dirs = _directions(ctx) if ctx.has('de') else {}

    def _title(n):
        if n == 'enrich_detected':
            return 'Detected proteins\nvs the whole proteome'
        side = None
        key = n[len('gsea_'):] if n.startswith('gsea_') else n[len('enrich_'):]
        if n.startswith('enrich_'):
            key, _, side = key.rpartition('_')
        dd = dirs.get(key) or _direction(key)
        if side in ('up', 'down'):
            return f'{key} {side}\nproteins {dd[side]}'
        return f'{key}\nNES > 0: {dd["up"]}'

    tables, titled = {}, {}
    for n in names:
        f = os.path.join(d, f'{n}.tsv')
        t = _title(n)
        tables[t] = pd.read_csv(f, sep='\t') if os.path.exists(f) else pd.DataFrame()
        if n in notes:
            titled[t] = notes[n]
    if summ.get('analysis') == 'detected' and 'enrich_detected' not in names:
        tables['Detected proteins\nvs the whole proteome'] = pd.DataFrame()
    if not tables:
        titled[''] = 'No DE comparisons were enriched'
    x = 'NES (normalised enrichment score)' if gsea else 'gene ratio'
    if summ.get('analysis') == 'detected':
        info = (f'The top {ctx.params["top_n"]} terms by adjusted p among the detected protein '
                'groups, tested against every annotated gene of the organism.\n'
                'x: gene ratio, the fraction of the detected proteins (with any annotation) '
                'that carry the term. Dot size: detected proteins with the term. Colour: '
                '-log10 adjusted p (brighter / yellow is more significant).')
    else:
        info = (f'One panel per list: the top {ctx.params["top_n"]} terms by adjusted p. Panel '
                'titles name the comparison and which proteins the list holds'
                + (' (an "up" list: proteins with a positive fold change; "down": negative).'
                   if not gsea else ' (for GSEA, what a positive NES means).') + '\n'
                + (f'x: {x}; > 0: the set is concentrated at the top of the ranking (the '
                   'proteins named in the panel title), < 0: at the bottom (the opposite side).'
                   if gsea else
                   f'x: {x}, the fraction of the list\'s annotated proteins that carry the term.')
                + '\nDot size: proteins in the list with the term' + (' (set size for GSEA)' if gsea
                                                                       else '')
                + '. Colour: -log10 adjusted p (brighter / yellow is more significant).')
    items = list(tables.items())
    for i in range(0, max(len(items), 1), 8):
        ctx.fig(plot_enrich_dot(dict(items[i:i + 8]), ctx.params['top_n'], titled),
                f'enrich_dot{"" if i == 0 else f"_{i // 8 + 1}"}.png', 'Enrichment dot plot',
                info=info)


def _rna_de_tables(ctx):
    info = opt.read_json(ctx.inp('rna_de', 'rna_contrasts.json'), {}) or {}
    return {k: pd.read_csv(ctx.inp('rna_de', f'rna_dea_{k}.tsv'), sep='\t', index_col=0,
                           dtype={'gene': str})
            for k in info.get('keys', [])}


def plot_step_rna_de_overlap(ctx):
    p = ctx.params
    ptabs, rtabs = _plot_de(ctx), _rna_de_tables(ctx)
    keys = [k for k in ptabs if k in rtabs]
    if not keys:
        raise ValueError(f'no comparison in both (protein: {", ".join(ptabs) or "none"}; RNA: '
                         f'{", ".join(rtabs) or "none"})')
    gmap = pd.read_csv(ctx.inp('rna', 'protein_symbols.csv'), index_col=0, dtype=str)
    crit = (f'top {p["top_n"]} by p' if p['criterion'] == 'top_n' else
            f'adj. p < {p["adj_p"]}' + (f', |log2 FC| ≥ {p["fc_min"]}' if p['fc_min'] else ''))
    rows, pairs, curves, shared = [], {}, {}, []
    for k in keys:
        pt, rt = ptabs[k], rtabs[k]
        dp = rna.gene_level_de(pt, gmap['key'].reindex(pt.index).to_numpy(),
                               pt['Coef.cond'] / np.log(2), pt['P.value.cond'],
                               pt['adj.P.Val.cond'])
        dr = rna.gene_level_de(rt, rna.gene_key(rt.index), rt['log2FC'], rt['P.Value'],
                               rt['adj.P.Val'])
        both = dp.index.intersection(dr.index)
        dp, dr = dp.loc[both], dr.loc[both]
        universe = set(both)
        pu, pdn = rna.select_de(dp, p['criterion'], p['adj_p'], p['fc_min'], p['top_n'])
        ru, rdn = rna.select_de(dr, p['criterion'], p['adj_p'], p['fc_min'], p['top_n'])
        for d, a, b in (('up', pu, ru), ('down', pdn, rdn), ('any', pu | pdn, ru | rdn)):
            rows.append({'comparison': k, 'direction': d, 'genes': len(both),
                         **rna.overlap_stats(a, b, universe)})
        sp, sr = pu | pdn, ru | rdn
        cat = pd.Series('neither', index=both)
        cat[list(sp - sr)] = 'protein only'
        cat[list(sr - sp)] = 'RNA only'
        cat[list(sp & sr)] = 'both'
        pairs[k] = pd.DataFrame({'protein_log2FC': dp['log2FC'], 'rna_log2FC': dr['log2FC'],
                                 'category': cat})
        curves[k] = rna.concordance_curve(dp, dr)
        for g in sorted(sp & sr):
            shared.append({'comparison': k, 'gene': g, 'protein_log2FC': dp.at[g, 'log2FC'],
                           'protein_adj_p': dp.at[g, 'adj'], 'rna_log2FC': dr.at[g, 'log2FC'],
                           'rna_adj_p': dr.at[g, 'adj'],
                           'same_direction': bool(np.sign(dp.at[g, 'log2FC'])
                                                  == np.sign(dr.at[g, 'log2FC']))})
    summary = pd.DataFrame(rows)
    ctx.table(summary, 'de_overlap_summary.tsv', 'DE overlap: protein vs RNA', index=False,
              caption=f'DE genes: {crit}, among genes measured in both. p: one-sided Fisher '
                      'test of the overlap.')
    ctx.table(pd.DataFrame(shared, columns=['comparison', 'gene', 'protein_log2FC',
                                            'protein_adj_p', 'rna_log2FC', 'rna_adj_p',
                                            'same_direction']),
              'de_shared_genes.tsv', 'Genes DE in both', index=False)
    ctx.plot(lambda: rna.plot_de_overlap_summary(summary, crit), 'de_overlap_rna.png',
             'DE genes: protein vs RNA',
             info=f'Left: per comparison and direction, genes DE ({crit}) in the protein data '
                  'only, in both, or in the RNA only (among genes measured in both). "up" / '
                  '"down" follow the sign of the fold change: '
                  + '; '.join(f'{k} up = {(_directions(ctx).get(k) or _direction(k))["up"]}'
                              for k in keys)
                  + '.\nRight: log2 odds ratio of the overlap (Fisher\'s exact test); > 0: '
                  'more shared genes than chance.')
    ctx.plot(lambda: rna.plot_de_fc_scatter(pairs, p['method']), 'de_fc_rna.png',
             'DE fold changes: protein vs RNA',
             info='One panel per comparison, one point per gene measured in both. x: RNA log2 '
                  'fold change; y: protein log2 fold change (same comparison, same sign). '
                  'Colour: where the gene is DE. Points along the diagonal change alike in '
                  'both.\n' + _sign_lines(ctx, keys, 'log2 FC'))
    ctx.plot(lambda: rna.plot_concordance(curves), 'de_concordance_rna.png',
             'Concordance at the top',
             caption='For each k, the fraction of the k smallest-p genes of one modality that '
                     'are also among the k smallest of the other (genes in both).')
    anyd = summary[summary['direction'] == 'any'].set_index('comparison')
    ctx.summary = {'criterion': crit, 'comparisons': {
        k: {'shared': int(anyd.at[k, 'shared']), 'protein': int(anyd.at[k, 'protein']),
            'rna': int(anyd.at[k, 'rna']), 'p': float(anyd.at[k, 'p'])} for k in anyd.index}}


def _enrich_tables(d, prefix):
    """{(comparison, 'up' | 'down' | 'gsea'): table} of an enrichment folder."""
    import re as _re
    out = {}
    for f in sorted(os.listdir(d)):
        m = _re.fullmatch(prefix + r'enrich_(.+)_(up|down)\.tsv', f)
        g = _re.fullmatch(prefix + r'gsea_(.+)\.tsv', f)
        if m:
            out[(m.group(1), m.group(2))] = pd.read_csv(os.path.join(d, f), sep='\t')
        elif g:
            out[(g.group(1), 'gsea')] = pd.read_csv(os.path.join(d, f), sep='\t')
    return out


def plot_step_rna_go_overlap(ctx):
    pdir = os.path.dirname(ctx.inp('enrich', opt.RECORD_FILE))
    rdir = os.path.dirname(ctx.inp('rna_de', opt.RECORD_FILE))
    keys_p = list((ctx.rec('enrich').get('summary') or {}).get('comparisons') or {})
    keys_r = (opt.read_json(os.path.join(rdir, 'rna_contrasts.json'), {}) or {}).get('keys', [])
    keys = [k for k in keys_p if k in keys_r]
    if not keys:
        raise ValueError('no comparison has both protein and RNA results')
    if not (ctx.rec('rna_de').get('summary') or {}).get('enrichment'):
        raise ValueError('the RNA DE step ran no enrichment (turn on "Enrichment as the '
                         'Enrichment step above")')
    ps = rna.term_sets(_enrich_tables(pdir, ''))
    rs = rna.term_sets(_enrich_tables(rdir, 'rna_'))
    rows, shared = [], []
    empty = pd.DataFrame(columns=['Description', 'padj'])
    for k in keys:
        for d in ('up', 'down'):
            a, b = ps.get((k, d), empty), rs.get((k, d), empty)
            both = a.index.intersection(b.index)
            union = a.index.union(b.index)
            rows.append({'comparison': k, 'direction': d, 'protein': len(a), 'rna': len(b),
                         'shared': len(both),
                         'jaccard': len(both) / len(union) if len(union) else np.nan})
            for t in both:
                shared.append({'comparison': k, 'direction': d, 'term': t,
                               'Description': a.at[t, 'Description'],
                               'protein_padj': float(a.at[t, 'padj']),
                               'rna_padj': float(b.at[t, 'padj'])})
    summary = pd.DataFrame(rows)
    if not summary['rna'].sum():
        en = ctx.rec('rna_de').get('summary', {}).get('enrichment') or {}
        print('  No significant RNA terms. Per comparison (RNA DE step): '
              + '; '.join(f'{k}: {v}' for k, v in en.items())
              + '. With gene lists of 0, loosen the Enrichment step\'s p / fold-change '
                'cutoffs; with lists but no terms, check its organism and the RNA DE log.')
    if not (summary['protein'].sum() or summary['rna'].sum()):
        raise ValueError('no significant terms for either the proteins or the RNA')
    shared = pd.DataFrame(shared, columns=['comparison', 'direction', 'term', 'Description',
                                           'protein_padj', 'rna_padj'])
    ctx.table(summary, 'go_overlap_summary.tsv', 'Enriched terms: protein vs RNA', index=False,
              caption='Significant terms (the Enrichment step\'s adjusted-p cutoff); GSEA terms '
                      'split by the sign of NES.')
    ctx.table(shared, 'go_shared_terms.tsv', 'Terms significant in both', index=False)
    ctx.plot(lambda: rna.plot_go_overlap(summary), 'go_overlap_rna.png',
             'Enriched terms: protein vs RNA')
    if len(shared):
        ctx.plot(lambda: rna.plot_shared_terms(shared, ctx.params['top_n']),
                 'go_shared_terms.png', 'Terms significant in both')
    ctx.summary = {'shared_terms': int(len(shared)),
                   'protein_terms': int(summary['protein'].sum()),
                   'rna_terms': int(summary['rna'].sum())}


# ---------------------------------------------------------------------------
# Localization, complexes, STRING
# ---------------------------------------------------------------------------

# Main compartments: GO cellular component terms; a protein is in one when it
# is annotated with the term or a term below it.
COMPARTMENTS = [
    ('GO:0005634', 'Nucleus'), ('GO:0005730', 'Nucleolus'), ('GO:0005694', 'Chromosome'),
    ('GO:0005829', 'Cytosol'), ('GO:0005856', 'Cytoskeleton'), ('GO:0005840', 'Ribosome'),
    ('GO:0005739', 'Mitochondrion'), ('GO:0005783', 'Endoplasmic reticulum'),
    ('GO:0005794', 'Golgi apparatus'), ('GO:0031410', 'Cytoplasmic vesicle'),
    ('GO:0005768', 'Endosome'), ('GO:0000323', 'Lysosome / vacuole'),
    ('GO:0005777', 'Peroxisome'), ('GO:0005811', 'Lipid droplet'),
    ('GO:0005886', 'Plasma membrane'), ('GO:0042995', 'Cell projection'),
    ('GO:0005576', 'Extracellular'),
]
_UNIPROT_ACC = re.compile(r'^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$')


def _accessions(group):
    """The UniProt accessions of a protein group (source prefix, sp|..| and
    isoform suffix removed), in order."""
    out = []
    for tok in str(group).split(';'):
        tok = strip_source(tok.strip())
        if '|' in tok:
            parts = tok.split('|')
            tok = parts[1] if len(parts) > 1 else parts[0]
        tok = re.sub(r'-\d+$', '', tok)
        if tok and tok not in out:
            out.append(tok)
    return out


def _de_lists(ctx, p):
    """{comparison: DE table with log2FC and list ('up' / 'down' / '')} for
    the kept proteins, the lists cut as in the Enrichment step."""
    kept = _kept_proteins(ctx, list(_qcmat(ctx).columns))
    out = {}
    for key, ldf in _dea_tables(ctx, kept).items():
        if 'Coef.cond' not in ldf.columns:
            continue
        t = pd.DataFrame(index=ldf.index)
        t['log2FC'] = ldf['Coef.cond'] / np.log(2)
        t['P.value'] = ldf['P.value.cond']
        t['adj.P.Val'] = ldf['adj.P.Val.cond'] if 'adj.P.Val.cond' in ldf else np.nan
        sig = t['P.value'] < p['pval_thresh']
        t['list'] = np.where(sig & (t['log2FC'] > p['fc_min']), 'up',
                             np.where(sig & (t['log2FC'] < -p['fc_min']), 'down', ''))
        out[key] = t
    return out


def _match_groups(groups, entries, genes):
    """(protein groups matched, entries matching none): each entry a protein
    group, a UniProt accession of one, or a gene (case ignored)."""
    gset = set(groups)
    by_acc, by_gene = {}, {}
    for g in groups:
        for a in _accessions(g):
            by_acc.setdefault(a.upper(), []).append(g)
        for x in str(genes.get(g, '')).split(';'):
            if x:
                by_gene.setdefault(x.upper(), []).append(g)
    hit, miss = [], []
    for e in entries:
        e = str(e).strip()
        if not e:
            continue
        m = ([e] if e in gset else by_acc.get(strip_source(e).upper())
             or by_gene.get(e.upper()) or [])
        hit += m
        if not m:
            miss.append(e)
    return list(dict.fromkeys(hit)), miss


def _scope_lists(ctx, p):
    """(mode, {list: table}) for the Localization and STRING steps. mode
    'de': the comparisons' up / down lists (_de_lists); 'detected': one list,
    every detected protein; 'subset': one list per protein set named and one
    ('selected') of the proteins named. Tables: indexed by the proteins the
    list is drawn from, with log2FC, P.value, adj.P.Val (NaN unless fc_from
    names a comparison) and list ('up' / 'down' / 'in' / '')."""
    mode = p.get('proteins') or 'de'
    if mode == 'de':
        return mode, _de_lists(ctx, p)
    kept = _kept_proteins(ctx, list(_qcmat(ctx).columns))
    base = pd.DataFrame({'log2FC': np.nan, 'P.value': np.nan, 'adj.P.Val': np.nan},
                        index=kept)
    key = (p.get('fc_from') or '').strip()
    if key:
        if not ctx.has('de'):
            raise ValueError(f'colouring by the fold change of {key} needs a '
                             'differential-abundance step above')
        tabs = _de_lists(ctx, dict(p, pval_thresh=0.0, fc_min=0.0))
        if key not in tabs:
            raise ValueError(f'no comparison {key} (comparisons: {", ".join(tabs) or "none"})')
        cols = ['log2FC', 'P.value', 'adj.P.Val']
        base[cols] = tabs[key].reindex(kept)[cols].to_numpy()
    if mode == 'detected':
        return mode, {'detected': base.assign(list='in')}
    known = _set_names(ctx)
    entries = [str(e).strip() for e in p.get('subset') or [] if str(e).strip()]
    lists = {}
    for name in (e for e in entries if e in known):
        m = _set_members(ctx, [name])
        lists[name] = base.assign(list=np.where(base.index.isin(m), 'in', ''))
        print(f'  {name}: {int(base.index.isin(m).sum())} detected protein groups')
    loose = [e for e in entries if e not in known]
    if loose:
        hit, miss = _match_groups(list(kept), loose, _protein_genes(ctx))
        if miss:
            print(f'  Warning: {len(miss)} of the proteins given match no detected protein '
                  f'group: {miss[:10]}{" ..." if len(miss) > 10 else ""}')
        lists['selected'] = base.assign(list=np.where(base.index.isin(hit), 'in', ''))
        print(f'  selected: {len(hit)} protein groups')
    if not lists:
        raise ValueError('give the protein sets or proteins to look at')
    return mode, lists


def _scope_title(mode, key, ctx, fc_from=''):
    """A plot title for one list of _scope_lists."""
    if mode == 'de':
        d = (_directions(ctx) if ctx.has('de') else {}).get(key) or _direction(key)
        return f'{key}\nup: {d["up"]}'
    name = 'All detected proteins' if key == 'detected' else key
    return name + (f'\ncolour: log2 FC of {fc_from}' if fc_from else '')


def _fisher_greater(a, b, c, d, alternative='greater'):
    """One-sided Fisher exact p for the 2x2 table [[a, b], [c, d]]."""
    from scipy.stats import fisher_exact
    return float(fisher_exact([[a, b], [c, d]], alternative=alternative)[1])


def _bh_adjust(p):
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        pv = p[ok]
        o = np.argsort(pv)
        r = pv[o] * len(pv) / np.arange(1, len(pv) + 1)
        r = np.minimum(np.minimum.accumulate(r[::-1])[::-1], 1)
        res = np.empty_like(pv)
        res[o] = r
        out[ok] = res
    return out


def _run_annotate_r(ctx, ids, organism, experimental=False):
    """DataFrame id, symbol, compartments (";"-joined names) from annotate.r."""
    import subprocess
    work = ctx.subdir('work')
    inp, comp, out = (os.path.join(work, f) for f in ('ids.csv', 'compartments.csv', 'annot.csv'))
    pd.DataFrame({'id': list(ids)}).to_csv(inp, index=False)
    pd.DataFrame(COMPARTMENTS, columns=['go', 'name']).to_csv(comp, index=False)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'annotate.r')
    r = subprocess.run([ctx.rscript, script, inp, comp, _ORGDB_MAP.get(organism, 'org.Hs.eg.db'),
                        out, '1' if experimental else '0'], capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr)
        err = r.stderr[r.stderr.rfind('Error'):] if 'Error' in r.stderr else r.stderr
        err = ' '.join(err.replace('Execution halted', '').split())
        raise RuntimeError(f'annotate.r failed (exit {r.returncode}): {err[-400:]}')
    return pd.read_csv(out, dtype=str, keep_default_na=False)


def _proteome_compartments(ctx, organism, experimental=False):
    """({compartment: genes of the organism in it}, genes with any compartment,
    genes in the proteome) from annotate.r's whole-proteome counts."""
    import subprocess
    work = ctx.subdir('work')
    inp, comp, out, prot = (os.path.join(work, f) for f in
                            ('none.csv', 'compartments.csv', 'none_annot.csv', 'proteome.csv'))
    pd.DataFrame({'id': []}).to_csv(inp, index=False)
    pd.DataFrame(COMPARTMENTS, columns=['go', 'name']).to_csv(comp, index=False)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'annotate.r')
    r = subprocess.run([ctx.rscript, script, inp, comp, _ORGDB_MAP.get(organism, 'org.Hs.eg.db'),
                        out, '1' if experimental else '0', prot], capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr)
        err = r.stderr[r.stderr.rfind('Error'):] if 'Error' in r.stderr else r.stderr
        raise RuntimeError(f'annotate.r (proteome) failed (exit {r.returncode}): '
                           f'{" ".join(err.split())[-400:]}')
    t = pd.read_csv(prot, keep_default_na=False)
    per = {str(n): int(g) for n, g in zip(t['name'], t['genes']) if str(n)}
    return per, int(t.loc[t['name'].astype(str) == '', 'genes'].iloc[0]), int(t['proteome'].iloc[0])


def _cache_dir(*parts):
    base = os.environ.get('PROTEOMEIO_CACHE') or os.path.join(
        os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'), 'proteomeio')
    d = os.path.join(base, *parts)
    os.makedirs(d, exist_ok=True)
    return d


COMPLEX_PORTAL = 'https://ftp.ebi.ac.uk/pub/databases/intact/complex/current/complextab/{taxid}.tsv'
COMPLEX_MAX_AGE = 90 * 86400


def _fetch_complex_portal(taxid):
    """Path of the Complex Portal table of a species: the cached copy, fetched
    again when older than COMPLEX_MAX_AGE (the old copy is kept if that fails)."""
    import urllib.request
    path = os.path.join(_cache_dir('complexportal'), f'{taxid}.tsv')
    fresh = os.path.exists(path) and time.time() - os.path.getmtime(path) < COMPLEX_MAX_AGE
    if not fresh:
        tmp = path + '.part'
        try:
            req = urllib.request.Request(COMPLEX_PORTAL.format(taxid=taxid),
                                         headers={'User-Agent': 'proteomeio'})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, 'wb') as f:
                shutil.copyfileobj(r, f)
            with open(tmp, encoding='utf-8') as f:
                if not f.readline().startswith('#Complex ac'):
                    raise ValueError('not a Complex Portal table')
            os.replace(tmp, path)
        except (OSError, ValueError) as exc:
            if os.path.exists(tmp):
                os.remove(tmp)
            if not os.path.exists(path):
                raise RuntimeError(f'could not download Complex Portal ({exc}); set a '
                                   'Complex Portal file instead') from exc
            print(f'  Complex Portal not refreshed ({exc}); using the cached copy')
    return path


def _read_complexes(path):
    """[(complex id, name, [subunit: [accessions]])] from a Complex Portal
    table: the expanded participant list (subcomplexes resolved), a
    "[A,B]" set being one subunit (any of its proteins); small molecules and
    RNAs left out."""
    t = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    col = ('Expanded participant list' if 'Expanded participant list' in t
           else 'Identifiers (and stoichiometry) of molecules in complex')
    out = []
    for _, r in t.iterrows():
        subs = []
        for tok in str(r[col]).split('|'):
            tok = re.sub(r'\(\d+\)$', '', tok.strip())
            accs = []
            for a in tok.strip('[]').split(','):
                a = re.sub(r'-(PRO_\d+|\d+)$', '', a.strip())
                if _UNIPROT_ACC.match(a) and a not in accs:
                    accs.append(a)
            if accs and accs not in subs:
                subs.append(accs)
        if subs:
            out.append((r['#Complex ac'], r['Recommended name'], subs))
    return out


def step_annotate(ctx):
    p = ctx.params
    mode, lists = _scope_lists(ctx, p)
    measured = sorted({g for t in lists.values() for g in t.index})
    if not measured:
        ctx.summary = {'comparisons': {}, 'note': 'no DE comparisons', 'mode': mode}
        return
    complexes, cnote = [], ''
    if p['complexes']:
        try:
            path = p['complex_file'] or _fetch_complex_portal(opt.TAXIDS[p['go_organism']])
            complexes = _read_complexes(path)
            print(f'  {len(complexes)} complexes in {os.path.basename(path)}')
        except Exception as exc:
            cnote = f'complexes skipped: {exc}'
            print(f'  {cnote}')
    # Against the whole proteome: all detected proteins, or chosen ones if asked.
    vs_proteome = mode == 'detected' or (mode == 'subset' and p.get('background') == 'proteome')
    prot = (_proteome_compartments(ctx, p['go_organism'], p['evidence'] == 'experimental')
            if vs_proteome or (mode == 'detected' and complexes) else None)
    # Gene symbols and compartments: the measured groups and every complex subunit.
    sub_accs = sorted({a for _, _, subs in complexes for s in subs for a in s})
    groups_ids = [';'.join(_accessions(g)) or str(g) for g in measured]
    ann = _run_annotate_r(ctx, groups_ids + sub_accs, p['go_organism'],
                          p['evidence'] == 'experimental')
    ann = ann.drop_duplicates('id').set_index('id')
    dia_genes = _protein_genes(ctx)
    sym_of = {}
    for g, i in zip(measured, groups_ids):
        s = ann['symbol'].get(i, '') if i in ann.index else ''
        sym_of[g] = s or str(dia_genes.get(g, '')).split(';')[0]
    acc_sym = {a: ann['symbol'].get(a, '') for a in sub_accs if a in ann.index}
    comps = {g: [c for c in (ann['compartments'].get(i, '') if i in ann.index else '').split(';') if c]
             for g, i in zip(measured, groups_ids)}
    pc = pd.DataFrame({'Protein.Group': measured, 'gene': [sym_of[g] for g in measured],
                       'compartments': [';'.join(comps[g]) for g in measured]})
    ctx.table(pc, 'protein_compartments.tsv', 'Compartments of the measured proteins',
              index=False, item=('protein', 'Protein.Group'),
              caption='GO cellular component, rolled up to main compartments.',
              info='compartments: the main compartments (GO cellular component terms) the '
                   'protein is annotated to, directly or through a more specific term; '
                   'blank: none of them, or the protein did not map to a gene of the '
                   f'organism\'s OrgDb. Evidence: {p["evidence"]}.')
    names = [n for _, n in COMPARTMENTS]
    sides = ('up', 'down') if mode == 'de' else ('in',)
    summ = {}
    acc_group = {}
    for g in measured:
        for a in _accessions(g):
            acc_group.setdefault(a, g)
    for key, t in lists.items():
        res = {}
        # Compartments: each list against the measured proteins with any
        # compartment, or against the organism's genes with any.
        annotated = [g for g in t.index if comps.get(g)]
        rows = []
        for side in sides:
            lst = [g for g in annotated if t.at[g, 'list'] == side]
            for c in names:
                a = sum(1 for g in lst if c in comps[g])
                n = len(lst)
                if prot is not None and vs_proteome:
                    K, N = prot[0].get(c, 0), prot[1]
                else:
                    K, N = sum(1 for g in annotated if c in comps[g]), len(annotated)
                ok = n and K and N >= max(n, K)
                fold = (a / n) / (K / N) if ok else np.nan
                d_ = max(N - K - n + a, 0)
                pv = _fisher_greater(a, n - a, max(K - a, 0), d_) if ok else np.nan
                pf = _fisher_greater(a, n - a, max(K - a, 0), d_, 'less') if ok else np.nan
                row = {'compartment': c, 'list': side, 'in_list': a, 'list_size': n}
                if mode == 'de':
                    row.update(in_measured=K, measured=N)
                else:
                    row.update(in_background=K, background_size=N,
                               background='proteome' if vs_proteome else 'detected')
                row.update({'log2_enrichment': np.log2(fold) if fold and np.isfinite(fold)
                            and fold > 0 else (-np.inf if fold == 0 else np.nan),
                            'p_more': pv, 'p_fewer': pf,
                            'genes': ';'.join(sorted(sym_of[g] or g for g in lst
                                                     if c in comps[g]))})
                rows.append(row)
        ct = pd.DataFrame(rows)
        for side in sides:
            m = ct['list'] == side
            ct.loc[m, 'adj_p_more'] = _bh_adjust(ct.loc[m, 'p_more'])
            ct.loc[m, 'adj_p_fewer'] = _bh_adjust(ct.loc[m, 'p_fewer'])
        if mode == 'de':
            d = _directions(ctx).get(key) or _direction(key)
            cap = f'up: proteins {d["up"]}; down: proteins {d["down"]}.'
            bg = ('in_measured / measured: the same among all measured proteins.')
        else:
            d = None
            what = 'all detected proteins' if key == 'detected' else f'the proteins of {key}'
            cap = (f'list "in": {what}, against '
                   + ('the whole proteome (the organism\'s genes with a UniProt entry).'
                      if vs_proteome else 'all detected proteins.'))
            bg = ('in_background / background_size: the same among the '
                  + ('organism\'s genes (UniProt entries) with any compartment.'
                     if vs_proteome else 'detected proteins with any compartment.'))
        ctx.table(ct, f'compartments_{key}.tsv', f'Compartments: {key}', index=False,
                  caption=cap,
                  info='One row per compartment and list. in_list / list_size: proteins of '
                       'the list in the compartment / in the list (proteins with any '
                       f'compartment only). {bg} log2_enrichment: log2 of the first fraction '
                       'over the second. p_more / p_fewer: one-sided Fisher tests for more / '
                       'fewer than expected; adj_: Benjamini-Hochberg within the list.')
        for side in sides:
            res[f'compartments_{side}'] = int(((ct['list'] == side)
                                               & (ct['adj_p_more'] < 0.05)).sum())
        # Complexes.
        if complexes:
            crow, mrow = [], []
            nl = {s: int((t['list'] == s).sum()) for s in sides}
            N = len(t)
            # All detected: each complex's measured subunits against the
            # fraction of the proteome detected (binomial).
            frac = (len(t) / prot[2] if mode == 'detected' and prot is not None and prot[2]
                    else None)
            for cid, cname, subs in complexes:
                sg = []
                for accs in subs:
                    g = next((acc_group[a] for a in accs if acc_group.get(a) in t.index), None)
                    sg.append(g)
                meas = [g for g in sg if g is not None]
                if len(set(meas)) < p['min_measured']:
                    continue
                um = list(dict.fromkeys(meas))
                cnt = {s: sum(1 for g in um if t.at[g, 'list'] == s) for s in sides}
                if mode == 'detected':
                    from scipy.stats import binom
                    k_ = min(len(um), len(subs))
                    pv = {'in': float(binom.sf(k_ - 1, len(subs), min(frac, 1.0)))
                          if frac else np.nan}
                else:
                    pv = {s: (_fisher_greater(cnt[s], len(um) - cnt[s], nl[s] - cnt[s],
                                              N - len(um) - nl[s] + cnt[s]) if nl[s] else np.nan)
                          for s in sides}
                fc = t.loc[um, 'log2FC']
                row = {'complex': cid, 'name': cname, 'subunits': len(subs),
                       'measured': len(um)}
                if mode == 'de':
                    row.update(up=cnt['up'], down=cnt['down'])
                else:
                    row.update(in_list=cnt['in'])
                row.update(mean_log2FC=float(fc.mean()), median_log2FC=float(fc.median()))
                row.update({f'p_{s}': pv[s] for s in sides})
                crow.append(row)
                for i, (accs, g) in enumerate(zip(subs, sg)):
                    mrow.append({'complex': cid, 'name': cname, 'subunit': i + 1,
                                 'accessions': ';'.join(accs),
                                 'gene': (sym_of.get(g) if g else '') or next(
                                     (acc_sym[a] for a in accs if acc_sym.get(a)), accs[0]),
                                 'Protein.Group': g or '', 'measured': g is not None,
                                 'log2FC': t.at[g, 'log2FC'] if g else np.nan,
                                 'P.value': t.at[g, 'P.value'] if g else np.nan,
                                 'list': t.at[g, 'list'] if g else ''})
            if crow:
                cx = pd.DataFrame(crow)
                for s_ in sides:
                    cx[f'adj_p_{s_}'] = _bh_adjust(cx[f'p_{s_}'])
                cx['best_adj_p'] = cx[[f'adj_p_{s_}' for s_ in sides]].min(axis=1)
                if mode == 'de':
                    cx = cx.sort_values(['best_adj_p', 'mean_log2FC'],
                                        key=lambda v: v if v.name == 'best_adj_p' else -v.abs())
                else:
                    cx['fraction'] = cx['in_list'] / cx['subunits']
                    cx = cx.sort_values(['best_adj_p', 'fraction', 'in_list'],
                                        ascending=[True, False, False])
                if mode == 'de':
                    cinfo = ('up / down: measured subunits in the up / down lists. p_up / p_down: '
                             'one-sided Fisher tests for more subunits in the list than expected '
                             'from the list\'s size')
                    ccap = (f'Complexes with at least {p["min_measured"]} subunits measured; '
                            f'up: proteins {d["up"]}.')
                elif mode == 'detected':
                    cinfo = ('in_list: subunits detected; fraction: of all subunits. p_in: '
                             'binomial test for more subunits detected than expected from the '
                             f'fraction of the proteome detected ({frac:.3f})' if frac else
                             'in_list: subunits detected; fraction: of all subunits')
                    ccap = (f'Complexes with at least {p["min_measured"]} subunits detected, '
                            'the best covered first.')
                else:
                    cinfo = ('in_list: measured subunits in the list; fraction: of all subunits. '
                             'p_in: one-sided Fisher test for more subunits in the list than '
                             'expected from the list\'s size among the detected proteins')
                    ccap = (f'Complexes with at least {p["min_measured"]} subunits measured; '
                            f'list: {key}.')
                ctx.table(cx, f'complexes_{key}.tsv', f'Complexes: {key}', index=False,
                          caption=ccap,
                          info='complex, name: Complex Portal. subunits: in the complex; '
                               'measured: subunits measured here (a subunit given as a set '
                               f'of alternatives counts once). {cinfo}; adj_: '
                               'Benjamini-Hochberg across complexes. mean_ / median_log2FC: '
                               'over the measured subunits (blank without a comparison).')
                ctx.table(pd.DataFrame(mrow), f'complex_members_{key}.tsv',
                          f'Complex subunits: {key}', index=False,
                          item=('protein', 'Protein.Group'),
                          info='One row per subunit of each complex listed: its UniProt '
                               'accessions (several: alternatives), gene, the protein group '
                               'measuring it (blank: not measured), its fold change and the '
                               'list it is in.')
                res['complexes'] = int(len(cx))
                res['complexes_changed'] = int((cx['best_adj_p'] < 0.05).sum())
        summ[key] = res
        print(f'  {key}: {res}')
    shutil.rmtree(os.path.join(ctx.dir, 'work'), ignore_errors=True)
    ctx.summary = {'comparisons': summ, 'proteins': len(measured), 'mode': mode,
                   'fc_from': (p.get('fc_from') or '').strip() if mode != 'de' else '',
                   'with_compartment': int(sum(1 for g in measured if comps[g])),
                   'complexes_known': len(complexes), 'evidence': p['evidence']}
    if prot is not None:
        ctx.summary['proteome'] = {'genes': prot[2], 'with_compartment': prot[1]}
    if cnote:
        ctx.summary['note'] = cnote


STRING_API = 'https://string-db.org/api'


def _string_api(method, data, fmt='tsv'):
    """POST to the STRING API; rows as a DataFrame (json: the parsed value)."""
    import io
    import urllib.parse
    import urllib.request
    body = urllib.parse.urlencode(dict(data, caller_identity='proteomeio')).encode()
    err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(f'{STRING_API}/{fmt}/{method}', data=body,
                                         headers={'User-Agent': 'proteomeio'})
            with urllib.request.urlopen(req, timeout=120) as r:
                text = r.read().decode('utf-8')
            time.sleep(1)  # STRING asks for a second between calls
            if fmt == 'json':
                return json.loads(text)
            return pd.read_csv(io.StringIO(text), sep='\t', dtype=str) if text.strip() else pd.DataFrame()
        except OSError as exc:
            err = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f'STRING ({STRING_API}) could not be reached: {err}')


def step_string_network(ctx):
    p = ctx.params
    taxid = opt.TAXIDS[p['go_organism']]
    mode, lists = _scope_lists(ctx, p)
    dia_genes = _protein_genes(ctx)
    abundance = None
    if mode != 'de':
        # The most abundant first: mean log abundance over the QC matrix's runs.
        q = _qcmat(ctx)
        abundance = q.fillna(np.nanmin(q.to_numpy(float))).mean(axis=0)
    chosen, total = {}, {}
    for key, t in lists.items():
        sel = t[t['list'] != '']
        total[key] = len(sel)
        if abundance is None:
            sel = sel.sort_values('P.value')
        else:
            sel = sel.loc[abundance.reindex(sel.index).sort_values(ascending=False).index]
        sel = sel.head(p['max_proteins'])
        if len(sel):
            chosen[key] = sel
    if not chosen:
        ctx.summary = {'comparisons': {}, 'mode': mode,
                       'note': 'no proteins pass the cutoffs' if mode == 'de'
                       else 'no proteins in the lists'}
        return
    groups = sorted({g for t in chosen.values() for g in t.index})
    query = {g: (_accessions(g) or [str(g)])[0] for g in groups}
    ids = pd.concat([_string_api('get_string_ids', {
        'identifiers': '\r'.join(chunk), 'species': taxid, 'limit': 1, 'echo_query': 1})
        for chunk in (list(query.values())[i:i + 500] for i in range(0, len(query), 500))],
        ignore_index=True)
    sid = {}
    if not ids.empty:
        ids = ids.drop_duplicates('queryItem').set_index('queryItem')
        for g, q in query.items():
            if q in ids.index:
                sid[g] = (ids.at[q, 'stringId'], ids.at[q, 'preferredName'])
    try:
        version = _string_api('version', {}, fmt='json')[0].get('string_version', '')
    except Exception:
        version = ''
    summ = {}
    for key, t in chosen.items():
        mapped = [g for g in t.index if g in sid]
        edges = pd.DataFrame()
        if len(mapped) >= 2:
            edges = _string_api('network', {
                'identifiers': '\r'.join(sid[g][0] for g in mapped), 'species': taxid,
                'required_score': p['required_score'], 'network_type': p['network_type']})
        group_of = {sid[g][0]: g for g in mapped}
        if not edges.empty:
            edges = edges[edges['stringId_A'].isin(group_of) & edges['stringId_B'].isin(group_of)]
            edges = edges.drop_duplicates(['stringId_A', 'stringId_B'])
        deg = pd.Series(0, index=mapped)
        for col in ('stringId_A', 'stringId_B'):
            if not edges.empty:
                deg = deg.add(edges[col].map(group_of).value_counts(), fill_value=0)
        nodes = pd.DataFrame({
            'Protein.Group': list(t.index),
            'name': [sid[g][1] if g in sid else str(dia_genes.get(g, '')).split(';')[0] or g
                     for g in t.index],
            'string_id': [sid[g][0] if g in sid else '' for g in t.index],
            'log2FC': t['log2FC'].values, 'P.value': t['P.value'].values,
            'adj.P.Val': t['adj.P.Val'].values, 'list': t['list'].values,
            'degree': [int(deg.get(g, 0)) for g in t.index]})
        if mode == 'de':
            d = _directions(ctx).get(key) or _direction(key)
            ncap = (f'The up / down proteins (up: {d["up"]}), at most {p["max_proteins"]}, '
                    'the most significant first.')
        else:
            what = 'detected proteins' if key == 'detected' else f'proteins of {key}'
            ncap = (f'The {len(t)} most abundant {what}' if total[key] > len(t)
                    else f'The {len(t)} {what}') + '.'
        ctx.table(nodes, f'string_{key}_nodes.tsv', f'STRING proteins: {key}', index=False,
                  item=('protein', 'Protein.Group'),
                  caption=ncap,
                  info='name: STRING\'s preferred name. string_id: blank when STRING does not '
                       'know the protein (it then has no interactions). degree: interactions '
                       f'with the other proteins here at score ≥ {p["required_score"]}.')
        e = pd.DataFrame()
        if not edges.empty:
            e = pd.DataFrame({'group_a': edges['stringId_A'].map(group_of).values,
                              'group_b': edges['stringId_B'].map(group_of).values,
                              'name_a': edges['preferredName_A'].values,
                              'name_b': edges['preferredName_B'].values})
            for c in ('score', 'nscore', 'fscore', 'pscore', 'ascore', 'escore', 'dscore',
                      'tscore'):
                if c in edges:
                    e[c] = pd.to_numeric(edges[c], errors='coerce').values
        else:
            e = pd.DataFrame(columns=['group_a', 'group_b', 'name_a', 'name_b', 'score'])
        ctx.table(e, f'string_{key}_edges.tsv', f'STRING interactions: {key}', index=False,
                  caption=f'{p["network_type"].capitalize()} network, score ≥ '
                          f'{p["required_score"] / 1000:g}.',
                  info='One row per interaction. score: STRING combined score (0-1). The '
                       'evidence channels: nscore neighbourhood, fscore gene fusion, pscore '
                       'phylogenetic profile, ascore co-expression, escore experiments, '
                       'dscore databases, tscore text mining.')
        summ[key] = {'proteins': int(len(t)), 'in_string': len(mapped), 'edges': int(len(e))}
        if total[key] > len(t):
            summ[key]['of'] = int(total[key])
        print(f'  {key}: {summ[key]}')
    ctx.summary = {'comparisons': summ, 'string_version': version, 'species': taxid,
                   'mode': mode, 'fc_from': (p.get('fc_from') or '').strip() if mode != 'de' else '',
                   'network_type': p['network_type'], 'required_score': p['required_score']}


def _annot_lists(ctx, prefix):
    """{comparison: table} of the annotate node's <prefix>_<key>.tsv files."""
    d = os.path.dirname(ctx.inp('annot', 'stage.json'))
    keys = list((ctx.rec('annot').get('summary', {}) or {}).get('comparisons', {}))
    out = {}
    for k in keys:
        f = os.path.join(d, f'{prefix}_{k}.tsv')
        if os.path.exists(f):
            out[k] = pd.read_csv(f, sep='\t')
    return out


def _annot_mode(ctx, art):
    summ = ctx.rec(art).get('summary', {}) or {}
    return summ.get('mode') or 'de', summ.get('fc_from') or ''


def plot_step_compartments(ctx):
    tabs = _annot_lists(ctx, 'compartments')
    mode, fc_from = _annot_mode(ctx, 'annot')
    titles = {k: _scope_title(mode, k, ctx) for k in tabs}
    if mode == 'de':
        info = ('One panel per comparison; one row per compartment. Bars: log2 of how much '
                'more common the compartment is among the up (blue) / down (orange) proteins '
                'than among all measured proteins with a compartment (0: as expected).')
    else:
        bg = next((str(t['background'].iloc[0]) for t in tabs.values()
                   if 'background' in t and len(t)), 'detected')
        info = ('One panel per list; one row per compartment. Bars: log2 of how much more '
                'common the compartment is among the list\'s proteins than among '
                + ('all genes of the organism (UniProt entries)' if bg == 'proteome'
                   else 'all detected proteins') + ' with a compartment (0: as expected).')
    for i, chunk in enumerate([list(tabs)[j:j + 6] for j in range(0, max(len(tabs), 1), 6)]):
        ctx.plot(lambda c=chunk: plot_compartments({k: tabs[k] for k in c},
                                                   {k: titles[k] for k in c}),
                 f'compartments{"" if i == 0 else f"_{i + 1}"}.png', 'Compartments',
                 info=info + ' * adjusted p < 0.05, ** < 0.01 (one-sided Fisher, more or fewer '
                             'than expected). Numbers: proteins of the list in the '
                             'compartment.')


def plot_step_complexes(ctx):
    d = os.path.dirname(ctx.inp('annot', 'stage.json'))
    cx = _annot_lists(ctx, 'complexes')
    mode, fc_from = _annot_mode(ctx, 'annot')
    if not cx:
        note = (ctx.rec('annot').get('summary', {}) or {}).get('note', '')
        ctx.plot(lambda: plot_complexes(None, None, 0, note or 'No complexes with enough '
                                        'measured subunits'), 'complexes.png', 'Complex subunits')
        return
    for k, t in cx.items():
        f = os.path.join(d, f'complex_members_{k}.tsv')
        m = pd.read_csv(f, sep='\t', dtype={'Protein.Group': str}, keep_default_na=False,
                        na_values=['']) if os.path.exists(f) else pd.DataFrame()
        title = _scope_title(mode, k, ctx, fc_from)
        if mode == 'de':
            info = ('One row per complex: those with the smallest adjusted p for more subunits '
                    'up or down than expected first. One dot per subunit, coloured by its log2 '
                    'fold change (red: up, blue: down); hollow grey: not measured; a black '
                    'ring: in the up / down list. Right: measured / all subunits, and the '
                    'subunits up / down.')
        else:
            info = ('One row per complex: those with the smallest adjusted p for more subunits '
                    + ('detected' if mode == 'detected' else 'in the list')
                    + ' than expected first. One dot per subunit'
                    + (f', coloured by its log2 fold change in {fc_from} (red: up, blue: down)'
                       if fc_from else ', filled: measured')
                    + '; hollow grey: not measured; a black ring: in the list. Right: '
                      'measured / all subunits, and the subunits in the list.')
        ctx.plot(lambda t=t, m=m, title=title: plot_complexes(t, m, ctx.params['top_n'],
                                                              title=title),
                 f'complexes_{k}.png', f'Complex subunits: {k}', info=info)


def plot_step_string(ctx):
    d = os.path.dirname(ctx.inp('string', 'stage.json'))
    summ = (ctx.rec('string').get('summary', {}) or {})
    keys = list(summ.get('comparisons', {}))
    mode, fc_from = summ.get('mode') or 'de', summ.get('fc_from') or ''
    if not keys:
        ctx.plot(lambda: plot_string_network(None, None, 0, summ.get('note', 'No proteins')),
                 'string.png', 'STRING network')
        return
    for k in keys:
        nf, ef = (os.path.join(d, f'string_{k}_{w}.tsv') for w in ('nodes', 'edges'))
        if not os.path.exists(nf):
            continue
        nodes = pd.read_csv(nf, sep='\t', dtype={'Protein.Group': str})
        edges = pd.read_csv(ef, sep='\t', dtype={'group_a': str, 'group_b': str}) \
            if os.path.exists(ef) else pd.DataFrame()
        title = _scope_title(mode, k, ctx, fc_from)
        if mode == 'de':
            title = title.replace('\nup: ', '\nred: ')
        ctx.plot(lambda n=nodes, e=edges, title=title: plot_string_network(
            n, e, ctx.params['label_max'], title=title),
                 f'string_{k}.png', f'STRING network: {k}',
                 caption=f'STRING {summ.get("string_version", "")}, {summ.get("network_type", "")} '
                         f'network, score ≥ {summ.get("required_score", "")}.',
                 info='Proteins with at least one interaction; colour: log2 fold change (red '
                      'up, blue down; one colour when there is none); size: interactions; '
                      'line width: STRING score. Layout: '
                      'force-directed (connected proteins close together). Proteins without '
                      'interactions are counted below the plot.')


STEP_FUNCS = {
    'read': step_read, 'channel_norm': step_channel_norm, 'channel_split': step_channel_split,
    'precursor_filter': step_precursor_filter, 'peptide_filter': step_peptide_filter,
    'contaminants': step_contaminants, 'protein_select': step_protein_select,
    'protein_sets': step_protein_sets,
    'samples': step_samples, 'run_filter': step_run_filter,
    'run_cut': step_run_cut, 'qc_matrix': step_qc_matrix, 'outlier_qc': step_outlier_qc,
    'feature_cut': step_feature_cut, 'normalize': step_normalize, 'quant': step_quant,
    'de_fit': step_de_fit, 'correct': step_correct, 'enrich': step_enrich,
    'cluster_profiles': step_cluster_profiles, 'rna_load': step_rna_load,
    'rna_corr': step_rna_corr, 'rna_de': step_rna_de,
    'turnover_fit': step_turnover_fit, 'growth_rate': step_growth_rate,
    'turnover_rates': step_turnover_rates,
    'plot_ids': plot_step_ids, 'plot_quantities': plot_step_quantities,
    'plot_set_counts': plot_step_set_counts, 'plot_set_heatmap': plot_step_set_heatmap,
    'plot_set_summary': plot_step_set_summary, 'plot_set_enrich': plot_step_set_enrich,
    'set_enrich': step_set_enrich,
    'plot_pg_counts': plot_step_pg_counts, 'plot_pg_hist': plot_step_pg_hist,
    'plot_id_depth': plot_step_id_depth, 'plot_missingness': plot_step_missingness,
    'plot_missing_vs_intensity': plot_step_missing_vs_intensity, 'plot_cv': plot_step_cv,
    'plot_rank_abundance': plot_step_rank_abundance, 'plot_sample_corr': plot_step_sample_corr,
    'plot_runs_per_protein': plot_step_runs_per_protein, 'plot_quant_qc': plot_step_quant_qc,
    'plot_id_overlap': plot_step_id_overlap,
    'plot_pca': plot_step_pca, 'plot_mds': plot_step_mds, 'plot_volcano': plot_step_volcano,
    'plot_pval_hist': plot_step_pval_hist, 'plot_ma': plot_step_ma,
    'plot_se_trend': plot_step_se_trend, 'plot_de_overlap': plot_step_de_overlap,
    'plot_de_heatmap': plot_step_de_heatmap, 'plot_enrich_dot': plot_step_enrich_dot,
    'plot_rna_de_overlap': plot_step_rna_de_overlap,
    'plot_rna_go_overlap': plot_step_rna_go_overlap,
    'annotate': step_annotate, 'string_network': step_string_network,
    'plot_compartments': plot_step_compartments, 'plot_complexes': plot_step_complexes,
    'plot_string': plot_step_string,
}
assert set(STEP_FUNCS) == set(opt.STEP_IDS), set(opt.STEP_IDS) ^ set(STEP_FUNCS)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def _hidden(tree, config):
    """Nodes in hidden branches (config ui.hidden: subtree roots)."""
    roots = set(((config.get('ui') or {}).get('hidden')) or [])
    out = set()
    for nid in tree['order']:
        p = tree['nodes'][nid]['parent']
        if nid in roots or (p in out):
            out.add(nid)
    return out


def _targets(tree, config, nodes, through):
    """(target node ids, forced ids) of a run request."""
    tn = tree['nodes']
    plots_of = lambda nid: [c for c in tn[nid]['children'] if tn[c]['kind'] == 'plot']  # noqa
    if nodes:
        for nid in nodes:
            if nid not in tn:
                raise ValueError(f'unknown node {nid!r}')
        targets = []
        for nid in nodes:
            targets += [nid] + plots_of(nid)
        return targets, set(targets)
    if through:
        if through not in tn:
            raise ValueError(f'unknown node {through!r}')
        return [through] + plots_of(through), set()
    hidden = _hidden(tree, config)
    return [nid for nid in tree['order'] if nid not in hidden], set()


def run(out, *, nodes=None, through=None, force=False, config=None, rscript='Rscript',
        stages=None, adapt=False):
    """Run the analysis in *out* (``OUT/analysis.json``, or *config*, which is
    then written there).

    nodes   : node ids to run even if current (with their plots); anything
              they read that is not current runs first.
    through : run what is not current up to and including this node.
    Neither : every node not current (except hidden branches).
    stages  : step ids: every node of those steps (as *nodes*).
    force   : rerun every node in the plan.
    adapt   : once the report is read, switch a workflow without a channel
              split to the multiplexed default when the report is multiplexed
              (for analyses set up before the report existed).
    A node that fails stops the nodes reading it; independent ones still run.
    """
    os.makedirs(os.path.join(out, opt.NODES_DIR), exist_ok=True)
    cfg_path = os.path.join(out, opt.CONFIG_FILE)
    if config is not None:
        opt.write_json(cfg_path, config)
    config = opt.read_json(cfg_path)
    if config is None:
        raise ValueError(f'no {opt.CONFIG_FILE} in {out}')
    if opt.is_v1(config):
        raise ValueError('version-1 analysis config; convert it (options.py migrate) first')
    tree, keys, _ = opt.resolved_tree(out, config)
    if stages:
        nodes = list(nodes or []) + [nid for nid in tree['order']
                                     if tree['nodes'][nid]['step'] in stages]
    targets, forced = _targets(tree, config, nodes, through)
    run_path = os.path.join(out, opt.NODES_DIR, opt.RUN_FILE)
    index_path = os.path.join(out, opt.NODES_DIR, opt.INDEX_FILE)
    index = opt.read_json(index_path) or {}
    state = {'started': _now(), 'job_id': os.environ.get('SLURM_JOB_ID', ''),
             'requested': {'nodes': list(nodes or []), 'through': through or '',
                           'force': bool(force)},
             'state': 'running', 'nodes': {}}
    done, failed = set(), set()

    def plan():
        p = [nid for nid in opt.upstream_closure(tree, targets) if nid not in done]
        return [nid for nid in p if tree['nodes'][nid]['active']]

    state['plan'] = plan()
    opt.write_json(run_path, state)
    print(f'Nodes: {" ".join(state["plan"])}', flush=True)
    while True:
        todo = plan()
        if not todo:
            break
        nid = todo[0]
        done.add(nid)
        n = tree['nodes'][nid]
        tag = f'[node {nid} {n["step"]}]'
        key = keys.get(nid)
        if n['error'] or key is None:
            why = n['error'] or 'reads a step that cannot run'
            print(f'{tag} cannot run: {why}', flush=True)
            state['nodes'][nid] = {'state': 'invalid', 'key': key, 'error': why}
            failed.add(nid)
            continue
        bad = [p for p in n['providers'].values() if p in failed]
        if bad:
            print(f'{tag} blocked ({", ".join(bad)} failed)', flush=True)
            state['nodes'][nid] = {'state': 'blocked', 'key': key,
                                   'error': f'reads {", ".join(bad)}, which failed'}
            failed.add(nid)
            opt.write_json(run_path, state)
            continue
        current = os.path.exists(os.path.join(opt.node_dir(out, n['step'], key),
                                              opt.RECORD_FILE))
        if current and not force and nid not in forced:
            print(f'{tag} current', flush=True)
            state['nodes'][nid] = {'state': 'current', 'key': key}
            index[nid] = {'step': n['step'], 'key': key}
        else:
            ok = _run_node(out, tree, keys, nid, rscript, state, run_path)
            if ok:
                index[nid] = {'step': n['step'], 'key': key}
            else:
                failed.add(nid)
        opt.write_json(index_path, index)
        if n['step'] == 'read' and nid not in failed:
            # Whether the report is multiplexed decides which steps apply.
            tree, keys, mx = opt.resolved_tree(out, config)
            if adapt and opt.needs_adapting(tree, mx):
                print('Multiplexed report: switching to the multiplexed workflow', flush=True)
                config = opt.adapt_template(config, multiplexed=True)
                opt.write_json(cfg_path, config)
                tree, keys, _ = opt.resolved_tree(out, config)
                done = {x for x in done if x in tree['nodes']}
                index = {}
            targets, forced = _targets(tree, config, nodes, through)
    state.update(state='failed' if failed else 'done', finished=_now())
    opt.write_json(run_path, state)
    print('Done.' if not failed else f'Finished with problems: {", ".join(sorted(failed))}',
          flush=True)
    return state


def _run_node(out, tree, keys, nid, rscript, state, run_path):
    n = tree['nodes'][nid]
    sid, key = n['step'], keys[nid]
    final = opt.node_dir(out, sid, key)
    work = f'{final}.new'
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    t0 = time.time()
    state['nodes'][nid] = {'state': 'running', 'key': key, 'started': _now()}
    opt.write_json(run_path, state)
    print(f'[node {nid} {sid}] running', flush=True)
    ctx = StageContext(out, tree, keys, nid, work, rscript)
    try:
        STEP_FUNCS[sid](ctx)
    except Exception as exc:
        plt.close('all')
        tb = traceback.format_exc()
        print(tb, flush=True)
        state['nodes'][nid].update(state='failed', finished=_now(),
                                   error=f'{type(exc).__name__}: {exc}', traceback=tb[-4000:])
        opt.write_json(run_path, state)
        shutil.rmtree(work, ignore_errors=True)
        print(f'[node {nid} {sid}] failed: {exc}', flush=True)
        return False
    plt.close('all')
    reads = {a: (keys[p] if p else None) for a, p in n['providers'].items()}
    rec = {'node': nid, 'step': sid, 'key': key, 'params': n['params'], 'reads': reads,
           'finished': _now(), 'seconds': round(time.time() - t0, 1),
           'summary': dict(ctx.summary, **({'skipped_plots': ctx.skipped} if ctx.skipped else {})),
           'manifest': ctx.manifest()}
    opt.write_json(os.path.join(work, opt.RECORD_FILE), rec)
    old = f'{final}.old'
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(final):
        os.rename(final, old)
    os.rename(work, final)
    shutil.rmtree(old, ignore_errors=True)
    state['nodes'][nid].update(state='done', finished=rec['finished'], seconds=rec['seconds'])
    opt.write_json(run_path, state)
    print(f'[node {nid} {sid}] done in {rec["seconds"]:.0f} s', flush=True)
    return True


# ---------------------------------------------------------------------------
# Results as Python objects (the run_pipeline return value)
# ---------------------------------------------------------------------------

def load_results(out):
    """Assemble finished node outputs into :func:`run_pipeline`'s result dict.

    Reads, per stream, the first node of each step in tree order (the default
    workflow's main line)."""
    config = opt.read_json(os.path.join(out, opt.CONFIG_FILE))
    tree, keys, mx = opt.resolved_tree(out, config)
    tn = tree['nodes']

    def stream_of(nid):
        for a in opt.ancestors(tn, nid, inclusive=True):
            if tn[a]['step'] == 'channel_split' and tn[a]['active']:
                return tn[a]['params']['stream']
        return 'main'

    def find(step_id, stream):
        for nid in tree['order']:
            n = tn[nid]
            if n['step'] == step_id and n['active'] and stream_of(nid) == stream and keys[nid] \
                    and opt.record(out, step_id, keys[nid]):
                return opt.node_dir(out, step_id, keys[nid])
        return None

    if not find('read', 'main'):
        raise ValueError(f'no finished steps in {out}')

    def _branch(b):
        d = {s: find(s, b) for s in ('qc_matrix', 'feature_cut', 'quant', 'de_fit', 'correct',
                                     'enrich')}
        if find('outlier_qc', b):
            d['qc_matrix'] = find('outlier_qc', b)
        if not d['qc_matrix'] or not d['quant']:
            return None
        j = os.path.join
        samples = pd.read_csv(j(d['qc_matrix'], 'samples.csv'), dtype={'Run': str})
        pcadf = pd.read_parquet(j(d['qc_matrix'], 'pcadf_qc.parquet'))
        if d['feature_cut']:
            prot = pd.read_csv(j(d['feature_cut'], 'proteins.csv'), dtype={'Protein.Group': str})
            kept = pd.Index(prot.loc[prot['kept'], 'Protein.Group'])
        else:
            kept = pd.Index(pcadf.columns)
        quant = pd.read_parquet(j(d['quant'], 'quant.parquet'))
        quant_se = pd.read_parquet(j(d['quant'], 'quant_se.parquet'))
        if d['correct']:
            corrected = pd.read_parquet(j(d['correct'], 'corrected.parquet'))
            corrected_se = pd.read_parquet(j(d['correct'], 'corrected_se.parquet'))
        else:
            corrected, corrected_se = quant, quant_se
        k = lambda m: m[kept.intersection(m.columns)]  # noqa: E731
        dea, go = {}, {}
        if d['de_fit']:
            ks = (opt.read_json(j(d['de_fit'], 'contrasts.json'), {}) or {}).get('keys', [])
            for key in ks:
                df = pd.read_csv(j(d['de_fit'], f'dea_{key}.tsv'), sep='\t', index_col=0)
                dea[key] = df.loc[df.index.intersection(kept)]
                if d['enrich']:
                    go[key] = tuple(
                        pd.read_csv(f, sep='\t') if os.path.exists(f) else pd.DataFrame()
                        for f in (j(d['enrich'], f'enrich_{key}_{s}.tsv') for s in ('up', 'down')))
        mds = {}
        ids = None
        for pid in tree['order']:
            pn = tn[pid]
            if pn['kind'] != 'plot' or not keys.get(pid) or stream_of(pid) != b:
                continue
            pd_ = opt.node_dir(out, pn['step'], keys[pid])
            if pn['step'] == 'plot_mds' and os.path.exists(j(pd_, 'mds.csv')):
                tag = ('quantified_corrected' if pn['providers'].get('matrix')
                       else 'quantified_uncorrected')
                mds[tag] = pd.read_csv(j(pd_, 'mds.csv'), index_col=0).rename(columns={
                    'var.explained.1': 'var_explained_1', 'var.explained.2': 'var_explained_2'})
            if pn['step'] == 'plot_id_depth' and os.path.exists(j(pd_, 'id_depth_by_run.csv')):
                ids = pd.read_csv(j(pd_, 'id_depth_by_run.csv'), index_col=0).drop(
                    columns=['n_quantified', 'MS.Run'], errors='ignore')
        pq = j(d['quant'], 'peptide_quant.parquet')
        res = {
            'pcadf_qc': pcadf, 'pcadf': k(quant), 'se': k(quant_se),
            'corrected': k(corrected), 'corrected_se': k(corrected_se),
            'missing_mask': pcadf.isna().reindex(index=corrected.index,
                                                 columns=kept.intersection(corrected.columns)),
            'dea': dea, 'go_results': go, 'mds': mds, 'id_counts': ids,
            'protein_genes': pd.read_csv(j(d['quant'], 'protein_genes.csv'), index_col=0),
            'peptide_quant': pd.read_parquet(pq) if os.path.exists(pq) else None,
            'peptide_se': (pd.read_parquet(j(d['quant'], 'peptide_se.parquet'))
                           if os.path.exists(pq) else None),
        }
        if b == 'channels':
            s = samples.set_index('RunID')[['MS.Run', 'Channel', 'BioCondition', 'Batch',
                                            'Condition', 'Time']]
            res['samples'] = s.reindex(quant.index)
        return res

    if not mx:
        return _branch('main')
    turnover = None
    td = find('turnover_fit', 'channels')
    if td:
        rd = lambda dd, f, **kw: (pd.read_csv(os.path.join(dd, f), **kw)  # noqa: E731
                                  if dd and os.path.exists(os.path.join(dd, f)) else None)
        rdir, gdir = find('turnover_rates', 'channels'), find('growth_rate', 'channels')
        cmp = {f[len('turnover_'):-4]: rd(td, f, sep='\t', index_col=0) for f in os.listdir(td)
               if f.startswith('turnover_') and f.endswith('.tsv') and f != 'turnover_fits.tsv'}
        rcmp = ({f[len('rates_'):-4]: rd(rdir, f, sep='\t', index_col=0)
                 for f in os.listdir(rdir) if f.startswith('rates_') and f.endswith('.tsv')}
                if rdir else {})
        turnover = {'fraction_new': rd(td, 'fraction_new.csv', index_col=0),
                    'fraction_new_se': rd(td, 'fraction_new_se.csv', index_col=0),
                    'fits': rd(td, 'turnover_fits.tsv', sep='\t'), 'comparisons': cmp,
                    'rates': rd(rdir, 'turnover_rates.tsv', sep='\t'), 'rate_comparisons': rcmp,
                    'growth_estimate': rd(gdir, 'growth_rate_estimate.tsv', sep='\t')}
    split = find('channel_split', 'channels')
    ss = (opt.read_json(os.path.join(split, opt.RECORD_FILE), {}) or {}).get('summary', {}) \
        if split else {}
    rs = (opt.read_json(os.path.join(find('read', 'main'), opt.RECORD_FILE), {}) or {}).get(
        'summary', {})
    info = {'found': rs.get('channels_found'), 'analysed': ss.get('channels_analysed'),
            'dea_channels': ss.get('dea_channels'),
            'sum_channels': ((opt.read_json(os.path.join(find('channel_split', 'total'),
                                                         opt.RECORD_FILE), {}) or {})
                             .get('summary', {}).get('sum_channels')
                             if find('channel_split', 'total') else []),
            'normalize_channel': ss.get('normalize_channel') or None}
    nd = find('channel_norm', 'main')
    if nd and os.path.exists(os.path.join(nd, 'channel_normalization_shifts.csv')):
        info['normalization_shifts'] = pd.read_csv(
            os.path.join(nd, 'channel_normalization_shifts.csv'), index_col=0)
    return {'channels': _branch('channels'), 'total': _branch('total'),
            'turnover': turnover, 'channel_info': info}
