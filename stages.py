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
import shutil
import time
import traceback

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from . import options as opt
    from .processing import (
        fromreport, cleanreport, remove_contam_precursors, assign_metadata,
        build_pcadf, feature_cut_smooth_min, run_limpa_pipeline,
        run_id_counts, run_cut_smooth_min, run_cut_gmm,
        limma_covariate_correct, propagate_batch_correction_se, run_limpa_mds,
        go_enrichment, go_enrichment_clusterprofiler,
        detect_channels, normalize_to_channel, split_channels, sum_channels_report,
        fraction_new, fit_turnover, compare_turnover, CHANNEL_SEP,
        turnover_rates, compare_rates, estimate_growth_rate,
        knn_impute, iterative_impute, normalize_median, normalize_quantile, normalize_vsn,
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
        plot_cluster_profiles,
    )
    from .impute_plots import (plot_truth_vs_imputed, plot_runs_per_protein,
                               plot_missingness_vs_median)
except ImportError:
    # Running as a standalone script (python process.py ...)
    import sys as _sys
    _sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from proteomeio import options as opt  # type: ignore[no-redef]
    from proteomeio.processing import (  # type: ignore[no-redef]
        fromreport, cleanreport, remove_contam_precursors, assign_metadata,
        build_pcadf, feature_cut_smooth_min, run_limpa_pipeline,
        run_id_counts, run_cut_smooth_min, run_cut_gmm,
        limma_covariate_correct, propagate_batch_correction_se, run_limpa_mds,
        go_enrichment, go_enrichment_clusterprofiler,
        detect_channels, normalize_to_channel, split_channels, sum_channels_report,
        fraction_new, fit_turnover, compare_turnover, CHANNEL_SEP,
        turnover_rates, compare_rates, estimate_growth_rate,
        knn_impute, iterative_impute, normalize_median, normalize_quantile, normalize_vsn,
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
        plot_cluster_profiles,
    )
    from proteomeio.impute_plots import (  # type: ignore[no-redef]
        plot_truth_vs_imputed, plot_runs_per_protein, plot_missingness_vs_median,
    )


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

    def fig(self, fig, name, title, caption=''):
        _save_fig(fig, self.path(name))
        if os.path.exists(os.path.join(self.dir, name)):
            self.plots.append({'file': name, 'title': title, 'caption': caption})

    def plot(self, make, name, title, caption=''):
        """ctx.fig(make(), ...), but a plot that fails is logged and skipped."""
        try:
            fig = make()
        except Exception as exc:
            plt.close('all')
            print(f'  Warning: plot {name} skipped: {type(exc).__name__}: {exc}')
            self.skipped.append({'file': name, 'title': title,
                                 'reason': f'{type(exc).__name__}: {exc}'})
            return
        self.fig(fig, name, title, caption=caption)

    def table(self, df, name, title, index=True, caption=''):
        df.to_csv(self.path(name), sep='\t' if name.endswith('.tsv') else ',', index=index)
        self.tables.append({'file': name, 'title': title, 'caption': caption,
                            'rows': int(len(df))})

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
        df = fromreport(params['report'], contamkw=[])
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

def step_read(ctx):
    p = ctx.params
    report = p['report']
    if not os.path.exists(report):
        raise FileNotFoundError(f'report not found: {report}')
    print(f'  Reading {report}')
    df = fromreport(report, contamkw=[])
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
    runs['duplicate_of'] = pd.Series(dups, dtype=object).reindex(runs.index)
    ctx.table(runs, 'runs.csv', 'Runs in the report',
              caption='Runs left after the name filter; duplicate_of names a run with '
                      'identical content.')
    multiplexed = len(found) >= 2
    print(f'  {len(runs)} runs, {df["Protein.Group"].nunique()} protein groups'
          + (f'; multiplexed, channels {found}' if multiplexed else '; label-free'))
    ctx.summary = {'multiplexed': multiplexed, 'channels_found': list(found),
                   'excluded_by_keyword': excluded, 'duplicates': dups,
                   'n_runs': int(len(runs)),
                   'protein_groups': int(df['Protein.Group'].nunique())}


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
    ctx.table(counts, 'id_counts.csv', 'Identifications per sample')

    runs = run_id_counts(clean, run_col=unit, qval=p['id_qval'], pg_qval=p['id_qval'])
    runs['n_quantified'] = (counts.groupby(unit)['n_quantified'].max() if unit == 'MS.Run'
                            else counts['n_quantified'])
    runs.index = runs.index.astype(str)
    # Runs that lost every identification still appear (zero counts).
    runs = runs.reindex(sorted(set(runs.index) | set(info.index))).fillna(0).astype(int)
    runs.index.name = 'Run'
    runs['duplicate_of'] = info['duplicate_of'].reindex(runs.index)
    t = runs.join(_qc_metadata(runs.index, p))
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
    ctx.table(t, 'runs.csv', 'Runs and their metadata',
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
    ctx.table(t, 'runs.csv', 'Run decisions',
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
            caption=f'{label}, {p["run_cut_by"]}: the fit and the cutoff.')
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
    ctx.table(stats, 'outlier_stats.csv', 'Outlier statistics per run')
    ctx.plot(lambda: plot_outliers(stats, p['mad']), 'outliers.png', 'Outlier criteria')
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
    mode = p['feature_cut_mode']
    if mode == 'smooth-min':
        keep, figs = _capture_figs(feature_cut_smooth_min, sel, plot=True,
                                   sigma=p['smooth_sigma'])
        for f in figs[:1]:
            ctx.fig(f, 'feature_cut_smoothed_variance.png', 'Smooth-min feature cut',
                    caption='Variance vs missing runs per protein; the dotted line is the '
                            'cutoff.')
        nan_counts = sel.isna().sum(axis=0)
        kept = pd.Index(keep)
        threshold = int(nan_counts[kept].max()) if len(kept) else 0
    else:
        kept = n_missing[n_missing <= p['feature_cut_n']].index
        threshold = p['feature_cut_n']
    plt.close('all')
    table = pd.DataFrame({'Protein.Group': sel.columns, 'n_missing': n_missing.values,
                          'kept': sel.columns.isin(kept)})
    ctx.table(table, 'proteins.csv', 'Proteins and the feature cut', index=False)
    print(f'  feature cut ({mode}): keeping {len(kept)}/{sel.shape[1]} proteins')
    ctx.summary = {'mode': mode, 'kept': int(len(kept)), 'total': int(sel.shape[1]),
                   'max_missing': threshold}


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
    else:
        norm = normalize_vsn(logmat, ctx.subdir('vsn'), rscript=ctx.rscript)
    cond = samples['Condition']
    ctx.plot(lambda: plot_norm_compare(logmat / np.log(2), norm / np.log(2), cond, method),
             'normalisation.png', 'Before and after normalisation')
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
    ctx.table(genes, 'protein_genes.csv', 'Protein annotation')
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
    groups, group_focals, mx_keys, involved = [], {}, [], {}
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
    n_sig = {}
    for key, df in dea.items():
        df.index.name = 'Protein.Group'
        ctx.table(df, f'dea_{key}.tsv', f'DE: {key}',
                  caption='All quantified proteins (the feature cut is applied by later '
                          'steps). Coef.cond is the natural-log fold change.')
        n_sig[key] = int((df['adj.P.Val.cond'] < 0.05).sum()) if 'adj.P.Val.cond' in df else None
    opt.write_json(ctx.path('contrasts.json'), {
        'keys': list(dea), 'scheme': p['dea_scheme'], 'reference_condition': reference or '',
        'conditions': conditions, 'batches': batches, 'involved': involved,
        'design_terms': list(cov_frame.columns), 'extra_covariates': extra_cols})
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


def _run_enrich_r(ctx, mode, df, prefix, universe=None):
    p = ctx.params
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
        raise RuntimeError(f'enrich.r failed (exit {r.returncode}): {r.stderr.strip()[-300:]}')
    rd = lambda f: (pd.read_csv(f) if os.path.exists(f) and os.path.getsize(f) > 3  # noqa: E731
                    else pd.DataFrame())
    if mode == 'ora':
        return (rd(os.path.join(work, f'{prefix}_up.csv')),
                rd(os.path.join(work, f'{prefix}_down.csv')))
    return rd(os.path.join(work, f'{prefix}_gsea.csv'))


def step_enrich(ctx):
    p = ctx.params
    universe = list(_qcmat(ctx).columns)
    kept = _kept_proteins(ctx, universe)
    out = {}
    for key, ldf in _dea_tables(ctx, kept).items():
        if 'Coef.cond' not in ldf.columns:
            continue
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
                if not res.empty:
                    ctx.table(res, f'gsea_{key}.tsv', f'GSEA: {key}', index=False)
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
        except Exception as exc:
            print(f'  {key} failed: {exc}')
            out[key] = 'failed'
            continue
        for side, df in (('up', eu), ('down', ed)):
            if not df.empty:
                ctx.table(df, f'enrich_{key}_{side}.tsv', f'{p["database"]} {side}: {key}',
                          index=False)
        out[key] = {'up': int(len(eu)), 'down': int(len(ed)), 'genes_up': int(len(up)),
                    'genes_down': int(len(down))}
        print(f'  {key}: {len(up)} up / {len(down)} down proteins -> '
              f'{len(eu)} / {len(ed)} terms')
    shutil.rmtree(os.path.join(ctx.dir, 'work'), ignore_errors=True)
    if not out:
        print('  no DE comparisons; nothing to enrich')
    ctx.summary = {'analysis': p['analysis'], 'database': p['database'], 'comparisons': out}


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
    ctx.table(table, 'clusters.csv', 'Proteins, z-scored condition means and clusters')
    ctx.plot(lambda: plot_cluster_profiles(z, clusters, order), 'cluster_profiles.png',
             'Cluster profiles')
    ctx.summary = {'proteins': len(sig), 'matrix': label,
                   'sizes': {str(k): int(v) for k, v in clusters.value_counts().sort_index().items()}}


def step_rna_corr(ctx):
    mat, _, _ = _best_matrix(ctx)
    kept = _kept_proteins(ctx, mat.columns)
    _rna_protein_correlation(mat[kept.intersection(mat.columns)], ctx.params['rna_path'],
                             ctx.dir)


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
    ctx.plot(lambda: plot_growth_rate_fit(fits, est), 'growth_rate_fit.png', 'Growth rate fit')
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
             'Synthesis and degradation')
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
            'quantities.png', 'PG.MaxLFQ per sample')


def _pg_counts(ctx):
    long = _long_from_matrix(_qcmat(ctx), _samples(ctx))
    counts = (long[long['PG.MaxLFQ'] > 0].groupby(['Run', 'Batch_Condition', 'Batch'])
              .size().reset_index(name='n_proteins'))
    return long, counts


def plot_step_pg_counts(ctx):
    long, _ = _pg_counts(ctx)
    ctx.fig(plot_pg_counts(long)[0], 'pg_counts.png', 'Protein groups per sample')


def plot_step_pg_hist(ctx):
    _, counts = _pg_counts(ctx)
    ctx.fig(plot_pg_hist(counts), 'pg_hist.png', 'Protein group count distribution')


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
                    'conditions.')


def plot_step_missingness(ctx):
    pcadf, samples = _qcmat(ctx), _samples(ctx)
    ctx.fig(plot_missingness_heatmap(pcadf, samples.set_index('RunID')['Condition']),
            'missingness.png', 'Missingness heatmap')


def plot_step_missing_vs_intensity(ctx):
    res = plot_missingness_vs_median(_qcmat(ctx))
    fig = res[0] if isinstance(res, tuple) else plt.gcf()
    ctx.fig(fig if hasattr(fig, 'savefig') else plt.gcf(), 'missing_vs_intensity.png',
            'Missingness vs intensity',
            caption='Proteins missing more often at low intensity suggest missing-not-at-'
                    'random values (detection limit).')


def plot_step_cv(ctx):
    pcadf, samples = _qcmat(ctx), _samples(ctx)
    ctx.fig(plot_cv(pcadf, samples.set_index('RunID')['Condition']), 'cv.png',
            'CV per condition')


def plot_step_rank_abundance(ctx):
    ctx.fig(plot_rank_abundance(_qcmat(ctx)), 'rank_abundance.png', 'Rank abundance')


def plot_step_sample_corr(ctx):
    samples = _samples(ctx)
    if ctx.has('quant'):
        mat, _, label = _best_matrix(ctx)
        mat = mat[_kept_proteins(ctx, mat.columns).intersection(mat.columns)]
    else:
        mat, label = _qcmat(ctx), 'QC matrix'
    ctx.fig(plot_sample_corr(mat, samples.set_index('RunID')['Condition'],
                             title=f'Sample correlation ({label})'),
            'sample_corr.png', f'Sample correlation ({label})')


def plot_step_runs_per_protein(ctx):
    sel = _selection_matrix(_qcmat(ctx), _samples(ctx), ctx.per_channel)
    ctx.fig(plot_runs_per_protein(sel), 'runs_per_protein.png', 'Runs per protein')


def plot_step_quant_qc(ctx):
    pcadf = _qcmat(ctx)
    quant, _ = _quant(ctx)
    ctx.fig(plot_truth_vs_imputed(pcadf.fillna(0), quant.reindex(columns=pcadf.columns)),
            'quantification_qc.png', 'QC matrix vs quantification')


def _plot_matrices(ctx):
    samples = _samples(ctx)
    mat, se, label = _best_matrix(ctx)
    kept = _kept_proteins(ctx, mat.columns).intersection(mat.columns)
    run_labels = (samples.set_index('RunID')['Batch'] + '|'
                  + samples.set_index('RunID')['Condition'])
    return samples, mat[kept], se[kept], label, run_labels


def plot_step_pca(ctx):
    samples, mat, _, label, run_labels = _plot_matrices(ctx)
    ret = plot_pca_3d(mat, sorted(samples['Batch'].unique()), sorted(samples['Condition'].unique()),
                      {}, run_labels=run_labels, title=f'PCA ({label})')
    ctx.fig(ret, 'pca.png', f'PCA, {label}')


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
    ctx.fig(plot_mds_se(coords, sorted(samples['Batch'].unique()),
                        sorted(samples['Condition'].unique()), run_labels=run_labels,
                        title=f'SE-weighted MDS ({label})'),
            'mds.png', f'SE-weighted MDS, {label}',
            caption='Distances approximate the leading z-statistic between samples, using '
                    'limpa standard errors.')


def _plot_de(ctx):
    kept = _kept_proteins(ctx) if ctx.has('features') else None
    tables = {k: v for k, v in _dea_tables(ctx, kept).items() if 'Coef.cond' in v}
    if not tables:
        raise ValueError('no comparisons (differential abundance needs two conditions)')
    return tables


def plot_step_volcano(ctx):
    p = ctx.params
    for key, ldf in _plot_de(ctx).items():
        ctx.plot(lambda: plot_volcano(ldf, coef_col='Coef.cond', pval_col='P.value.cond',
                                      title=key, xlim=(-p['volcano_xlim'], p['volcano_xlim']),
                                      ylim=(-1, p['volcano_ylim'])),
                 f'volcano_{key}.png', f'Volcano: {key}')


def plot_step_pval_hist(ctx):
    ctx.fig(plot_pval_hist(_plot_de(ctx)), 'pval_hist.png', 'P-value histograms')


def plot_step_ma(ctx):
    quant, _ = _quant(ctx)
    ctx.fig(plot_ma(_plot_de(ctx), quant.mean(), ctx.params['adj_p']), 'ma.png', 'MA plots')


def plot_step_se_trend(ctx):
    quant, _ = _quant(ctx)
    ctx.fig(plot_se_trend(_plot_de(ctx), quant.mean()), 'se_trend.png', 'SE vs abundance')


def plot_step_de_overlap(ctx):
    ctx.fig(plot_de_overlap(_plot_de(ctx), ctx.params['adj_p']), 'de_overlap.png',
            'DE overlap')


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
            'de_heatmap.png', 'Top DE heatmap')


def plot_step_enrich_dot(ctx):
    d = os.path.dirname(ctx.inp('enrich', 'stage.json'))
    tables = {}
    for f in sorted(os.listdir(d)):
        if f.endswith('.tsv') and (f.startswith('enrich_') or f.startswith('gsea_')):
            tables[f[:-4]] = pd.read_csv(os.path.join(d, f), sep='\t')
    for i in range(0, len(tables), 8):
        part = dict(list(tables.items())[i:i + 8])
        ctx.fig(plot_enrich_dot(part, ctx.params['top_n']),
                f'enrich_dot{"" if i == 0 else f"_{i // 8 + 1}"}.png', 'Enrichment dot plot')
    if not tables:
        raise ValueError('no enriched terms')


STEP_FUNCS = {
    'read': step_read, 'channel_norm': step_channel_norm, 'channel_split': step_channel_split,
    'precursor_filter': step_precursor_filter, 'peptide_filter': step_peptide_filter,
    'contaminants': step_contaminants, 'samples': step_samples, 'run_filter': step_run_filter,
    'run_cut': step_run_cut, 'qc_matrix': step_qc_matrix, 'outlier_qc': step_outlier_qc,
    'feature_cut': step_feature_cut, 'normalize': step_normalize, 'quant': step_quant,
    'de_fit': step_de_fit, 'correct': step_correct, 'enrich': step_enrich,
    'cluster_profiles': step_cluster_profiles, 'rna_corr': step_rna_corr,
    'turnover_fit': step_turnover_fit, 'growth_rate': step_growth_rate,
    'turnover_rates': step_turnover_rates,
    'plot_ids': plot_step_ids, 'plot_quantities': plot_step_quantities,
    'plot_pg_counts': plot_step_pg_counts, 'plot_pg_hist': plot_step_pg_hist,
    'plot_id_depth': plot_step_id_depth, 'plot_missingness': plot_step_missingness,
    'plot_missing_vs_intensity': plot_step_missing_vs_intensity, 'plot_cv': plot_step_cv,
    'plot_rank_abundance': plot_step_rank_abundance, 'plot_sample_corr': plot_step_sample_corr,
    'plot_runs_per_protein': plot_step_runs_per_protein, 'plot_quant_qc': plot_step_quant_qc,
    'plot_pca': plot_step_pca, 'plot_mds': plot_step_mds, 'plot_volcano': plot_step_volcano,
    'plot_pval_hist': plot_step_pval_hist, 'plot_ma': plot_step_ma,
    'plot_se_trend': plot_step_se_trend, 'plot_de_overlap': plot_step_de_overlap,
    'plot_de_heatmap': plot_step_de_heatmap, 'plot_enrich_dot': plot_step_enrich_dot,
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
