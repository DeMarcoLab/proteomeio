"""
proteomeio.stages
=================
The analysis as independent stages (see :mod:`proteomeio.options` for the
stages, their parameters and keys).

Each stage reads only its own parameters and the outputs of the stages it
depends on, and writes everything it produces to ``OUT/stages/<id>/``:
data files, plots, tables, and ``stage.json`` (its key, parameters, upstream
keys, summary and a manifest of plots and tables). A stage is computed in
``stages/<id>.new/`` and swapped in only when it succeeds, so a failed or
cancelled rerun leaves the previous outputs whole (and recognisably stale).

Stages that analyse samples run once per *branch*: ``main`` for a label-free
report; ``channels`` (each channel of each MS run a sample) and, with
``sum_channels``, ``total`` for a multiplexed one. Branch outputs are in
``stages/<id>/<branch>/``.

    run(out)                       every stale stage
    run(out, through='dea')        stale stages up to dea
    run(out, stages=['qc'])        qc (even if current) and any stale upstream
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
    )
    from .plotting import (
        plot_pg_counts, plot_pg_hist, plot_quan_boxplots, plot_pca_3d, plot_mds_se,
        plot_volcano, plot_turnover_curves, plot_turnover_k_scatter,
        plot_synthesis_degradation, plot_growth_rate_fit,
        plot_id_depth_by_condition, plot_run_cut,
    )
    from .impute_plots import plot_truth_vs_imputed, plot_runs_per_protein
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
    )
    from proteomeio.plotting import (  # type: ignore[no-redef]
        plot_pg_counts, plot_pg_hist, plot_quan_boxplots, plot_pca_3d, plot_mds_se,
        plot_volcano, plot_turnover_curves, plot_turnover_k_scatter,
        plot_synthesis_degradation, plot_growth_rate_fit,
        plot_id_depth_by_condition, plot_run_cut,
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
# Stage context
# ---------------------------------------------------------------------------

class StageContext:
    """What a stage function sees: its parameters, its upstream outputs and
    where to write. Plots and tables registered here go into the manifest."""

    def __init__(self, out, stage_id, params, workdir, rscript):
        self.out = out
        self.id = stage_id
        self.params = params
        self.dir = workdir
        self.rscript = rscript
        self.plots, self.tables, self.summary, self.skipped = [], [], {}, []
        load_rec = opt.record(out, 'load') if stage_id != 'load' else None
        self.load_summary = (load_rec or {}).get('summary', {})

    @property
    def branches(self):
        return self.load_summary.get('branches', [])

    @property
    def multiplexed(self):
        return bool(self.load_summary.get('multiplexed'))

    def inp(self, stage_id, *parts):
        """Path to an upstream stage's output."""
        return os.path.join(opt.stage_dir(self.out, stage_id), *parts)

    def path(self, *parts):
        """A file path in this stage's output (parent folders created)."""
        p = os.path.join(self.dir, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def subdir(self, *parts):
        """A folder in this stage's output (created)."""
        p = os.path.join(self.dir, *parts)
        os.makedirs(p, exist_ok=True)
        return p

    def fig(self, fig, name, title, caption='', branch=None):
        rel = os.path.join(branch, name) if branch else name
        _save_fig(fig, self.path(rel))
        if os.path.exists(os.path.join(self.dir, rel)):
            self.plots.append({'file': rel, 'title': title, 'caption': caption,
                               'branch': branch or ''})

    def plot(self, make, name, title, caption='', branch=None):
        """ctx.fig(make(), ...), but a diagnostic plot that fails is logged and
        skipped rather than failing the stage."""
        try:
            fig = make()
        except Exception as exc:
            plt.close('all')
            print(f'  Warning: plot {name} skipped: {type(exc).__name__}: {exc}')
            self.skipped.append(name)
            return
        self.fig(fig, name, title, caption=caption, branch=branch)

    def table(self, df, name, title, branch=None, index=True, caption=''):
        rel = os.path.join(branch, name) if branch else name
        df.to_csv(self.path(rel), sep='\t' if name.endswith('.tsv') else ',', index=index)
        self.tables.append({'file': rel, 'title': title, 'caption': caption,
                            'branch': branch or '', 'rows': int(len(df))})

    def manifest(self):
        """Registered plots/tables, plus any other plot a helper wrote."""
        known = {p['file'] for p in self.plots}
        for root, _, files in os.walk(self.dir):
            for f in sorted(files):
                rel = os.path.relpath(os.path.join(root, f), self.dir)
                if f.endswith('.png') and rel not in known:
                    branch = rel.split(os.sep)[0] if os.sep in rel else ''
                    self.plots.append({'file': rel, 'title': f[:-4].replace('_', ' '),
                                       'caption': '', 'branch': branch})
        return {'plots': self.plots, 'tables': self.tables}


def _capture_figs(fn, *args, **kwargs):
    """Call fn, returning (result, [figures it opened])."""
    before = set(plt.get_fignums())
    res = fn(*args, **kwargs)
    return res, [plt.figure(n) for n in sorted(set(plt.get_fignums()) - before)]


def _read_parquet(path):
    return pd.read_parquet(path)


def _samples(ctx, branch):
    """Per-sample metadata of a branch (qc output), raw Run as index."""
    s = pd.read_csv(ctx.inp('qc', branch, 'samples.csv'),
                    dtype={'Run': str, 'MS.Run': str, 'Batch': str, 'Condition': str,
                           'BioCondition': str, 'Channel': str})
    s.index = s['Run'].values
    return s


def _branch_clean(ctx, branch, samples):
    """The cleaned report of a branch, restricted to the QC-passed samples,
    with their metadata."""
    clean = _read_parquet(ctx.inp('load', branch, 'clean.parquet'))
    clean = clean[clean['Run'].astype(str).isin(samples.index)]
    meta = {r: {'batch': row['Batch'], 'condition': row['Condition']}
            for r, row in samples.iterrows()}
    clean = assign_metadata(clean, meta)
    if 'BioCondition' in samples.columns and samples['BioCondition'].notna().any():
        clean['BioCondition'] = clean['Run'].astype(str).map(samples['BioCondition'])
    return clean


def _kept_proteins(ctx, branch):
    p = pd.read_csv(ctx.inp('features', branch, 'proteins.csv'), dtype={'Protein.Group': str})
    return pd.Index(p.loc[p['kept'], 'Protein.Group'])


def _contrasts(ctx, branch):
    return opt.read_json(ctx.inp('dea', branch, 'contrasts.json'), {}) or {}


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

def stage_load(ctx):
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
    multiplexed = len(found) >= 2
    fps = _run_fingerprints(df)
    dups = _duplicates(fps)
    if dups:
        print(f'  {len(dups)} duplicate run(s) (identical content): '
              + ', '.join(f'{r} = {k}' for r, k in dups.items()))

    branches = {}
    summary = {'multiplexed': multiplexed, 'channels_found': list(found),
               'excluded_by_keyword': excluded, 'duplicates': dups}
    if multiplexed:
        keep = list(p['channels']) or list(found)
        nc, summ = p['normalize_channel'] or None, list(p['sum_channels'])
        for name, chs in [('channels', keep), ('sum_channels', summ),
                          ('normalize_channel', [nc] if nc else [])]:
            bad = [c for c in chs if c not in found]
            if bad:
                raise ValueError(f'{name} {bad} not in the report (channels present: {found})')
        dea_channels = [c for c in keep if c != nc]
        print(f'  Multiplexed report: channels {found}; analysing {keep}'
              + (f'; normalising on {nc!r}' if nc else '')
              + (f'; total = {"+".join(summ)}' if summ else ''))
        if nc:
            df, shifts = normalize_to_channel(df, nc, channel_qval=p['channel_qval'])
            ctx.table(shifts, 'channel_normalization_shifts.csv',
                      'Per-run normalisation shifts', caption=f'Log shift from channel {nc}.')
        branches['channels'] = split_channels(df, keep, channel_qval=p['channel_qval'])
        if summ:
            branches['total'] = sum_channels_report(df, summ)
        summary.update(channels_analysed=keep, dea_channels=dea_channels,
                       sum_channels=summ, normalize_channel=nc or '')
    else:
        if p['channels'] or p['sum_channels'] or p['normalize_channel']:
            print('  Warning: report is not multiplexed (no Channel values); '
                  'channel options ignored.')
        branches['main'] = df
    del df

    primary = 'channels' if multiplexed else 'main'
    tags, n_pg = {}, {}
    for b, bdf in branches.items():
        clean = cleanreport(bdf, lib_pg_qval=p['lib_pg_qval'], qval=p['qval'])
        if p['remove_contaminants']:
            tag = _resolve_contam_tag(clean, p['contam_tag'])
            if tag is not None:
                n0 = clean['Protein.Group'].nunique()
                clean = remove_contam_precursors(clean, contam_tag=tag)
                print(f'  [{b}] contaminant removal ({tag!r}): {n0} -> '
                      f'{clean["Protein.Group"].nunique()} protein groups')
            tags[b] = tag
        clean['Run'] = clean['Run'].astype(str)
        if 'MS.Run' in clean.columns:
            clean['MS.Run'] = clean['MS.Run'].astype(str)
        clean.to_parquet(ctx.path(b, 'clean.parquet'), index=False)
        n_pg[b] = int(clean['Protein.Group'].nunique())
        counts = run_id_counts(clean, qval=p['id_qval'], pg_qval=p['id_qval'])
        quantified = (clean[clean['PG.MaxLFQ'] > 0].groupby('Run')['Protein.Group']
                      .nunique().reindex(counts.index).fillna(0).astype(int))
        counts['n_quantified'] = quantified
        if 'MS.Run' in clean.columns:
            counts = counts.join(clean.drop_duplicates('Run').set_index('Run')[['MS.Run']])
        ctx.table(counts, 'id_counts.csv', 'Identifications per sample', branch=b)
        if b == primary:
            unit = 'MS.Run' if multiplexed else 'Run'
            runs = run_id_counts(clean, run_col=unit, qval=p['id_qval'], pg_qval=p['id_qval'])
            runs['n_quantified'] = (counts.groupby(unit)['n_quantified'].max()
                                    if multiplexed else counts['n_quantified'])
            runs.index.name = 'Run'
    # Runs that lost every identification still appear (zero counts).
    runs = runs.reindex(sorted(set(runs.index) | {str(r) for r in fps.index})).fillna(0)
    runs = runs.astype(int)
    runs['duplicate_of'] = pd.Series(dups, dtype=object).reindex(runs.index)
    ctx.table(runs, 'runs.csv', 'Runs: identifications and duplicates',
              caption=f'Counts at Q.Value and PG.Q.Value <= {p["id_qval"]}; n_quantified is '
                      'protein groups with PG.MaxLFQ (best channel when multiplexed).')
    summary.update(branches=list(branches), primary=primary, n_runs=int(len(runs)),
                   contaminant_tag=tags, protein_groups=n_pg)
    ctx.summary = summary


def _qc_metadata(runs, p):
    """Per-run batch/condition/time/include from the samples table or the
    substring mappings; runs absent from the samples table are excluded."""
    runs = [str(r) for r in runs]
    if p['samples'] is not None:
        rows = {r['run']: r for r in p['samples']}
        unknown = sorted(set(rows) - set(runs))
        if unknown:
            print(f'  Warning: {len(unknown)} sample(s) not in the report: {unknown[:5]}')
        md = pd.DataFrame([{'Run': r, 'batch': rows[r]['batch'] if r in rows else 'all',
                            'condition': rows[r]['condition'] if r in rows else 'unknown',
                            'time': rows[r]['time'] if r in rows else None,
                            'include': rows[r]['include'] if r in rows else False,
                            'in_samples': r in rows} for r in runs])
        return md.set_index('Run')
    bmap, cmap = p['batch_substrings'], p['condition_substrings']
    batch = _match_substrings(runs, bmap) if bmap else {r: 'all' for r in runs}
    bad = [r for r, v in batch.items() if v is None]
    if bad:
        raise ValueError(f'No batch substring matched these runs: {bad[:5]}')
    cond = _match_substrings(runs, cmap) if cmap else {r: 'unknown' for r in runs}
    bad = [r for r, v in cond.items() if v is None]
    if bad:
        raise ValueError(f'No condition substring matched these runs: {bad[:5]}')
    return pd.DataFrame({'batch': batch, 'condition': cond, 'time': None,
                         'include': True, 'in_samples': True}).rename_axis('Run')


def stage_qc(ctx):
    p = ctx.params
    runs = pd.read_csv(ctx.inp('load', 'runs.csv'), dtype={'Run': str, 'duplicate_of': str})
    runs = runs.set_index('Run')
    t = runs.join(_qc_metadata(runs.index, p))
    metric = p['run_cut_metric']
    t['kept'], t['reason'] = True, ''

    def drop(mask, reason):
        mask = mask & t['kept']
        t.loc[mask, 'reason'] = reason if isinstance(reason, str) else reason[mask]
        t.loc[mask, 'kept'] = False

    drop(~t['include'].astype(bool), np.where(t['in_samples'], 'excluded in samples',
                                              'not in samples table'))
    if p['drop_duplicates']:
        drop(t['duplicate_of'].notna(), 'duplicate of ' + t['duplicate_of'].fillna(''))
    drop(t['n_quantified'] < p['min_proteins_per_run'],
         f'fewer than {p["min_proteins_per_run"]} proteins')

    method = p['run_cut']
    cuts = []
    if method != 'none':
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
            drop(t.index.isin(below), f'run cut ({metric} < {c:.0f})' if np.isfinite(c) else '')
            cuts.append({'group': str(g), 'cutoff': None if not np.isfinite(c) else float(c),
                         'dropped': int(len(below)), 'reason': cut.get('reason', '')})
            print(f'  Run cut ({method}, {g}): '
                  + (f'cutoff {c:.0f} {metric}; dropping {len(below)}/{len(sub)}'
                     if np.isfinite(c) else f'no cut ({cut.get("reason", "")})'))
        ctx.fig(fig, f'run_cut_{method}.png', 'Run cut',
                caption=f'{label}, {p["run_cut_by"]}: the fit and the cutoff.')

    for r in p['force_drop']:
        if r in t.index:
            t.loc[r, ['kept', 'reason']] = [False, 'forced drop']
    for r in p['force_keep']:
        if r in t.index:
            t.loc[r, 'reason'] = 'forced keep' + (f' (was: {t.loc[r, "reason"]})'
                                                 if t.loc[r, 'reason'] else '')
            t.loc[r, 'kept'] = True
    missing = sorted(set(p['force_keep'] + p['force_drop']) - set(t.index))
    if missing:
        print(f'  Warning: override(s) for runs not in the report: {missing}')

    kept = t.index[t['kept']].tolist()
    print(f'  Keeping {len(kept)}/{len(t)} runs')
    if not kept:
        best = int(t['n_quantified'].max()) if len(t) else 0
        raise ValueError('No runs passed run QC (reasons in the runs table). The highest '
                         f'per-run protein count is {best}.')
    t = t.drop(columns=['in_samples'])
    ctx.table(t, 'runs.csv', 'Run decisions',
              caption='Every run in the report, its metadata, and whether it goes forward.')

    multiplexed = ctx.multiplexed
    km = t.loc[kept]
    channels = ctx.load_summary.get('channels_analysed', [])
    for b in ctx.branches:
        clean = _read_parquet(ctx.inp('load', b, 'clean.parquet'))
        per_channel = b == 'channels'
        unit = 'MS.Run' if per_channel else 'Run'
        clean = clean[clean[unit].astype(str).isin(kept)]
        if per_channel:
            meta = {f'{r}{CHANNEL_SEP}{ch}': {'batch': row['batch'],
                                              'condition': f'{row["condition"]}_{ch}'}
                    for r, row in km.iterrows() for ch in channels}
        else:
            meta = {r: {'batch': row['batch'], 'condition': row['condition']}
                    for r, row in km.iterrows()}
        clean = assign_metadata(clean, meta)
        fullprotdf, pcadf = build_pcadf(clean, min_runs=0)
        pcadf.index.name = 'RunID'
        pcadf.to_parquet(ctx.path(b, 'pcadf_qc.parquet'))
        s = fullprotdf.drop_duplicates('Run').set_index('Run').rename_axis(None)
        ms = s['MS.Run'] if per_channel else pd.Series(s.index, index=s.index)
        samples = pd.DataFrame({
            'Run': s.index, 'RunID': s['RunID'], 'MS.Run': ms.values,
            'Channel': s['Channel'] if per_channel else '',
            'Batch': s['Batch'], 'Condition': s['Condition'],
            'BioCondition': ms.map(km['condition']).values if per_channel else s['Condition'],
            'Time': ms.map(km['time']).values,
        }).sort_values('Run')
        ctx.table(samples, 'samples.csv', 'Samples', branch=b, index=False)
        ctx.plot(lambda: plot_quan_boxplots(clean, quan_cols=['PG.MaxLFQ']), 'qc_quantities.png',
                 'PG.MaxLFQ per sample', branch=b)
        counts = (fullprotdf[fullprotdf['PG.MaxLFQ'] > 0]
                  .groupby(['Run', 'Batch_Condition', 'Batch']).size().reset_index(name='n_proteins'))
        ctx.plot(lambda: plot_pg_counts(fullprotdf)[0], 'qc_pg_counts_bar.png',
                 'Protein groups per sample', branch=b)
        ctx.plot(lambda: plot_pg_hist(counts), 'qc_pg_hist.png',
                 'Protein group count distribution', branch=b)
        print(f'  [{b}] {pcadf.shape[0]} samples x {pcadf.shape[1]} protein groups')

    reasons = t.loc[~t['kept'], 'reason'].str.replace(r' \(.*| of .*', '', regex=True)
    ctx.summary = {
        'n_runs': int(len(t)), 'n_kept': len(kept),
        'dropped': reasons.value_counts().to_dict(),
        'conditions': sorted(km['condition'].unique().tolist()),
        'batches': sorted(km['batch'].unique().tolist()),
        'run_cut': cuts, 'multiplexed': multiplexed,
    }


def stage_features(ctx):
    p = ctx.params
    out = {}
    for b in ctx.branches:
        pcadf = _read_parquet(ctx.inp('qc', b, 'pcadf_qc.parquet'))
        samples = _samples(ctx, b)
        sel = _selection_matrix(pcadf, samples, b == 'channels')
        ctx.plot(lambda: plot_runs_per_protein(sel), 'runs_per_protein.png', 'Runs per protein',
                 branch=b)
        n_missing = (sel.isna() | (sel == 0)).sum(axis=0)
        mode = p['feature_cut_mode']
        if mode == 'smooth-min':
            keep, figs = _capture_figs(feature_cut_smooth_min, sel, plot=True,
                                       sigma=p['smooth_sigma'])
            for f in figs[:1]:
                ctx.fig(f, 'feature_cut_smoothed_variance.png', 'Smooth-min feature cut',
                        caption='Variance vs missing runs per protein; the dotted line is the '
                                'cutoff.', branch=b)
            nan_counts = sel.isna().sum(axis=0)
            kept = pd.Index(keep)
            threshold = int(nan_counts[kept].max()) if len(kept) else 0
        elif mode == 'max-missing':
            kept = n_missing[n_missing <= p['feature_cut_n']].index
            threshold = p['feature_cut_n']
        else:
            kept, threshold = sel.columns, None
        plt.close('all')
        table = pd.DataFrame({'Protein.Group': sel.columns, 'n_missing': n_missing.values,
                              'kept': sel.columns.isin(kept)})
        ctx.table(table, 'proteins.csv', 'Proteins and the feature cut', branch=b, index=False)
        print(f'  [{b}] feature cut ({mode}): keeping {len(kept)}/{sel.shape[1]} proteins')
        try:
            long = (pcadf[kept.intersection(pcadf.columns)].reset_index()
                    .melt(id_vars='RunID', var_name='Protein.Group', value_name='PG.MaxLFQ')
                    .dropna(subset=['PG.MaxLFQ']))
            long = long.merge(samples[['RunID', 'Run', 'Batch', 'Condition']], on='RunID')
            long['Batch_Condition'] = long['Batch'] + '|' + long['Condition']
            ctx.plot(lambda: plot_quan_boxplots(long, quan_cols=['PG.MaxLFQ']),
                     'qc_quantities_filtered.png', 'PG.MaxLFQ per sample, kept proteins',
                     branch=b)
        except Exception as exc:
            print(f'  qc_quantities_filtered skipped: {exc}')
        out[b] = {'kept': int(len(kept)), 'total': int(sel.shape[1]),
                  'max_missing': threshold}
    ctx.summary = {'mode': p['feature_cut_mode'], 'branches': out}


def stage_quant(ctx):
    out = {}
    for b in ctx.branches:
        samples = _samples(ctx, b)
        clean = _branch_clean(ctx, b, samples)
        cols = [c for c in ['Run', 'Precursor.Id', 'Protein.Group', 'Protein.Names',
                            'Genes', 'Proteotypic', 'Precursor.Normalised',
                            'Q.Value', 'Lib.Q.Value', 'Lib.PG.Q.Value']
                if c in clean.columns]
        # Natural-scale (unlogged) precursor report for limpa's readDIANN;
        # cleanreport() log-transformed Precursor.Normalised.
        limpa_input = clean[cols].copy()
        limpa_input['Precursor.Normalised'] = np.exp(
            limpa_input['Precursor.Normalised'].astype('float'))
        inp = ctx.path(b, 'limpa_input_report.parquet')
        limpa_input.to_parquet(inp, index=False)
        del clean, limpa_input
        res = run_limpa_pipeline(inp, ctx.subdir(b, 'limpa'), [], rscript=ctx.rscript)
        os.remove(inp)
        to_id = samples.set_index('Run')['RunID'].to_dict()
        quant = res['protein_quant'].rename(index=to_id)
        quant_se = res['protein_se'].rename(index=to_id)
        quant.index.name = quant_se.index.name = 'RunID'
        quant.to_parquet(ctx.path(b, 'quant.parquet'))
        quant_se.to_parquet(ctx.path(b, 'quant_se.parquet'))
        res['peptide_quant'].to_parquet(ctx.path(b, 'peptide_quant.parquet'))
        res['peptide_se'].to_parquet(ctx.path(b, 'peptide_se.parquet'))
        ctx.table(res['protein_genes'], 'protein_genes.csv', 'Protein annotation (dpcQuant)',
                  branch=b)
        for f in ('protein_quant.csv', 'protein_se.csv', 'precursor_impute.csv',
                  'precursor_se.csv'):
            os.remove(ctx.path(b, 'limpa', f))  # same data as the parquet files
        pcadf = _read_parquet(ctx.inp('qc', b, 'pcadf_qc.parquet'))
        ctx.plot(lambda: plot_truth_vs_imputed(pcadf.fillna(0),
                                               quant.reindex(columns=pcadf.columns)),
                 'quantification_qc.png', 'QC matrix vs limpa quantification', branch=b)
        out[b] = {'proteins': int(quant.shape[1]), 'samples': int(quant.shape[0])}
    ctx.summary = {'branches': out}


def _extra_covariates(p):
    """Extra covariates as a DataFrame indexed by MS run name, or None."""
    if p['covariates_csv']:
        df = pd.read_csv(p['covariates_csv'])
        df.columns = [str(c) for c in df.columns]
        run_col = next((c for c in df.columns if c.lower() == 'run'), None)
        if run_col is None:
            raise ValueError(f'{p["covariates_csv"]} needs a "run" column')
        return df.set_index(df[run_col].astype(str)).drop(columns=[run_col]).astype(float)
    if p['extra_covariates']:
        return pd.DataFrame.from_dict(p['extra_covariates'], orient='index').astype(float)
    return None


def stage_dea(ctx):
    p = ctx.params
    extra = _extra_covariates(p)
    out = {}
    for b in ctx.branches:
        mx = b == 'channels'
        samples = _samples(ctx, b)
        pcadf = _read_parquet(ctx.inp('qc', b, 'pcadf_qc.parquet'))
        quant = _read_parquet(ctx.inp('quant', b, 'quant.parquet'))
        quant_se = _read_parquet(ctx.inp('quant', b, 'quant_se.parquet'))
        sel = _selection_matrix(pcadf, samples, mx)
        run_to_runid = samples['RunID'].to_dict()
        conditions = sorted(samples['Condition'].dropna().unique().tolist())
        batches = sorted(samples['Batch'].dropna().unique().tolist())
        limma_batches = [] if len(batches) <= 1 else batches[1:]

        # Per-run global missingness on the pre-feature-cut QC matrix (per MS
        # run for multiplexed data, broadcast to its channel-samples).
        miss = (sel.isna() | (sel == 0)).mean(axis=1)
        if mx:
            run_miss = samples.set_index('RunID')['MS.Run'].map(miss)
        else:
            run_miss = miss
        run_miss = run_miss.rename('global_missingness')
        run_miss_by_run = run_miss.rename(index={v: k for k, v in run_to_runid.items()})

        cov_frame = pd.DataFrame(index=sorted(samples.index))
        if p['missingness_covariate']:
            cov_frame['global_missingness'] = run_miss_by_run.reindex(cov_frame.index).fillna(0.0)
        for bt in limma_batches:
            cov_frame[bt] = (samples['Batch'].reindex(cov_frame.index) == bt).astype(float)
        extra_cols = []
        if extra is not None:
            key = samples['MS.Run'] if mx else samples['Run']
            for col in extra.columns:
                vals = key.map(extra[col]).reindex(cov_frame.index)
                if vals.isna().any():
                    raise ValueError(f'covariate {col!r} has no value for '
                                     f'{vals.index[vals.isna()][0]}')
                cov_frame[col] = vals.astype(float)
                extra_cols.append(col)

        def _build_design(focals):
            d = cov_frame.copy()
            for c in focals:
                d[c] = (samples['Condition'].reindex(d.index) == c).astype(float)
            return d

        groups, group_focals, mx_keys = [], {}, []
        reference = p['reference_condition'] if p['dea_scheme'] == 'reference' else None
        vs_mean = p['dea_scheme'] == 'vs-mean'
        meaningful = [c for c in conditions if c != 'unknown']
        if mx:
            groups, mx_keys = _channel_contrast_groups(
                cov_frame, samples, ctx.load_summary.get('dea_channels', []),
                tuple(p['channel_contrasts']), reference_condition=reference,
                dea_vs_mean=vs_mean)
        elif len(meaningful) < 2:
            print(f'  [{b}] fewer than 2 conditions ({meaningful}); no DE')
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

        dea, corrected, corrected_se = {}, quant.copy(), quant_se.copy()
        if groups:
            res = run_limpa_pipeline(ctx.inp('quant', b, 'limpa', 'y_protein.rds'),
                                     ctx.subdir(b, 'limpa'), groups, rscript=ctx.rscript)
            full0 = res['dea'][groups[0]['name']]

            # Batch / missingness / covariate correction from the first fit
            # (covariate coefficients are shared by all groups).
            miss_aligned = run_miss.reindex(quant.index).fillna(0.0)
            if p['missingness_covariate'] and 'Coef.global_missingness' in full0.columns:
                corrected = limma_covariate_correct(corrected, full0, miss_aligned,
                                                    coef_col='Coef.global_missingness')
                corrected_se = propagate_batch_correction_se(
                    corrected_se, full0['SE.global_missingness'], miss_aligned)
            batch_of = samples.set_index('RunID')['Batch']
            for bt in limma_batches:
                if f'Coef.{bt}' in full0.columns:
                    bvec = (batch_of.reindex(quant.index) == bt).astype(float)
                    corrected = limma_covariate_correct(corrected, full0, bvec, f'Coef.{bt}')
                    if f'SE.{bt}' in full0.columns:
                        corrected_se = propagate_batch_correction_se(
                            corrected_se, full0[f'SE.{bt}'], bvec)
            for col in extra_cols:
                if f'Coef.{col}' in full0.columns:
                    cvec = cov_frame[col].rename(index=run_to_runid).reindex(quant.index).fillna(0.0)
                    corrected = limma_covariate_correct(corrected, full0, cvec, f'Coef.{col}')
                    if f'SE.{col}' in full0.columns:
                        corrected_se = propagate_batch_correction_se(
                            corrected_se, full0[f'SE.{col}'], cvec)

            def _extract(full_df, cond, drop=()):
                names = {f'Coef.{cond}': 'Coef.cond', f'P.value.{cond}': 'P.value.cond',
                         f'adj.P.Val.{cond}': 'adj.P.Val.cond', f'SE.{cond}': 'SE.cond'}
                keep = [c for c in full_df.columns
                        if c in names or (c.startswith('Coef.') and c[5:] not in drop)]
                return full_df[keep].rename(columns=names)

            if mx:
                for key in mx_keys:
                    dea[key] = _extract(full0, key, drop=set(mx_keys) - {key})
            else:
                for g in groups:
                    for focal, ref in group_focals[g['name']]:
                        key = f'{focal}_vs_others' if vs_mean else f'{focal}_vs_{ref}'
                        dea[key] = _extract(res['dea'][g['name']], focal)

        corrected.to_parquet(ctx.path(b, 'corrected.parquet'))
        corrected_se.to_parquet(ctx.path(b, 'corrected_se.parquet'))
        n_sig = {}
        for key, df in dea.items():
            df.index.name = 'Protein.Group'
            ctx.table(df, f'dea_{key}.tsv', f'DE: {key}', branch=b,
                      caption='All quantified proteins (the feature cut is applied by later '
                              'stages). Coef.cond is the natural-log fold change.')
            n_sig[key] = int((df['adj.P.Val.cond'] < 0.05).sum()) if 'adj.P.Val.cond' in df else None
        opt.write_json(ctx.path(b, 'contrasts.json'), {
            'keys': list(dea), 'scheme': p['dea_scheme'], 'reference_condition': reference or '',
            'conditions': conditions, 'batches': batches,
            'design_terms': list(cov_frame.columns)})
        print(f'  [{b}] {len(dea)} comparison(s)'
              + (': ' + ', '.join(f'{k} ({v} at adj.P < 0.05)' for k, v in n_sig.items())
                 if dea else ''))
        out[b] = {'comparisons': n_sig, 'design_terms': list(cov_frame.columns)}
    ctx.summary = {'branches': out}


def _dea_tables(ctx, branch, kept=None):
    out = {}
    for key in _contrasts(ctx, branch).get('keys', []):
        df = pd.read_csv(ctx.inp('dea', branch, f'dea_{key}.tsv'), sep='\t', index_col=0)
        out[key] = df if kept is None else df.loc[df.index.intersection(kept)]
    return out


def stage_explore(ctx):
    p = ctx.params
    which = set(p['plots'])
    out = {}
    for b in ctx.branches:
        samples = _samples(ctx, b)
        kept = _kept_proteins(ctx, b)
        quant = _read_parquet(ctx.inp('quant', b, 'quant.parquet'))
        quant_se = _read_parquet(ctx.inp('quant', b, 'quant_se.parquet'))
        corrected = _read_parquet(ctx.inp('dea', b, 'corrected.parquet'))
        corrected_se = _read_parquet(ctx.inp('dea', b, 'corrected_se.parquet'))
        k = lambda m: m[kept.intersection(m.columns)]  # noqa: E731
        mats = {'quantified_uncorrected': (k(quant), k(quant_se)),
                'quantified_corrected': (k(corrected), k(corrected_se))}
        batches = sorted(samples['Batch'].unique().tolist())
        conditions = sorted(samples['Condition'].unique().tolist())
        run_labels = (samples.set_index('RunID')['Batch'] + '|'
                      + samples.set_index('RunID')['Condition'])
        if 'pca' in which:
            for tag, (m, _) in mats.items():
                try:
                    ret = plot_pca_3d(m, batches, conditions, {}, run_labels=run_labels,
                                      title=f'PCA ({tag.replace("_", " ")})')
                    ctx.fig(ret, f'pca_{tag}.png', f'PCA, {tag.split("_")[1]}', branch=b)
                except Exception as exc:
                    print(f'  [{b}] PCA {tag} failed: {exc}')
        if 'mds' in which:
            if quant.shape[0] < 3:
                print(f'  [{b}] MDS skipped (fewer than 3 samples)')
            for tag, (m, se) in mats.items():
                if m.shape[0] < 3:
                    break
                try:
                    coords = run_limpa_mds(m, se, ctx.path(b, f'mds_{tag}.csv'),
                                           top=p['mds_top'], rscript=ctx.rscript)
                    for f in (f'mds_{tag}_quant_input.csv', f'mds_{tag}_se_input.csv'):
                        if os.path.exists(ctx.path(b, f)):
                            os.remove(ctx.path(b, f))
                    ctx.fig(plot_mds_se(coords, batches, conditions, run_labels=run_labels,
                                        title=f'SE-weighted MDS ({tag.replace("_", " ")})'),
                            f'mds_{tag}.png', f'SE-weighted MDS, {tag.split("_")[1]}', branch=b,
                            caption='Distances approximate the leading z-statistic between '
                                    'samples, using limpa standard errors.')
                except Exception as exc:
                    print(f'  [{b}] MDS {tag} failed: {exc}')
        if 'id_depth' in which:
            counts = pd.read_csv(ctx.inp('load', b, 'id_counts.csv'), dtype={'Run': str})
            counts = counts.set_index('Run').loc[lambda d: d.index.isin(samples.index)]
            counts = counts.join(samples[['Batch', 'Condition']])
            ctx.table(counts, 'id_depth_by_run.csv', 'Identifications per analysed sample',
                      branch=b)
            conds = sorted(set(counts['Condition'].dropna()) - {'unknown'})
            conds += ['unknown'] if (counts['Condition'] == 'unknown').any() else []
            for kind in ('box', 'violin'):
                try:
                    ctx.fig(plot_id_depth_by_condition(counts, kind=kind, conditions=conds),
                            f'id_depth_{kind}.png', f'ID depth by condition ({kind})',
                            branch=b, caption='Protein groups and peptides per sample; '
                                              'Kruskal-Wallis p across conditions.')
                except Exception as exc:
                    print(f'  [{b}] ID depth {kind} plot failed: {exc}')
        if 'volcano' in which:
            for key, ldf in _dea_tables(ctx, b, kept).items():
                if 'Coef.cond' not in ldf.columns:
                    continue
                try:
                    ctx.fig(plot_volcano(ldf, coef_col='Coef.cond', pval_col='P.value.cond',
                                         title=key, xlim=(-p['volcano_xlim'], p['volcano_xlim']),
                                         ylim=(-1, p['volcano_ylim'])),
                            f'volcano_{key}.png', f'Volcano: {key}', branch=b)
                except Exception as exc:
                    print(f'  [{b}] volcano {key} failed: {exc}')
        out[b] = {'samples': int(len(samples)), 'proteins': int(len(kept))}
    ctx.summary = {'branches': out}


def stage_go(ctx):
    p = ctx.params
    out = {}
    for b in ctx.branches:
        kept = _kept_proteins(ctx, b)
        universe = list(_read_parquet(ctx.inp('qc', b, 'pcadf_qc.parquet')).columns)
        res = {}
        for key, ldf in _dea_tables(ctx, b, kept).items():
            if 'Coef.cond' not in ldf.columns:
                continue
            try:
                if p['go_method'] == 'clusterprofiler-universe':
                    up, down = go_enrichment_clusterprofiler(
                        ldf, conditions_col='Coef.cond', pval_col='P.value.cond',
                        fc_range=(p['fc_min'], p['fc_max']), pval_thresh=p['pval_thresh'],
                        orgdb=_ORGDB_MAP.get(p['go_organism'], 'org.Hs.eg.db'),
                        ont=p['go_ontology'], universe=universe,
                        output_dir=ctx.subdir(b, f'go_{key}'),
                        rscript=ctx.rscript)
                else:
                    up, down = go_enrichment(
                        ldf, conditions_col='Coef.cond', pval_col='P.value.cond',
                        fc_range=(p['fc_min'], p['fc_max']), pval_thresh=p['pval_thresh'],
                        organism=p['go_organism'])
            except Exception as exc:
                print(f'  [{b}] GO {key} failed: {exc}')
                res[key] = 'failed'
                continue
            for side, df in (('up', up), ('down', down)):
                if not df.empty:
                    ctx.table(df, f'go_{key}_{side}.tsv', f'GO {side}: {key}', branch=b,
                              index=False)
            res[key] = {'up': int(len(up)), 'down': int(len(down))}
            print(f'  [{b}] {key}: {len(up)} up, {len(down)} down GO terms')
        if not res:
            print(f'  [{b}] no DE comparisons; nothing to enrich')
        out[b] = res
    ctx.summary = {'branches': out}


def stage_rna(ctx):
    for b in ctx.branches:
        kept = _kept_proteins(ctx, b)
        corrected = _read_parquet(ctx.inp('dea', b, 'corrected.parquet'))
        _rna_protein_correlation(corrected[kept.intersection(corrected.columns)],
                                 ctx.params['rna_path'], os.path.join(ctx.dir, b))


def stage_turnover(ctx):
    p = ctx.params
    b = 'channels'
    samples = _samples(ctx, b)
    kept = _kept_proteins(ctx, b)
    quant = _read_parquet(ctx.inp('quant', b, 'quant.parquet'))
    quant_se = _read_parquet(ctx.inp('quant', b, 'quant_se.parquet'))
    pcadf = _read_parquet(ctx.inp('qc', b, 'pcadf_qc.parquet'))
    k = lambda m: m[kept.intersection(m.columns)]  # noqa: E731
    qfc = k(quant)
    smeta = samples.set_index('RunID')[['MS.Run', 'Channel', 'BioCondition', 'Batch',
                                        'Condition', 'Time']].reindex(qfc.index)
    ch_res = {'pcadf': qfc, 'se': k(quant_se), 'samples': smeta,
              'missing_mask': pcadf.isna().reindex(index=qfc.index, columns=qfc.columns)}
    runs = pd.read_csv(ctx.inp('qc', 'runs.csv'), dtype={'Run': str}).set_index('Run')
    ms_meta = runs.loc[runs['kept'], ['time', 'condition']]
    if ms_meta['time'].isna().all():
        raise ValueError('turnover needs a numeric pulse time per run (samples table)')
    dt = p['doubling_time']
    if dt and dt not in ('estimate', 'estimate_by_condition'):
        dt = float(dt)
    turnover = {'new': p['turnover_new'], 'old': p['turnover_old'],
                'use_imputed': p['turnover_use_imputed'], 'doubling_time': dt or None,
                'min_points': p['min_points'], 'min_times': p['min_times']}
    res = _run_turnover(ch_res, ms_meta, turnover, ctx.dir,
                        reference_condition=_contrasts(ctx, b).get('reference_condition') or None,
                        pval_thresh=p['pval_thresh'])
    for f in sorted(os.listdir(ctx.dir)):
        if f.endswith(('.tsv', '.csv')):
            ctx.tables.append({'file': f, 'title': f.rsplit('.', 1)[0].replace('_', ' '),
                               'caption': '', 'branch': '', 'rows': None})
    ctx.summary = {'fitted': int(res['fits']['k'].notna().sum()),
                   'comparisons': list(res['comparisons'])}


STAGE_FUNCS = {
    'load': stage_load, 'qc': stage_qc, 'features': stage_features, 'quant': stage_quant,
    'dea': stage_dea, 'explore': stage_explore, 'go': stage_go, 'rna': stage_rna,
    'turnover': stage_turnover,
}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def run(out, *, stages=None, through=None, force=False, config=None, rscript='Rscript'):
    """Run the analysis in *out* (``OUT/analysis.json``, or *config*, which is
    then written there).

    stages : list of stage ids to run even if current; their stale upstream
        stages run first.
    through : run the stale stages up to and including this one.
    Neither: every stale stage. force: rerun every stage in the plan.
    """
    os.makedirs(os.path.join(out, opt.STAGES_DIR), exist_ok=True)
    cfg_path = os.path.join(out, opt.CONFIG_FILE)
    if config is not None:
        opt.write_json(cfg_path, config)
    config = opt.read_json(cfg_path)
    if config is None:
        raise ValueError(f'no {opt.CONFIG_FILE} in {out}')
    resolved = opt.resolve(config)
    keys = opt.keys(resolved)
    for sid in list(stages or []) + ([through] if through else []):
        opt.stage(sid)
    if stages:
        targets, forced = list(stages), set(stages)
    elif through:
        targets, forced = opt.STAGE_IDS[:opt.STAGE_IDS.index(through) + 1], set()
    else:
        targets, forced = list(opt.STAGE_IDS), set()
    plan = opt.upstream_closure(targets)
    if force:
        forced = set(plan)

    run_path = os.path.join(out, opt.STAGES_DIR, opt.RUN_FILE)
    state = {'started': _now(), 'job_id': os.environ.get('SLURM_JOB_ID', ''),
             'plan': plan, 'requested': {'stages': list(stages or []), 'through': through or '',
                                         'force': bool(force)},
             'state': 'running', 'stages': {}}
    opt.write_json(run_path, state)
    print(f'Stages: {" ".join(plan)}', flush=True)

    for sid in plan:
        load_rec = opt.record(out, 'load')
        mx = (load_rec or {}).get('summary', {}).get('multiplexed') \
            if load_rec and load_rec.get('key') == keys['load'] else None
        ok, why = opt.applicable(sid, resolved['enabled'], mx)
        if not ok:
            print(f'[stage {sid}] skipped ({why})', flush=True)
            state['stages'][sid] = {'state': 'skipped', 'key': keys[sid], 'reason': why}
            continue
        rec = opt.record(out, sid)
        if rec and rec.get('key') == keys[sid] and sid not in forced:
            print(f'[stage {sid}] current', flush=True)
            state['stages'][sid] = {'state': 'current', 'key': keys[sid]}
            continue
        for d in opt.stage(sid)['deps']:
            drec = opt.record(out, d)
            if not drec or drec.get('key') != keys[d]:
                raise StageError(f'stage {sid}: upstream stage {d} is not current')
        _run_stage(out, sid, resolved['stages'][sid], keys, rscript, state, run_path)

    state.update(state='done', finished=_now())
    opt.write_json(run_path, state)
    print('Done.', flush=True)
    return state


def _run_stage(out, sid, params, keys, rscript, state, run_path):
    final = opt.stage_dir(out, sid)
    work = f'{final}.new'
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    t0 = time.time()
    state['stages'][sid] = {'state': 'running', 'key': keys[sid], 'started': _now()}
    opt.write_json(run_path, state)
    print(f'[stage {sid}] running', flush=True)
    ctx = StageContext(out, sid, params, work, rscript)
    try:
        STAGE_FUNCS[sid](ctx)
    except Exception as exc:
        plt.close('all')
        tb = traceback.format_exc()
        print(tb, flush=True)
        state['stages'][sid].update(state='failed', finished=_now(),
                                    error=f'{type(exc).__name__}: {exc}', traceback=tb[-4000:])
        state.update(state='failed', finished=_now())
        opt.write_json(run_path, state)
        shutil.rmtree(work, ignore_errors=True)
        raise StageError(f'stage {sid} failed: {exc}') from exc
    plt.close('all')
    rec = {'stage': sid, 'key': keys[sid], 'params': params,
           'deps': {d: keys[d] for d in opt.stage(sid)['deps']},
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
    state['stages'][sid].update(state='done', finished=rec['finished'], seconds=rec['seconds'])
    opt.write_json(run_path, state)
    print(f'[stage {sid}] done in {rec["seconds"]:.0f} s', flush=True)


# ---------------------------------------------------------------------------
# Results as Python objects (the run_pipeline return value)
# ---------------------------------------------------------------------------

def load_results(out):
    """Assemble finished stage outputs into :func:`run_pipeline`'s result dict."""
    sd = lambda sid, *p: os.path.join(opt.stage_dir(out, sid), *p)  # noqa: E731
    rec = {sid: opt.record(out, sid) for sid in opt.STAGE_IDS}
    if not rec['load']:
        raise ValueError(f'no finished stages in {out}')
    ls = rec['load']['summary']

    def _branch(b):
        samples = pd.read_csv(sd('qc', b, 'samples.csv'), dtype={'Run': str})
        pcadf = pd.read_parquet(sd('qc', b, 'pcadf_qc.parquet'))
        prot = pd.read_csv(sd('features', b, 'proteins.csv'), dtype={'Protein.Group': str})
        kept = pd.Index(prot.loc[prot['kept'], 'Protein.Group'])
        k = lambda m: m[kept.intersection(m.columns)]  # noqa: E731
        quant = pd.read_parquet(sd('quant', b, 'quant.parquet'))
        corrected = pd.read_parquet(sd('dea', b, 'corrected.parquet'))
        keys = (opt.read_json(sd('dea', b, 'contrasts.json'), {}) or {}).get('keys', [])
        dea = {}
        for key in keys:
            df = pd.read_csv(sd('dea', b, f'dea_{key}.tsv'), sep='\t', index_col=0)
            dea[key] = df.loc[df.index.intersection(kept)]
        go = {}
        if rec['go']:
            for key in keys:
                up, down = (sd('go', b, f'go_{key}_{s}.tsv') for s in ('up', 'down'))
                go[key] = tuple(pd.read_csv(f, sep='\t') if os.path.exists(f) else pd.DataFrame()
                                for f in (up, down))
        mds = {}
        for tag in ('quantified_uncorrected', 'quantified_corrected'):
            f = sd('explore', b, f'mds_{tag}.csv')
            if os.path.exists(f):
                mds[tag] = pd.read_csv(f, index_col=0).rename(columns={
                    'var.explained.1': 'var_explained_1', 'var.explained.2': 'var_explained_2'})
        f = sd('explore', b, 'id_depth_by_run.csv')
        res = {
            'pcadf_qc': pcadf,
            'pcadf': quant[kept.intersection(quant.columns)],
            'se': k(pd.read_parquet(sd('quant', b, 'quant_se.parquet'))),
            'corrected': k(corrected),
            'corrected_se': k(pd.read_parquet(sd('dea', b, 'corrected_se.parquet'))),
            'missing_mask': pcadf.isna().reindex(index=corrected.index,
                                                 columns=kept.intersection(corrected.columns)),
            'dea': dea, 'go_results': go, 'mds': mds,
            'id_counts': (pd.read_csv(f, index_col=0).drop(columns=['n_quantified'],
                                                            errors='ignore')
                          if os.path.exists(f) else None),
            'protein_genes': pd.read_csv(sd('quant', b, 'protein_genes.csv'), index_col=0),
            'peptide_quant': pd.read_parquet(sd('quant', b, 'peptide_quant.parquet')),
            'peptide_se': pd.read_parquet(sd('quant', b, 'peptide_se.parquet')),
        }
        if b == 'channels':
            s = samples.set_index('RunID')[['MS.Run', 'Channel', 'BioCondition', 'Batch',
                                            'Condition', 'Time']]
            res['samples'] = s.reindex(quant.index)
        return res

    if not ls.get('multiplexed'):
        return _branch('main')
    turnover = None
    if rec['turnover']:
        d = opt.stage_dir(out, 'turnover')
        rd = lambda f, **kw: (pd.read_csv(os.path.join(d, f), **kw)  # noqa: E731
                              if os.path.exists(os.path.join(d, f)) else None)
        cmp = {f[len('turnover_'):-4]: rd(f, sep='\t', index_col=0) for f in os.listdir(d)
               if f.startswith('turnover_') and f.endswith('.tsv')
               and f not in ('turnover_fits.tsv', 'turnover_rates.tsv')}
        rcmp = {f[len('rates_'):-4]: rd(f, sep='\t', index_col=0) for f in os.listdir(d)
                if f.startswith('rates_') and f.endswith('.tsv')}
        turnover = {'fraction_new': rd('fraction_new.csv', index_col=0),
                    'fraction_new_se': rd('fraction_new_se.csv', index_col=0),
                    'fits': rd('turnover_fits.tsv', sep='\t'), 'comparisons': cmp,
                    'rates': rd('turnover_rates.tsv', sep='\t'), 'rate_comparisons': rcmp,
                    'growth_estimate': rd('growth_rate_estimate.tsv', sep='\t')}
    info = {'found': ls.get('channels_found'), 'analysed': ls.get('channels_analysed'),
            'dea_channels': ls.get('dea_channels'), 'sum_channels': ls.get('sum_channels'),
            'normalize_channel': ls.get('normalize_channel') or None}
    f = sd('load', 'channel_normalization_shifts.csv')
    if os.path.exists(f):
        info['normalization_shifts'] = pd.read_csv(f, index_col=0)
    return {'channels': _branch('channels'),
            'total': _branch('total') if 'total' in ls.get('branches', []) else None,
            'turnover': turnover, 'channel_info': info}
