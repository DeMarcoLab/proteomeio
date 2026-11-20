"""
proteomeio.rna
==============
RNA-seq alongside the proteins: reading an RNA table, mapping protein groups
to genes, abundance / fold-change / principal-component comparisons, RNA
differential expression (limma) and the overlap of DE genes and enriched
terms with the protein results. The RNA steps in :mod:`proteomeio.stages`
call these.

Genes are joined on upper-cased symbols (so mouse ``Actb`` meets ``ACTB``
from a protein annotation), but the RNA tables keep the symbols as given:
enrichment needs them in the case of the organism's annotation package.
Protein values are natural-log in the pipeline and log2 here.
"""
from __future__ import annotations

import os
import re
import subprocess

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from .plotting import _PAL, _tidy, _grid
except ImportError:  # running as a script
    from proteomeio.plotting import _PAL, _tidy, _grid  # type: ignore[no-redef]

LN2 = np.log(2)
SYMBOL_COLUMNS = ('gene_name', 'gene_symbol', 'symbol', 'Symbol', 'SYMBOL',
                  'external_gene_name', 'Genes', 'gene', 'Gene')
_ENSEMBL = re.compile(r'^ENS[A-Z]*G\d{6,}')
_C_BOTH, _C_PROT, _C_RNA, _C_NONE = '#B47CC7', '#4878CF', '#D65F5F', '#CCCCCC'


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def table_sep(path):
    return '\t' if re.search(r'\.(tsv|txt|tab)(\.gz)?$', str(path), re.I) else ','


def read_table(path, gene_column=''):
    """(genes x numeric columns, info) from a CSV / TSV whose rows are genes.

    Rows are named by gene symbol: *gene_column*; else the first of the usual
    symbol columns (gene_name, symbol, ...); else the first column. Every
    other numeric column is a sample (the samples table picks which)."""
    df = pd.read_csv(path, sep=table_sep(path))
    if df.shape[1] < 2:
        raise ValueError(f'{path}: expected a gene column and sample columns')
    df.columns = [str(c) for c in df.columns]
    id_col = df.columns[0]
    if gene_column:
        if gene_column not in df.columns:
            raise ValueError(f'{path}: no column {gene_column!r}')
        sym_col = gene_column
    else:
        sym_col = next((c for c in SYMBOL_COLUMNS if c in df.columns[1:]), id_col)
    sym = df[sym_col].astype('string').str.strip()
    num = df.drop(columns=list(dict.fromkeys([id_col, sym_col]))).select_dtypes('number')
    if num.empty:
        raise ValueError(f'{path}: no numeric (sample) columns')
    ok = (sym.notna() & (sym != '')).to_numpy()
    if not gene_column and ok.any() and sym[ok].str.match(_ENSEMBL).mean() > 0.5:
        raise ValueError(f'{path}: the rows are named by Ensembl gene IDs (column {sym_col!r}); '
                         'add a gene-symbol column (e.g. gene_name) or name it under '
                         '"Gene-symbol column"')
    mat = num[ok]
    mat.index = pd.Index(sym[ok].to_numpy(dtype=str), name='gene')
    return mat, {'symbol_column': sym_col, 'rows': int(len(df)), 'named_rows': int(ok.sum())}


def log_expression(mat, values, min_counts=10, min_samples=3):
    """(log2 genes x samples, filtered counts or None). Duplicate symbols are
    added (counts, linear values) or averaged (log values).

    counts : genes with >= min_counts in >= min_samples samples; log2 CPM
             (prior 0.5, as voom).
    linear : (TPM, FPKM, ...) log2(x + 1).
    log    : as given."""
    if values == 'counts':
        if (mat < 0).to_numpy().any():
            raise ValueError('counts must not be negative (choose another value type)')
        counts = mat.fillna(0).groupby(level=0).sum()
        keep = (counts >= min_counts).sum(axis=1) >= min(min_samples, counts.shape[1])
        counts = counts[keep]
        if counts.empty:
            raise ValueError(f'no gene has {min_counts} counts in {min_samples} samples')
        lib = counts.sum(axis=0)
        log = np.log2((counts + 0.5).div(lib + 1.0, axis=1) * 1e6)
        return log, counts
    if values == 'linear':
        lin = mat.clip(lower=0).groupby(level=0).sum(min_count=1)
        lin = lin[(lin.fillna(0) > 0).any(axis=1)]
        return np.log2(lin + 1), None
    return mat.groupby(level=0).mean().dropna(how='all'), None


def gene_key(index):
    return pd.Index([str(x).upper() for x in index], name='gene')


def by_key(log):
    """genes (symbols) x samples -> upper-cased symbols x samples."""
    out = log.copy()
    out.index = gene_key(log.index)
    return out.groupby(level=0).mean()


def protein_gene_map(genes_csv, proteins, fallback=None):
    """Protein.Group -> symbol (the first of DIA-NN's Genes) and key.

    *fallback*: a function {protein: symbol} (e.g. a mygene lookup) for the
    protein groups the report does not name."""
    sym = pd.Series(np.nan, index=pd.Index(list(proteins), name='Protein.Group'), dtype=object)
    if genes_csv and os.path.exists(genes_csv):
        g = pd.read_csv(genes_csv, index_col=0, dtype=str)
        if 'Genes' in g:
            first = g['Genes'].dropna().str.split(';').str[0].str.strip()
            sym = first[first != ''].reindex(sym.index).astype(object)
    source = 'report Genes'
    missing = sym.index[sym.isna()]
    if len(missing) and fallback is not None and sym.isna().mean() > 0.5:
        got = fallback(list(missing)) or {}
        sym.loc[missing] = [got.get(m) for m in missing]
        source = 'report Genes + mygene' if sym.notna().any() else source
    out = pd.DataFrame({'symbol': sym})
    out['key'] = [str(s).upper() if isinstance(s, str) and s else np.nan for s in sym]
    return out, source


def protein_by_gene(mat, gmap):
    """(samples x gene keys in log2, {key: protein group}) from a samples x
    protein groups matrix (natural log): per gene, the most abundant protein
    group mapped to it."""
    m = mat / LN2
    key = gmap['key'].reindex(m.columns)
    m = m.loc[:, key.notna().to_numpy()]
    key = key.dropna()
    best = m.mean().groupby(key.to_numpy()).idxmax()
    out = m[best.to_numpy()]
    out.columns = pd.Index(best.index, name='gene')
    return out, best


# ---------------------------------------------------------------------------
# Abundance comparisons
# ---------------------------------------------------------------------------

def corr(x, y, method='spearman'):
    """(r, p, n) over the pairs where both are finite."""
    from scipy import stats
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return np.nan, np.nan, int(ok.sum())
    f = stats.spearmanr if method == 'spearman' else stats.pearsonr
    r, p = f(x[ok], y[ok])
    return float(r), float(p), int(ok.sum())


def mean_abundance(prot, rna):
    """Per gene in both: protein mean over all samples (prot: samples x
    keys) and RNA mean (rna: keys x samples)."""
    common = prot.columns.intersection(rna.index)
    return pd.DataFrame({'protein_mean': prot[common].mean(),
                         'rna_mean': rna.loc[common].mean(axis=1)})


def condition_means(prot, prot_cond, rna, rna_cond, conds):
    """(protein, RNA) condition means, genes x conds."""
    pm = prot.groupby(prot_cond.reindex(prot.index).to_numpy()).mean().T.reindex(columns=conds)
    rm = rna.T.groupby(rna_cond.reindex(rna.columns).to_numpy()).mean().T.reindex(columns=conds)
    return pm, rm


def fc_vs_others(means):
    """Each condition's mean minus the mean of the other conditions' means."""
    return pd.DataFrame({c: means[c] - means.drop(columns=c).mean(axis=1) for c in means.columns})


def _colcorr(a, b, method):
    from scipy.stats import rankdata
    if method == 'spearman':
        a, b = rankdata(a, axis=0), rankdata(b, axis=0)
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    den = np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum(axis=0))
    with np.errstate(invalid='ignore', divide='ignore'):
        return (a * b).sum(axis=0) / den


def matched_gene_corr(prot, rna, pairs, method='spearman', n_perm=20, seed=0):
    """Per gene, the correlation of protein and RNA across matched samples
    (pairs: [(RNA sample, protein RunID)]), and a null from shuffled pairings."""
    common = prot.columns.intersection(rna.index)
    pm = prot.loc[[p for _, p in pairs], common].to_numpy(float)
    rm = rna.loc[common, [r for r, _ in pairs]].to_numpy(float).T
    obs = _colcorr(pm, rm, method)
    rng = np.random.default_rng(seed)
    null = np.concatenate([_colcorr(pm, rm[rng.permutation(len(rm))], method)
                           for _ in range(n_perm)])
    return pd.Series(obs, index=common), null[np.isfinite(null)]


def _top_variable(prot, rna, genes, n):
    """The n genes most variable in both (mean of the variance ranks)."""
    if not n or len(genes) <= n:
        return genes
    vp = prot[genes].var().rank()
    vr = rna.loc[genes].var(axis=1).rank()
    return (vp + vr).sort_values(ascending=False).index[:n]


def pair_matrix(prot, rna, pairs, n_genes=2000):
    """Correlation (across genes, each gene centred within its modality over
    the matched samples) of every matched RNA sample with every matched
    protein sample: RNA samples x protein samples."""
    rs = list(dict.fromkeys(r for r, _ in pairs))
    ps = list(dict.fromkeys(p for _, p in pairs))
    common = prot.columns.intersection(rna.index)
    pp, rr = prot.loc[ps, common], rna.loc[common, rs]
    ok = (pp.var() > 0) & (rr.var(axis=1) > 0)
    genes = _top_variable(pp, rr, common[ok.to_numpy()], n_genes)
    pc = (pp[genes] - pp[genes].mean()).to_numpy(float)
    rc = rr.loc[genes].sub(rr.loc[genes].mean(axis=1), axis=0).T.to_numpy(float)
    pc /= np.linalg.norm(pc, axis=1, keepdims=True)
    rc /= np.linalg.norm(rc, axis=1, keepdims=True)
    return pd.DataFrame(rc @ pc.T, index=rs, columns=ps)


def pc_alignment(prot, rna, n_pcs=5, n_genes=2000, n_perm=200, seed=0):
    """Principal components of each modality on the same genes (z-scored
    within each), compared by their gene loadings.

    Returns loadings correlations (protein PC x RNA PC), the variance each
    PC explains, the cosines of the principal angles between the two
    k-dimensional loading subspaces (1 = a shared direction) and their 95th
    percentiles when the RNA genes are shuffled."""
    common = prot.columns.intersection(rna.index)
    p_all, r_all = prot[common], rna.loc[common]
    ok = (p_all.var() > 0) & (r_all.var(axis=1) > 0) \
        & p_all.notna().all() & r_all.notna().all(axis=1)
    genes = _top_variable(p_all, r_all, common[ok.to_numpy()], n_genes)
    zp = p_all[genes]
    zp = ((zp - zp.mean()) / zp.std()).to_numpy(float)
    zr = r_all.loc[genes].T
    zr = ((zr - zr.mean()) / zr.std()).to_numpy(float)
    k = min(n_pcs, zp.shape[0] - 1, zr.shape[0] - 1, len(genes) - 1)
    if k < 1:
        raise ValueError('PC alignment needs at least 2 samples of each and 2 genes')

    def pcs(z):
        _, s, vt = np.linalg.svd(z, full_matrices=False)
        return vt[:k].T, (s ** 2 / (s ** 2).sum())[:k]

    vp, var_p = pcs(zp)
    vr, var_r = pcs(zr)

    def compare(a, b):
        c = np.corrcoef(a.T, b.T)[:k, k:]
        cos = np.linalg.svd(a.T @ b, compute_uv=False)
        return c, np.clip(cos, 0, 1)

    c, cos = compare(vp, vr)
    rng = np.random.default_rng(seed)
    null_c, null_cos = [], []
    for _ in range(n_perm):
        cc, co = compare(vp, vr[rng.permutation(len(vr))])
        null_c.append(np.abs(cc).max())
        null_cos.append(co)
    names_p = [f'Protein PC{i + 1}' for i in range(k)]
    names_r = [f'RNA PC{i + 1}' for i in range(k)]
    return {'loadings_corr': pd.DataFrame(c, index=names_p, columns=names_r),
            'var_protein': var_p, 'var_rna': var_r, 'cosines': cos,
            'cosines_null95': np.percentile(np.array(null_cos), 95, axis=0),
            'abs_corr_null95': float(np.percentile(null_c, 95)), 'genes': int(len(genes)),
            'loadings': pd.DataFrame(np.hstack([vp, vr]), index=genes,
                                     columns=names_p + names_r)}


# ---------------------------------------------------------------------------
# Abundance plots
# ---------------------------------------------------------------------------

def _density_scatter(ax, x, y, color='#4878CF'):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) > 3000:
        ax.hexbin(x, y, gridsize=70, bins='log', cmap='Blues', mincnt=1, linewidths=0)
    else:
        ax.scatter(x, y, s=5, alpha=0.4, color=color, linewidths=0, rasterized=True)
    if len(x) >= 3 and np.ptp(x) > 0:
        b = np.polyfit(x, y, 1)
        xl = np.array([x.min(), x.max()])
        ax.plot(xl, b[0] * xl + b[1], color='#D65F5F', lw=1.2)


def _rlabel(method):
    return 'ρ' if method == 'spearman' else 'r'


def plot_rna_pca(log, cond, n_genes=2000):
    """PC1/PC2 of the RNA samples (most variable genes), by condition."""
    x = log.dropna()
    x = x.loc[x.var(axis=1).sort_values(ascending=False).index[:n_genes]].T
    x = (x - x.mean()).to_numpy(float)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    var = s ** 2 / (s ** 2).sum()
    pc = u[:, :2] * s[:2]
    c = cond.reindex(log.columns).replace('', 'no condition').fillna('no condition')
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for i, k in enumerate(sorted(c.unique())):
        m = (c == k).to_numpy()
        ax.scatter(pc[m, 0], pc[m, 1] if pc.shape[1] > 1 else np.zeros(m.sum()),
                   color=_PAL[i % len(_PAL)], s=36, label=f'{k} ({int(m.sum())})')
    ax.set_xlabel(f'PC1 ({var[0]:.0%})')
    ax.set_ylabel(f'PC2 ({var[1]:.0%})' if len(var) > 1 else 'PC2')
    ax.set_title(f'RNA samples ({x.shape[1]:,} most variable genes)', fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1, 1))
    _tidy(ax)
    fig.tight_layout()
    return fig


def plot_abundance(ab, method, label=''):
    r, _, n = corr(ab['rna_mean'], ab['protein_mean'], method)
    fig, ax = plt.subplots(figsize=(5.4, 5))
    _density_scatter(ax, ab['rna_mean'], ab['protein_mean'])
    ax.set_xlabel('RNA, mean log2 expression (all samples)')
    ax.set_ylabel(f'Protein, mean log2 abundance ({label})' if label else
                  'Protein, mean log2 abundance')
    ax.set_title(f'Mean abundance per gene: {_rlabel(method)} = {r:.2f}, n = {n:,}', fontsize=11)
    _tidy(ax)
    fig.tight_layout()
    return fig


def plot_condition_fc(pfc, rfc, method):
    conds = list(pfc.columns)
    fig, axes = _grid(len(conds), w=4.0, h=3.8, ncol=4)
    lim = np.nanpercentile(np.abs(np.r_[pfc.to_numpy().ravel(), rfc.to_numpy().ravel()]), 99.5)
    for ax, c in zip(axes, conds):
        r, _, n = corr(rfc[c], pfc[c], method)
        _density_scatter(ax, rfc[c], pfc[c])
        ax.axhline(0, color='#999999', lw=0.6)
        ax.axvline(0, color='#999999', lw=0.6)
        ax.set_xlim(-lim, lim)
        ax.set_title(f'{c}: {_rlabel(method)} = {r:.2f} (n = {n:,})', fontsize=10)
        ax.set_xlabel('RNA log2 FC vs other conditions', fontsize=9)
        ax.set_ylabel('Protein log2 FC vs other conditions', fontsize=9)
        _tidy(ax)
    fig.suptitle('Condition fold changes (each condition vs the mean of the others)', fontsize=11)
    fig.tight_layout()
    return fig


def plot_fc_summary(stats, method):
    """Bar per shared condition: FC correlation, all genes and genes
    changing in either modality."""
    fig, ax = plt.subplots(figsize=(max(4.5, 0.7 * len(stats) + 2), 3.6))
    x = np.arange(len(stats))
    ax.bar(x - 0.2, stats['r_all'], 0.4, color=_PAL[0], label='all genes')
    ax.bar(x + 0.2, stats['r_changing'], 0.4, color=_PAL[1],
           label='genes with |log2 FC| ≥ 1 in either')
    ax.axhline(0, color='black', lw=0.6)
    ax.set_xticks(x, stats.index, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel(f'{_rlabel(method)}, protein vs RNA FC')
    ax.set_ylim(min(-0.1, np.nanmin(stats[['r_all', 'r_changing']].to_numpy()) - 0.05), 1)
    ax.legend(fontsize=8, frameon=False)
    _tidy(ax)
    fig.tight_layout()
    return fig


def plot_matched_genes(obs, null, method):
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    bins = np.linspace(-1, 1, 41)
    o = obs.dropna().to_numpy()
    ax.hist(null, bins=bins, density=True, color='#BBBBBB', label='shuffled pairs')
    ax.hist(o, bins=bins, density=True, histtype='step', lw=1.8, color=_PAL[0],
            label='matched pairs')
    ax.axvline(np.median(o), color=_PAL[0], ls='--', lw=1)
    ax.set_xlabel(f'per-gene {_rlabel(method)} across matched samples')
    ax.set_ylabel('density')
    ax.set_title(f'Protein vs RNA across samples: median {np.median(o):.2f} '
                 f'(shuffled {np.median(null):.2f}), {len(o):,} genes', fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    _tidy(ax)
    fig.tight_layout()
    return fig


def plot_pair_matrix(cm, pairs, rna_cond):
    """Heatmap of RNA sample x protein sample correlations, matched pairs boxed."""
    order = sorted(cm.index, key=lambda s: (str(rna_cond.get(s, '')), s))
    of = dict(pairs)
    cols = list(dict.fromkeys([of[s] for s in order if s in of] + list(cm.columns)))
    m = cm.loc[order, cols]
    n = max(len(order), len(cols))
    fig, ax = plt.subplots(figsize=(min(3 + 0.28 * len(cols), 16), min(2.5 + 0.28 * len(order), 16)))
    v = np.nanmax(np.abs(m.to_numpy())) or 1
    im = ax.imshow(m.to_numpy(), cmap='RdBu_r', vmin=-v, vmax=v, aspect='auto')
    for i, s in enumerate(order):
        if s in of and of[s] in cols:
            j = cols.index(of[s])
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=1.4, ec='black'))
    fs = 7 if n <= 40 else 5
    ax.set_yticks(range(len(order)), [f'{s} ({rna_cond.get(s, "")})' for s in order], fontsize=fs)
    ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=fs)
    ax.set_xlabel('protein sample')
    ax.set_ylabel('RNA sample')
    fig.colorbar(im, ax=ax, shrink=0.7, label='correlation (gene-centred)')
    ax.set_title('Matched samples should correlate best (boxed)', fontsize=10)
    fig.tight_layout()
    return fig


def plot_pc_alignment(res):
    c = res['loadings_corr']
    k = c.shape[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.2 + 0.55 * k + 4.2, 1.6 + 0.55 * k + 1.2),
                                   gridspec_kw={'width_ratios': [1.3, 1]})
    im = ax1.imshow(c.to_numpy(), cmap='RdBu_r', vmin=-1, vmax=1)
    for i in range(k):
        for j in range(k):
            v = c.iat[i, j]
            ax1.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7,
                     color='white' if abs(v) > 0.6 else 'black')
    ax1.set_xticks(range(k), [f'RNA PC{j + 1}\n{res["var_rna"][j]:.0%}' for j in range(k)],
                   fontsize=8)
    ax1.set_yticks(range(k), [f'Protein PC{i + 1} ({res["var_protein"][i]:.0%})'
                              for i in range(k)], fontsize=8)
    ax1.set_title(f'Gene-loading correlation ({res["genes"]:,} genes)\n'
                  f'shuffled genes: |r| < {res["abs_corr_null95"]:.2f} (95%)', fontsize=10)
    fig.colorbar(im, ax=ax1, shrink=0.8)
    x = np.arange(1, k + 1)
    ax2.bar(x, res['cosines'], color=_PAL[0], label='observed')
    ax2.plot(x, res['cosines_null95'], 'o--', color='#888888', ms=4,
             label='shuffled genes, 95th pct')
    ax2.set_xticks(x)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel('principal angle')
    ax2.set_ylabel('cosine (1 = shared direction)')
    ax2.set_title(f'Top-{k} PC subspaces', fontsize=10)
    ax2.legend(fontsize=8, frameon=False)
    _tidy(ax2)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# RNA differential expression
# ---------------------------------------------------------------------------

def scheme_contrasts(scheme, conditions, reference=''):
    """{key: {condition: weight}} named as the protein DE names them."""
    conds = sorted(conditions)
    if scheme == 'pairwise':
        return {f'{b}_vs_{a}': {b: 1.0, a: -1.0}
                for i, a in enumerate(conds) for b in conds[i + 1:]}
    if scheme == 'reference':
        if reference not in conds:
            raise ValueError(f'reference condition {reference!r} is not among the RNA '
                             f'conditions ({", ".join(conds)})')
        return {f'{c}_vs_{reference}': {c: 1.0, reference: -1.0} for c in conds if c != reference}
    if scheme == 'vs-mean':
        if len(conds) < 2:
            return {}
        return {f'{c}_vs_others': {c: 1.0, **{o: -1.0 / (len(conds) - 1) for o in conds if o != c}}
                for c in conds}
    raise ValueError(f'unknown comparison scheme {scheme!r}')


def protein_contrasts(info, de_params, rna_conditions, parse=None):
    """The protein DE's comparisons (contrasts.json, de_fit parameters) as
    weights over the RNA conditions. Returns ({key: weights}, [keys left
    out because the RNA lacks a condition they use])."""
    scheme, keys = info.get('scheme'), list(info.get('keys') or [])
    involved = info.get('involved') or {}
    rc = set(rna_conditions)
    if scheme == 'vs-mean':
        allw = scheme_contrasts('vs-mean', rc)
    elif scheme == 'custom' and parse is not None:
        allw = {k: {c: float(v) for c, v in w.items() if c and v}
                for k, w in parse(de_params.get('contrasts') or [], info.get('conditions') or []).items()}
    else:
        allw = {k: {inv[0]: 1.0, inv[1]: -1.0} for k, inv in involved.items() if len(inv) == 2}
    out, dropped = {}, []
    for k in keys:
        w = allw.get(k)
        if w and set(w) <= rc:
            out[k] = w
        else:
            dropped.append(k)
    return out, dropped


def run_limma(expr, conditions, contrasts, mode, padj, workdir, rscript='Rscript'):
    """limma on genes x samples *expr* (counts for mode 'voom', log values
    for 'trend'), design ~0 + condition. Returns {key: table indexed by gene
    with log2FC, AveExpr, t, P.Value, adj.P.Val}."""
    os.makedirs(workdir, exist_ok=True)
    conds = sorted(set(conditions))
    cname = {c: f'c{i + 1}' for i, c in enumerate(conds)}
    design = pd.DataFrame({cname[c]: (conditions == c).astype(float) for c in conds},
                          index=conditions.index)
    keys = list(contrasts)
    cm = pd.DataFrame({f'k{j + 1}': [contrasts[k].get(c, 0.0) for c in conds]
                       for j, k in enumerate(keys)}, index=[cname[c] for c in conds])
    files = [os.path.join(workdir, f) for f in ('expr.csv', 'design.csv', 'contrasts.csv')]
    expr[list(conditions.index)].to_csv(files[0])
    design.to_csv(files[1])
    cm.to_csv(files[2])
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rna_limma.r')
    r = subprocess.run([rscript, script, *files, mode, padj, workdir],
                       capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr)
        raise RuntimeError(f'rna_limma.r failed (exit {r.returncode}): {r.stderr.strip()[-300:]}')
    out = {}
    for j, k in enumerate(keys):
        t = pd.read_csv(os.path.join(workdir, f'contrast_{j + 1}.csv'), dtype={'gene': str})
        out[k] = t.set_index('gene')
    return out


_PADJ = {'BH': 'fdr_bh', 'BY': 'fdr_by', 'holm': 'holm', 'bonferroni': 'bonferroni'}


def run_deseq2(counts, conditions, contrasts, padj='BH', alpha=0.05, n_cpus=None):
    """DESeq2 (PyDESeq2) on genes x samples raw *counts*, design ~condition:
    median-of-ratios size factors, negative-binomial GLM, Wald tests, Cook's
    outlier and independent filtering, as the bulk RNA notebook. *contrasts*
    {key: {condition: weight}} become contrast vectors over the design
    coefficients. Returns {key: table indexed by gene with log2FC (unshrunk),
    AveExpr (log2 mean normalised count), t (Wald statistic), P.Value,
    adj.P.Val, baseMean, lfcSE}. adj.P.Val is NA for genes the independent
    filter or Cook's distance leaves out (as in DESeq2)."""
    try:
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.ds import DeseqStats
        from pydeseq2.default_inference import DefaultInference
    except ImportError as exc:
        raise RuntimeError('DESeq2 needs the Python package pydeseq2 (pip install "pydeseq2>=0.5") '
                           'in the environment running proteomeio, or choose limma-voom as the '
                           'RNA DE method') from exc
    samples = list(conditions.index)
    x = counts[samples].fillna(0)
    xi = x.round()
    if (x - xi).abs().to_numpy().max() > 1e-6:
        print('  counts are not whole numbers (estimated counts?): rounded for DESeq2')
    conds = sorted(set(conditions))
    # Safe level names for the formula; c1 (first sorted condition) is the baseline.
    cname = {c: f'c{i + 1}' for i, c in enumerate(conds)}
    obs = pd.DataFrame({'condition': pd.Categorical([cname[c] for c in conditions],
                                                    categories=[cname[c] for c in conds])},
                       index=pd.Index([str(s) for s in samples]))
    mat = pd.DataFrame(xi.T.to_numpy(dtype=int), index=obs.index,
                       columns=[str(g) for g in x.index])
    if n_cpus is None:
        try:
            n_cpus = len(os.sched_getaffinity(0))
        except AttributeError:
            n_cpus = os.cpu_count() or 1
    inference = DefaultInference(n_cpus=max(1, min(8, n_cpus)))
    dds = DeseqDataSet(counts=mat, metadata=obs, design='~condition', refit_cooks=True,
                       inference=inference, quiet=True)
    dds.deseq2()
    print(f'DESeq2 (PyDESeq2): {mat.shape[1]} genes x {mat.shape[0]} samples, size factors '
          + ', '.join(f'{v:.2f}' for v in np.asarray(dds.obs['size_factors'])))
    # The design row of each condition: a contrast over condition means is the
    # same combination of these rows over the coefficients.
    dm = dds.obsm['design_matrix']
    rows = {c: dm.loc[obs.index[obs['condition'] == cname[c]][0]].to_numpy(dtype=float)
            for c in conds}
    out = {}
    from statsmodels.stats.multitest import multipletests
    for k, w in contrasts.items():
        vec = sum(float(wt) * rows[c] for c, wt in w.items() if c in rows)
        ds = DeseqStats(dds, contrast=np.asarray(vec, dtype=float), alpha=alpha,
                        inference=inference, quiet=True)
        ds.summary()
        r = ds.results_df
        adj = r['padj'].astype(float)
        if padj != 'BH':
            ok = adj.notna() & r['pvalue'].notna()
            if ok.any():
                adj[ok] = multipletests(r.loc[ok, 'pvalue'], method=_PADJ[padj])[1]
        t = pd.DataFrame({'log2FC': r['log2FoldChange'].to_numpy(),
                          'AveExpr': np.log2(r['baseMean'].to_numpy() + 0.5),
                          't': r['stat'].to_numpy(), 'P.Value': r['pvalue'].to_numpy(),
                          'adj.P.Val': adj.to_numpy(), 'baseMean': r['baseMean'].to_numpy(),
                          'lfcSE': r['lfcSE'].to_numpy()},
                         index=pd.Index(x.index, name='gene'))
        out[k] = t
        print(f'{k}: {int((t["adj.P.Val"] < alpha).sum())} genes at adj. p < {alpha}')
    return out


def ora_lists(table, pval, fc_min, fc_max):
    lfc, sig = table['log2FC'], table['P.Value'] < pval
    up = table.index[(lfc > fc_min) & (lfc < fc_max) & sig]
    down = table.index[(lfc < -fc_min) & (lfc > -fc_max) & sig]
    return up, down


def plot_rna_volcanoes(tables, adj_p=0.05):
    keys = list(tables)
    fig, axes = _grid(len(keys), w=3.8, h=3.4, ncol=4)
    for ax, k in zip(axes, keys):
        t = tables[k]
        y = -np.log10(t['P.Value'].clip(lower=1e-300))
        sig = t['adj.P.Val'] < adj_p
        col = np.where(sig & (t['log2FC'] > 0), _PAL[1], np.where(sig, _PAL[0], _C_NONE))
        ax.scatter(t['log2FC'], y, c=col, s=3, linewidths=0, rasterized=True)
        ax.set_title(f'{k}\n{int((sig & (t["log2FC"] > 0)).sum())} up, '
                     f'{int((sig & (t["log2FC"] < 0)).sum())} down (adj. p < {adj_p})', fontsize=9)
        ax.set_xlabel('log2 FC', fontsize=8)
        ax.set_ylabel('-log10 p', fontsize=8)
        _tidy(ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Protein vs RNA DE
# ---------------------------------------------------------------------------

def gene_level_de(table, keys, fc, p, adj):
    """A DE table collapsed to gene keys (the row with the smallest p per
    gene): DataFrame key -> log2FC, P, adj."""
    k = pd.Series(keys, index=table.index).reindex(table.index)
    d = pd.DataFrame({'key': k.to_numpy(), 'log2FC': fc.to_numpy(), 'P': p.to_numpy(),
                      'adj': adj.to_numpy()}, index=table.index).dropna(subset=['key', 'P'])
    d = d.sort_values('P').drop_duplicates('key')
    return d.set_index('key')


def select_de(d, criterion, adj_p, fc_min, top_n):
    """Selected genes (up, down) of a gene-level table."""
    if criterion == 'top_n':
        top = d.sort_values('P').head(top_n)
        return set(top.index[top['log2FC'] > 0]), set(top.index[top['log2FC'] < 0])
    ok = (d['adj'] < adj_p) & (d['log2FC'].abs() >= fc_min)
    return set(d.index[ok & (d['log2FC'] > 0)]), set(d.index[ok & (d['log2FC'] < 0)])


def overlap_stats(a, b, universe):
    """Shared count, Jaccard, expected shared, Fisher odds ratio and p."""
    from scipy.stats import fisher_exact
    n = len(universe)
    a, b = a & universe, b & universe
    both = len(a & b)
    table = [[both, len(a - b)], [len(b - a), n - len(a | b)]]
    odds, p = fisher_exact(table, alternative='greater') if n else (np.nan, np.nan)
    return {'protein': len(a), 'rna': len(b), 'shared': both,
            'jaccard': both / len(a | b) if a | b else np.nan,
            'expected': len(a) * len(b) / n if n else np.nan,
            'odds_ratio': float(odds), 'p': float(p)}


def concordance_curve(dp, dr, kmax=1000):
    """Fraction of the top-k genes (smallest p, within the shared genes)
    that are top-k in both, for k = 1..kmax."""
    common = dp.index.intersection(dr.index)
    rp = dp.loc[common, 'P'].rank(method='first').sort_values().index.to_numpy()
    rr = dr.loc[common, 'P'].rank(method='first').sort_values().index.to_numpy()
    kmax = min(kmax, len(common))
    seen_p, seen_r, shared, out = set(), set(), 0, np.zeros(kmax)
    for i in range(kmax):
        a, b = rp[i], rr[i]
        if a == b:
            shared += 1
        else:
            shared += (a in seen_r) + (b in seen_p)
        seen_p.add(a)
        seen_r.add(b)
        out[i] = shared / (i + 1)
    return out, len(common)


def plot_de_overlap_summary(summary, criterion_text):
    """Per comparison and direction: protein-only / shared / RNA-only bars
    and the enrichment of the overlap."""
    s = summary[summary['direction'] != 'any']
    labels = [f'{k} {d}' for k, d in zip(s['comparison'], s['direction'])]
    y = np.arange(len(s))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 1.4 + 0.32 * len(s)),
                                   gridspec_kw={'width_ratios': [1.6, 1]}, sharey=True)
    po = (s['protein'] - s['shared']).to_numpy()
    sh = s['shared'].to_numpy()
    ro = (s['rna'] - s['shared']).to_numpy()
    ax1.barh(y, po, color=_C_PROT, label='protein only')
    ax1.barh(y, sh, left=po, color=_C_BOTH, label='both')
    ax1.barh(y, ro, left=po + sh, color=_C_RNA, label='RNA only')
    for yi, (a, b, c) in enumerate(zip(po, sh, ro)):
        ax1.text(a + b + c, yi, f'  {b}', va='center', fontsize=7)
    ax1.set_yticks(y, labels, fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlabel('genes (measured in both)')
    ax1.set_title(f'DE genes ({criterion_text})', fontsize=10)
    ax1.legend(fontsize=8, frameon=False, loc='lower right')
    _tidy(ax1)
    lor = np.log2(s['odds_ratio'].replace([np.inf, 0], np.nan).astype(float))
    ax2.barh(y, lor.fillna(0), color=[_C_BOTH if p < 0.05 else _C_NONE for p in s['p']])
    for yi, (v, p) in enumerate(zip(lor.fillna(0), s['p'])):
        ax2.text(v, yi, f'  p={p:.1g}', va='center', fontsize=7)
    ax2.axvline(0, color='black', lw=0.6)
    ax2.set_xlabel('log2 odds ratio of overlap (Fisher)')
    ax2.set_title('Overlap beyond chance', fontsize=10)
    _tidy(ax2)
    fig.tight_layout()
    return fig


def plot_de_fc_scatter(pairs, method):
    """Per comparison: protein vs RNA log2 FC, coloured by where it is DE."""
    keys = list(pairs)
    fig, axes = _grid(len(keys), w=4.0, h=3.8, ncol=4)
    for ax, k in zip(axes, keys):
        d = pairs[k]
        order = ['neither', 'RNA only', 'protein only', 'both']
        cols = {'neither': _C_NONE, 'RNA only': _C_RNA, 'protein only': _C_PROT, 'both': _C_BOTH}
        for cat in order:
            m = d['category'] == cat
            ax.scatter(d.loc[m, 'rna_log2FC'], d.loc[m, 'protein_log2FC'], s=4 if cat == 'neither' else 7,
                       color=cols[cat], linewidths=0, rasterized=True,
                       label=f'{cat} ({int(m.sum())})')
        r, _, n = corr(d['rna_log2FC'], d['protein_log2FC'], method)
        ax.axhline(0, color='#999999', lw=0.6)
        ax.axvline(0, color='#999999', lw=0.6)
        ax.set_title(f'{k}: {_rlabel(method)} = {r:.2f} (n = {n:,})', fontsize=9)
        ax.set_xlabel('RNA log2 FC', fontsize=8)
        ax.set_ylabel('protein log2 FC', fontsize=8)
        ax.legend(fontsize=6, frameon=False, markerscale=1.5)
        _tidy(ax)
    fig.tight_layout()
    return fig


def plot_concordance(curves):
    fig, ax = plt.subplots(figsize=(6, 4))
    kmax = 1
    for i, (k, (c, n)) in enumerate(curves.items()):
        x = np.arange(1, len(c) + 1)
        ax.plot(x, c, color=_PAL[i % len(_PAL)], lw=1.4, label=k)
        kmax = max(kmax, len(c))
        nmax = n
    x = np.arange(1, kmax + 1)
    ax.plot(x, x / max(nmax, 1), color='black', ls='--', lw=1, label='chance (k / genes)')
    ax.set_xscale('log')
    ax.set_ylim(0, 1)
    ax.set_xlabel('top k genes by p-value')
    ax.set_ylabel('fraction in both top-k lists')
    ax.set_title('Concordance at the top', fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    _tidy(ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Protein vs RNA enrichment
# ---------------------------------------------------------------------------

def _first_col(df, names):
    return next((c for c in names if c in df.columns), None)


def term_sets(tables):
    """{(comparison, direction): DataFrame indexed by term id with Description
    and padj}. GSEA tables are split by the sign of NES."""
    out = {}
    for (key, side), df in tables.items():
        if df is None or df.empty:
            continue
        idc = _first_col(df, ('ID', 'native', 'term_id', 'Term'))
        pc = _first_col(df, ('p.adjust', 'p_value', 'Adjusted P-value', 'padj'))
        dc = _first_col(df, ('Description', 'name', 'Term'))
        if idc is None or pc is None:
            continue
        d = pd.DataFrame({'Description': df[dc] if dc else df[idc], 'padj': df[pc].astype(float)})
        d.index = df[idc].astype(str)
        if side == 'gsea':
            nes = df[_first_col(df, ('NES', 'enrichmentScore'))].to_numpy(float)
            for s, m in (('up', nes > 0), ('down', nes < 0)):
                out[(key, s)] = d[m]
        else:
            out[(key, side)] = d
    return out


def plot_go_overlap(summary):
    s = summary
    labels = [f'{k} {d}' for k, d in zip(s['comparison'], s['direction'])]
    y = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(7.5, 1.4 + 0.32 * len(s)))
    po = (s['protein'] - s['shared']).to_numpy()
    sh = s['shared'].to_numpy()
    ro = (s['rna'] - s['shared']).to_numpy()
    ax.barh(y, po, color=_C_PROT, label='protein only')
    ax.barh(y, sh, left=po, color=_C_BOTH, label='both')
    ax.barh(y, ro, left=po + sh, color=_C_RNA, label='RNA only')
    for yi, (a, b, c, j) in enumerate(zip(po, sh, ro, s['jaccard'])):
        ax.text(a + b + c, yi, f'  {b} shared' + (f', J = {j:.2f}' if np.isfinite(j) else ''),
                va='center', fontsize=7)
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('significant terms')
    ax.set_title('Enriched terms: protein vs RNA', fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc='lower right')
    _tidy(ax)
    fig.tight_layout()
    return fig


def plot_shared_terms(shared, top_n=20):
    """Dot matrix of the top shared terms: per comparison and direction, the
    protein and RNA -log10 adjusted p."""
    if shared.empty:
        raise ValueError('no term is significant for both protein and RNA')
    shared = shared.copy()
    shared['score'] = -np.log10(shared[['protein_padj', 'rna_padj']].clip(lower=1e-300)).sum(axis=1)
    terms = (shared.groupby(['term', 'Description'])['score'].max()
             .sort_values(ascending=False).head(top_n).reset_index())
    cols = list(dict.fromkeys(zip(shared['comparison'], shared['direction'])))
    fig, ax = plt.subplots(figsize=(3.5 + 0.9 * len(cols) + 3, 1.2 + 0.3 * len(terms)))
    smax = -np.log10(shared[['protein_padj', 'rna_padj']].clip(lower=1e-300)).to_numpy().max()
    for yi, t in enumerate(terms['term']):
        sub = shared[shared['term'] == t]
        for _, row in sub.iterrows():
            xi = cols.index((row['comparison'], row['direction']))
            for dx, col, which in ((-0.18, _C_PROT, 'protein_padj'), (0.18, _C_RNA, 'rna_padj')):
                v = -np.log10(max(row[which], 1e-300))
                ax.scatter(xi + dx, yi, s=15 + 110 * v / smax, color=col, linewidths=0)
    ax.set_yticks(range(len(terms)),
                  [str(d)[:60] for d in terms['Description']], fontsize=8)
    ax.set_xticks(range(len(cols)), [f'{k}\n{d}' for k, d in cols], fontsize=7, rotation=45, ha='right')
    ax.set_xlim(-0.6, len(cols) - 0.4)
    ax.invert_yaxis()
    ax.scatter([], [], color=_C_PROT, label='protein')
    ax.scatter([], [], color=_C_RNA, label='RNA')
    ax.legend(fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1, 1))
    ax.set_title('Terms significant in both (size: -log10 adj. p)', fontsize=10)
    _tidy(ax)
    fig.tight_layout()
    return fig
