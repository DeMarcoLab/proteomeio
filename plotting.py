"""
proteomeio.plotting
===================
Plotting functions: PG counts, boxplots, 3-D PCA, volcano, std-vs-median,
Leiden clustering sweep, identification depth and run-cut diagnostics.
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore', message='FigureCanvasAgg is non-interactive')
from sklearn.decomposition import PCA
import scanpy as sc
import anndata


# ---------------------------------------------------------------------------
## Plotting
# ---------------------------------------------------------------------------

# PG count by run
def plot_pg_counts(fullprotdf, quan_col='PG.MaxLFQ', figsize=(15, 4)):
    """Bar chart of quantified protein-group counts per run."""
    counts = (
        fullprotdf[fullprotdf[quan_col].notna() & (fullprotdf[quan_col] != 0)]
        .groupby(['Run', 'Batch_Condition', 'Batch'])
        .size()
        .reset_index(name='n_proteins')
    )
    if counts.empty:
        raise ValueError(
            'plot_pg_counts: no quantified proteins found. '
            'If run names contain a contaminant keyword (e.g. "HeLa"), '
            'pass contam_keywords=[] to run_pipeline or fromreport.'
        )
    sns.set(style='whitegrid')
    fig = plt.figure(figsize=figsize)
    plt.ylim(0, counts['n_proteins'].max() + 1000)
    sns.barplot(data=counts, x='Run', y='n_proteins', hue='Batch_Condition')
    plt.xlabel('Run')
    plt.ylabel('Number of PGs')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
    return fig, counts


# Histogram of PG counts per batch
def plot_pg_hist(counts, figsize_per_batch=(6, 4)):
    """One histogram subplot per batch showing PG-count distribution."""
    batches = counts['Batch'].unique()
    n = len(batches)
    fig, axes = plt.subplots(1, n, figsize=(figsize_per_batch[0] * n,
                                             figsize_per_batch[1]),
                              sharey=True)
    if n == 1:
        axes = [axes]
    for ax, b in zip(axes, batches):
        subset = counts[counts['Batch'] == b]
        # A KDE needs two distinct values in every hue group.
        kde = bool(subset.groupby('Batch_Condition')['n_proteins'].nunique().min() > 1)
        sns.histplot(data=subset, x='n_proteins', hue='Batch_Condition',
                     bins=40, kde=kde, ax=ax)
        ax.set_title(f'Batch: {b}')
        ax.set_xlabel('Number of proteins')
        ax.set_ylabel('Frequency')
    plt.tight_layout()
    plt.show()
    return fig


# Quan distribution by run
def plot_quan_boxplots(df, quan_cols=None, figsize=(15, 30)):
    """Side-by-side boxplots of quantity columns per run.

    Parameters
    ----------
    df : DataFrame
        Long-form table with ``Run``, ``Batch_Condition``, and quantity cols.
    quan_cols : list[str] or None
        Columns to plot.  Defaults to ``['PG.MaxLFQ', 'log.Q.Value']``.
    """
    if quan_cols is None:
        quan_cols = ['PG.MaxLFQ', 'log.Q.Value']
    quan_cols = [c for c in quan_cols if c in df.columns]
    n = len(quan_cols)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=figsize, sharey=True)
    if n == 1:
        axes = [axes]
    for ax, col in zip(axes, quan_cols):
        ax.set_title(col)
        sns.boxplot(df.sort_values(by='Run'), x=col, y='Run',
                    hue='Batch_Condition', ax=ax)
    plt.tight_layout()
    plt.show()
    return fig


# PCA colored by batch and condition
def plot_pca_3d(pcadf, batches, conditions, clean_bybatch,
                colors=None, color_df=None, missingness_df=None,
                run_labels=None,
                n_components=3, figsize=(15, 15), title=None):
    """Three-panel 3-D PCA: batch/condition, mean expression, missingness.

    Parameters
    ----------
    pcadf : DataFrame
        Run × Protein matrix.
    batches, conditions : list
        Batch and condition labels.
    clean_bybatch : dict
        ``{batch: sub_df}`` used to determine which conditions exist
        in each batch.
    colors : dict or None
        ``{'batch|condition': color}`` mapping.
    run_labels : Series or None
        Maps run ID (index of pcadf) to a label string (e.g. condition or
        batch|condition).  When provided, panel 0 colors each run by its label
        using a discrete categorical palette and a legend.
    color_df : DataFrame or None
        Deprecated alias for ``missingness_df``.
    missingness_df : DataFrame or None
        Alternative DataFrame used to compute the "# Nonzero" values for the
        third subplot (e.g. pass the original non-imputed ``pcadf`` when
        plotting imputed data so missingness is meaningful).  When omitted,
        nonzero counts are taken from ``pcadf`` itself.
    title : str or None
        Optional super-title for the figure.
    """
    # missingness_df takes precedence; color_df kept for backwards compat
    _miss_src = missingness_df if missingness_df is not None else color_df

    zerodf = pcadf.fillna(0)
    pca = PCA(n_components=n_components).fit(zerodf)
    X = pca.transform(zerodf)

    mean_quan = pcadf.apply(lambda row: np.nanmean(row.values), axis=1).tolist()
    if _miss_src is not None:
        run_missingness = _miss_src.notna().sum(axis=1).reindex(zerodf.index).fillna(0)
    else:
        run_missingness = pcadf.notna().sum(axis=1)

    fig, axs = plt.subplots(1, 3, figsize=figsize,
                             subplot_kw={'projection': '3d'})
    if title:
        fig.suptitle(title, fontsize=11)
        fig.subplots_adjust(top=0.88)
    labels_list = [None, mean_quan, run_missingness]
    titles = ['Batch|Condition', 'Mean expression', '# Nonzero']

    for j, ax in enumerate(axs):
        if j == 0:
            if colors is not None:
                for batch in batches:
                    for condition in conditions:
                        key = f'{batch}|{condition}'
                        if key not in colors:
                            continue
                        mask = pcadf.index.to_series().str.contains(key, regex=False)
                        subX = X[mask.values]
                        if len(subX) == 0:
                            continue
                        ax.plot(subX[:, 0], subX[:, 1], subX[:, 2],
                                marker='o', linestyle='', color=colors[key],
                                label=key)
                ax.legend(bbox_to_anchor=(0., -0.5), loc='lower left')
            elif run_labels is not None:
                label_vals = run_labels.reindex(pcadf.index)
                unique_labels = list(label_vals.dropna().unique())
                if unique_labels:
                    palette = sns.color_palette('tab10', len(unique_labels))
                    legend_handles = []
                    for i, lbl in enumerate(unique_labels):
                        mask = (label_vals == lbl).fillna(False)
                        subX = X[mask.values]
                        if len(subX) == 0:
                            continue
                        ax.scatter(subX[:, 0], subX[:, 1], subX[:, 2],
                                   marker='o', color=palette[i])
                        legend_handles.append(
                            plt.Line2D([0], [0], marker='o', color='w',
                                       markerfacecolor=palette[i],
                                       markersize=8, label=str(lbl))
                        )
                    if legend_handles:
                        ax.legend(handles=legend_handles,
                                  bbox_to_anchor=(0., -0.5), loc='lower left',
                                  fontsize=8)
                else:
                    # run_labels index doesn't match pcadf.index — plot all grey
                    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c='steelblue')
            else:
                ax.scatter(X[:, 0], X[:, 1], X[:, 2], c='steelblue')
        else:
            scatter = ax.scatter(X[:, 0], X[:, 1], X[:, 2],
                                 c=labels_list[j], cmap='viridis')
            ax.legend(*scatter.legend_elements())
        ax.set(title=titles[j], xlabel='PC0', ylabel='PC1', zlabel='PC2')
        ax.xaxis.set_ticklabels([])
        ax.yaxis.set_ticklabels([])
        ax.zaxis.set_ticklabels([])
    plt.show()
    return fig, X, pca


# SE-weighted MDS ("leading z-statistic") scatter plot
def plot_mds_se(coords, batches, conditions, colors=None, run_labels=None,
                figsize=(7, 6), title=None):
    """Plot SE-weighted MDS coordinates from ``run_limpa_mds``.

    Unlike :func:`plot_pca_3d` (ordinary, unweighted PCA on raw log
    quantities), distances here approximate limpa's "leading z-statistic"
    between samples — see :func:`proteomeio.processing.run_limpa_mds` for
    details. Coloring conventions match ``plot_pca_3d``'s first panel.

    Parameters
    ----------
    coords : DataFrame
        Output of :func:`proteomeio.processing.run_limpa_mds` — indexed by
        Run, columns ``dim1``, ``dim2``, ``var_explained_1``, ``var_explained_2``.
    batches, conditions : list
        Batch and condition labels, used with *colors*.
    colors : dict or None
        ``{'batch|condition': color}`` mapping. Matched against *coords*'
        index via substring containment.
    run_labels : Series or None
        Maps run ID (index of *coords*) to a label string; colors each
        point by its label using a discrete categorical palette and a
        legend. Used when *colors* is not given.
    figsize : tuple
    title : str or None
        Optional plot title.

    Returns
    -------
    Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    plotted_any = False
    if colors is not None:
        for batch in batches:
            for condition in conditions:
                key = f'{batch}|{condition}'
                if key not in colors:
                    continue
                mask = coords.index.to_series().str.contains(key, regex=False)
                sub = coords.loc[mask]
                if sub.empty:
                    continue
                ax.scatter(sub['dim1'], sub['dim2'], color=colors[key], label=key)
                plotted_any = True
        if plotted_any:
            ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    elif run_labels is not None:
        label_vals = run_labels.reindex(coords.index)
        unique_labels = list(label_vals.dropna().unique())
        if unique_labels:
            palette = sns.color_palette('tab10', len(unique_labels))
            for i, lbl in enumerate(unique_labels):
                mask = (label_vals == lbl).fillna(False)
                sub = coords.loc[mask]
                if sub.empty:
                    continue
                ax.scatter(sub['dim1'], sub['dim2'], color=palette[i], label=str(lbl))
                plotted_any = True
            if plotted_any:
                ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)

    if not plotted_any:
        ax.scatter(coords['dim1'], coords['dim2'], c='steelblue')

    ve1 = coords['var_explained_1'].iloc[0] if 'var_explained_1' in coords.columns else None
    ve2 = coords['var_explained_2'].iloc[0] if 'var_explained_2' in coords.columns else None
    xlabel = 'Leading z-statistic dim 1' + (f' ({ve1:.1%})' if ve1 is not None else '')
    ylabel = 'Leading z-statistic dim 2' + (f' ({ve2:.1%})' if ve2 is not None else '')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


# Volcano plot
def plot_volcano(limma_df, coef_col='Coef.cond', pval_col='P.value.cond',
                 highlight=None, pcadf=None, xlim=(-4, 4), ylim=(-1, 25),
                 figsize=(8, 6), ax=None, title='Volcano plot',
                 adjust_text=True):
    """Volcano plot from limma results.

    Parameters
    ----------
    limma_df : DataFrame
        Limma result.
    highlight : list or None
        Protein IDs to highlight in red.
    pcadf : DataFrame or None
        If provided, points are colored by missingness fraction.
    ax : matplotlib.axes.Axes or None
        Axes to draw on. If None, a new figure is created.
    title : str
        Subplot title.
    adjust_text : bool
        If True (default), use adjustText to repel labels. Labels are
        always clamped to xlim/ylim regardless of this setting.
    """
    from adjustText import adjust_text as _adjust_text
    import matplotlib.colors as mcolors
    import matplotlib.cm as cm

    create_fig = ax is None
    if create_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    x = limma_df[coef_col]
    y = -np.log10(limma_df[pval_col])

    if pcadf is not None:
        frac_missing = limma_df.index.to_series().apply(
            lambda g: pcadf[g].isna().mean() if g in pcadf.columns else 0
        )
        norm = mcolors.Normalize(vmin=0, vmax=1)
        sc_ = ax.scatter(x, y, c=frac_missing, cmap=cm.viridis,
                         norm=norm, edgecolor='none', alpha=0.8)
        fig.colorbar(sc_, ax=ax, label='Fraction missing')
    else:
        ax.scatter(x, y, label='all genes')

    if highlight:
        hl_mask = limma_df.index.isin(highlight)
        ax.scatter(x[hl_mask], y[hl_mask], c='red', zorder=5,
                   label='highlighted')
        # Fix limits before placing/adjusting labels so coordinates are
        # interpreted in the final visible range, not the auto-scaled range.
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        texts = []
        for idx in limma_df.index[hl_mask]:
            xv = x.loc[idx]
            yv = y.loc[idx]
            # .loc returns a Series when the index is non-unique; take first scalar
            if hasattr(xv, '__len__'):
                xv = float(xv.iloc[0])
            if hasattr(yv, '__len__'):
                yv = float(yv.iloc[0])
            # Clamp initial position to visible region
            xv = float(np.clip(xv, xlim[0], xlim[1]))
            yv = float(np.clip(yv, ylim[0], ylim[1]))
            texts.append(ax.text(xv, yv, str(idx), color='red', fontsize=9))
        if adjust_text:
            _adjust_text(texts, ax=ax,
                         arrowprops=dict(arrowstyle='-', color='gray', lw=0.5))
            # Clamp again after adjustment in case labels drifted outside limits
            for t in texts:
                tx, ty = t.get_position()
                t.set_position((
                    float(np.clip(tx, xlim[0], xlim[1])),
                    float(np.clip(ty, ylim[0], ylim[1])),
                ))

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(coef_col)
    ax.set_ylabel(f'-log10({pval_col})')
    ax.set_title(title)
    ax.legend()
    if create_fig:
        plt.show()
        return fig


# Std vs coef.cond (gene-wise scatter)
def plot_std_vs_median(pca_bycondition, conditions,
                       genes_interest=None, figsize=(10, 8),
                       color_by_missing=False):
    """Gene-wise scatter: within-condition std vs median for each condition.

    Parameters
    ----------
    pca_bycondition : dict
        ``{condition: DataFrame}`` Run × Protein slices.
    conditions : list of str
        Two condition labels.
    genes_interest : dict or None
        ``{gene_name: protein_id}`` for labelling special points.
    color_by_missing : bool or DataFrame
        If False (default), points are colored by condition.
        If True, points are colored by the number of non-missing runs
        across all conditions combined (from ``pca_bycondition``).
        If a DataFrame is passed, missingness is computed from that
        DataFrame instead (like ``missingness_df`` in ``plot_pca_3d``).
    """
    from matplotlib.gridspec import GridSpec

    palette = list(sns.color_palette('tab10', len(conditions)))
    records = []
    for ci, cond in enumerate(conditions):
        df = pca_bycondition[cond]
        for gene in df.columns:
            vals = df[gene].dropna()
            if len(vals) == 0:
                continue
            records.append(dict(gene=gene, std=np.std(vals),
                                median=np.median(vals),
                                condition=cond, color=palette[ci]))

    rdf = pd.DataFrame(records)

    rdf = rdf.reset_index(drop=True)

    # Compute per-protein non-missing count when requested
    nonmissing_vals = None
    if color_by_missing is not False:
        if isinstance(color_by_missing, pd.DataFrame):
            miss_src = color_by_missing
        else:
            miss_src = pd.concat(list(pca_bycondition.values()), axis=0)
        # Build a plain dict for lookup so length is guaranteed to match rdf
        _count_series = miss_src.notna().sum(axis=0)
        _count_dict = {}
        for k, v in zip(_count_series.index, _count_series.values):
            _count_dict[k] = float(v)
        nonmissing_vals = np.array(
            [_count_dict.get(g, 0.0) for g in rdf['gene']], dtype=float
        )

    fig = plt.figure(figsize=figsize)
    gs = GridSpec(2, 1, height_ratios=[4, 1], hspace=0.05)
    ax_scatter = fig.add_subplot(gs[0])
    ax_histx = fig.add_subplot(gs[1], sharex=ax_scatter)

    if nonmissing_vals is not None:
        sc_ = ax_scatter.scatter(
            rdf['std'].to_numpy(), rdf['median'].to_numpy(),
            c=nonmissing_vals, cmap='viridis', alpha=0.6,
        )
        fig.colorbar(sc_, ax=ax_scatter, label='# non-missing runs')
    else:
        for ci, cond in enumerate(conditions):
            sub = rdf[rdf['condition'] == cond]
            ax_scatter.scatter(sub['std'], sub['median'],
                               alpha=0.6, color=palette[ci], label=cond)

    if genes_interest:
        gene_to_key = {v: k for k, v in genes_interest.items()}
        for _, row in rdf.iterrows():
            if row['gene'] in gene_to_key:
                label_color = 'black' if color_by_missing is not False else row['color']
                ax_scatter.text(row['std'], row['median'],
                                gene_to_key[row['gene']],
                                fontsize=10, fontweight='bold',
                                color=label_color, ha='right', va='bottom')

    ax_scatter.set_ylabel('Median Quantity')
    ax_scatter.set_title('Gene-wise: Std vs Median')
    if color_by_missing is False:
        ax_scatter.legend()

    # Use shared bin edges so condition histograms are directly comparable.
    std_all = rdf['std'].to_numpy(dtype=float)
    std_all = std_all[np.isfinite(std_all)]
    if std_all.size == 0:
        hist_bins = 30
    else:
        std_min = float(std_all.min())
        std_max = float(std_all.max())
        if std_min == std_max:
            eps = max(abs(std_min) * 0.01, 1e-6)
            hist_bins = np.linspace(std_min - eps, std_max + eps, 31)
        else:
            hist_bins = np.linspace(std_min, std_max, 31)

    for ci, cond in enumerate(conditions):
        sub = rdf[rdf['condition'] == cond]
        ax_histx.hist(sub['std'], bins=hist_bins, color=palette[ci],
                      histtype='stepfilled', alpha=0.5, label=cond)
        ax_histx.hist(sub['std'], bins=hist_bins, color=palette[ci],
                      histtype='step', linewidth=1.2)
    ax_histx.set_ylabel('Count')
    ax_histx.set_xlabel('Standard Deviation')
    plt.setp(ax_scatter.get_xticklabels(), visible=False)
    plt.tight_layout()
    plt.show()


# Leiden clustering sweep with silhouette scores
def leiden_sweep(data, n_comps=50, n_neighbors=10, k_range=range(1, 6),
                 res_grid=None, random_state=42, figsize=(18, 4)):
    """Sweep Leiden resolution to target k=1..5 clusters, plot 3-D PCA
    per k and a silhouette-score line plot.

    Parameters
    ----------
    data : DataFrame or np.ndarray
        Run × feature matrix (may be raw, harmony-corrected, or imputed).

    Returns
    -------
    labels_for_k : dict
        ``{k: np.ndarray}`` cluster labels.
    sil_scores : list
        Silhouette score for each k.
    """
    from sklearn.metrics import silhouette_score as sil

    if res_grid is None:
        res_grid = np.linspace(0.01, 5.0, 200)

    adata = sc.AnnData(np.asarray(data, dtype='float32').copy())
    sc.tl.pca(adata, n_comps=n_comps, svd_solver='arpack')
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_comps)

    labels_for_k = {}
    sil_scores = []
    res_used = {}

    for k in k_range:
        if k == 1:
            labels_for_k[k] = np.zeros(adata.n_obs, dtype=int)
            sil_scores.append(np.nan)
            res_used[k] = np.nan
            continue
        best, best_diff, best_res, found = None, np.inf, None, False
        for res in res_grid:
            sc.tl.leiden(adata, resolution=float(res),
                         key_added='leiden_tmp', random_state=random_state)
            labels = adata.obs['leiden_tmp'].astype('category').cat.codes.values
            diff = abs(len(np.unique(labels)) - k)
            if diff < best_diff:
                best_diff, best, best_res = diff, labels.copy(), float(res)
            if len(np.unique(labels)) == k:
                try:
                    score = sil(adata.obsm['X_pca'][:, :3], labels)
                except Exception:
                    score = np.nan
                labels_for_k[k] = labels
                sil_scores.append(score)
                res_used[k] = float(res)
                found = True
                break
        if not found:
            try:
                score = sil(adata.obsm['X_pca'][:, :3], best)
            except Exception:
                score = np.nan
            labels_for_k[k] = best
            sil_scores.append(score)
            res_used[k] = best_res

    # Plot
    X = adata.obsm['X_pca'][:, :3]
    fig = plt.figure(figsize=figsize)
    axs = [fig.add_subplot(1, len(k_range) + 1, i + 1, projection='3d')
           for i in range(len(k_range))]
    for idx, k in enumerate(k_range):
        ax = axs[idx]
        scatter = ax.scatter(X[:, 0], X[:, 1], X[:, 2],
                             c=labels_for_k[k], cmap='tab20')
        ax.set_title(f'k={k} (res={round(res_used.get(k, 0), 2)})')
    fig.colorbar(scatter, ax=axs, shrink=0.6)

    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.plot(list(k_range), sil_scores, marker='o')
    ax2.set_xlabel('k')
    ax2.set_ylabel('Silhouette score')
    ax2.set_xticks(list(k_range))
    ax2.set_title('Silhouette scores (Leiden)')
    plt.show()

    return labels_for_k, sil_scores


def plot_turnover_curves(frac, frac_se, time, condition, fits, proteins,
                         ncols=4, figsize_per=(3.2, 2.6)):
    """Fraction-new vs pulse time with fitted ``1 - exp(-k t)`` curves.

    Parameters
    ----------
    frac, frac_se : DataFrame
        MS run x Protein, from :func:`proteomeio.processing.fraction_new`.
    time, condition : Series
        Per-MS-run pulse time and condition.
    fits : DataFrame
        Output of :func:`proteomeio.processing.fit_turnover`.
    proteins : list
        Protein groups to draw, one panel each.
    """
    proteins = [p for p in proteins if p in frac.columns]
    n = max(len(proteins), 1)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(figsize_per[0] * ncols, figsize_per[1] * nrows))
    time = time.reindex(frac.index).astype(float)
    condition = condition.reindex(frac.index)
    conds = sorted(condition.dropna().unique())
    colors = dict(zip(conds, sns.color_palette('tab10', len(conds))))
    tgrid = np.linspace(0, np.nanmax(time.values), 100)
    fit_idx = fits.set_index(['Protein.Group', 'condition'])
    for ax, prot in zip(axes.ravel(), proteins):
        for cond in conds:
            runs = condition.index[condition == cond]
            ax.errorbar(time.loc[runs], frac.loc[runs, prot], yerr=frac_se.loc[runs, prot],
                        fmt='o', ms=3, color=colors[cond], alpha=0.8, label=cond)
            if (prot, cond) in fit_idx.index:
                k = fit_idx.loc[(prot, cond), 'k']
                if np.isfinite(k):
                    ax.plot(tgrid, 1 - np.exp(-k * tgrid), color=colors[cond], lw=1)
        ax.set_title(str(prot)[:30], fontsize=8)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel('time')
        ax.set_ylabel('fraction new')
    for ax in axes.ravel()[len(proteins):]:
        ax.axis('off')
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def plot_turnover_k_scatter(comparison, focal, ref, pval_thresh=0.05,
                            figsize=(5, 5), title=None):
    """Scatter of per-protein turnover rate k, *focal* vs *ref* condition.

    *comparison* is one value of
    :func:`proteomeio.processing.compare_turnover`'s output; proteins with
    ``adj.P.Val < pval_thresh`` are highlighted.
    """
    d = comparison.dropna(subset=[f'k_{focal}', f'k_{ref}'])
    d = d[(d[f'k_{focal}'] > 0) & (d[f'k_{ref}'] > 0)]
    sig = d['adj.P.Val'] < pval_thresh
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(d.loc[~sig, f'k_{ref}'], d.loc[~sig, f'k_{focal}'], s=4,
               color='grey', alpha=0.5, rasterized=True)
    ax.scatter(d.loc[sig, f'k_{ref}'], d.loc[sig, f'k_{focal}'], s=6,
               color='crimson', alpha=0.8, label=f'adj.P < {pval_thresh} ({sig.sum()})')
    if len(d):
        ax.set_xscale('log')
        ax.set_yscale('log')
        lo = min(d[f'k_{ref}'].min(), d[f'k_{focal}'].min())
        hi = max(d[f'k_{ref}'].max(), d[f'k_{focal}'].max())
        ax.plot([lo, hi], [lo, hi], color='black', lw=0.8, ls='--')
    ax.set_xlabel(f'k ({ref})')
    ax.set_ylabel(f'k ({focal})')
    ax.set_title(title or f'Turnover rate: {focal} vs {ref}')
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_synthesis_degradation(rates, figsize=(11, 4.4)):
    """Steady-state degradation and synthesis rates per protein, by condition.

    Left: degradation half-life (``ln 2 / k_deg``) histograms. Right:
    synthesis rate ``k_syn`` against degradation rate ``k_deg`` (log-log;
    proteins with ``k_deg <= 0`` are left out). *rates* is
    :func:`proteomeio.processing.turnover_rates`'s output.
    """
    conds = sorted(rates['condition'].dropna().unique())
    colors = dict(zip(conds, sns.color_palette('tab10', len(conds))))
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for cond in conds:
        d = rates[(rates['condition'] == cond) & (rates['k_deg'] > 0)
                  & np.isfinite(rates['k_syn'])]
        hl = d['deg_half_life']
        if len(hl):
            axes[0].hist(np.log10(hl), bins=60, histtype='step', lw=1.4, color=colors[cond],
                         label=f'{cond} (n={len(hl)}, median {hl.median():.1f})')
            axes[1].scatter(d['k_deg'], d['k_syn'], s=4, alpha=0.4, color=colors[cond],
                            label=cond, rasterized=True)
    axes[0].set_xlabel('log10 degradation half-life')
    axes[0].set_ylabel('proteins')
    axes[0].set_title('Degradation half-life (k - growth)')
    if len(axes[1].collections):
        axes[1].set_xscale('log')
        axes[1].set_yscale('log')
    axes[1].set_xlabel('k_deg')
    axes[1].set_ylabel('k_syn (abundance units / time)')
    axes[1].set_title('Synthesis vs degradation')
    for ax in axes:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def plot_growth_rate_fit(fits, estimate, bins=80, figsize=(6.5, 4.2)):
    """Turnover-rate histogram with :func:`estimate_growth_rate`'s fitted density.

    One panel per row of *estimate* (condition, or ``'all'`` pooled); the
    fitted growth rate and its CI are marked.
    """
    from .processing import growth_mixture_pdf
    n = len(estimate)
    fig, axes = plt.subplots(1, n, figsize=(figsize[0] * n, figsize[1]), squeeze=False)
    d_all = fits.dropna(subset=['k', 'k_se'])
    for ax, (_, est) in zip(axes.ravel(), estimate.iterrows()):
        d = d_all if est['condition'] == 'all' else d_all[d_all['condition'] == est['condition']]
        k, k_se = d['k'].to_numpy(float), d['k_se'].to_numpy(float)
        hi = np.quantile(k, 0.995)
        ax.hist(k[k <= hi], bins=bins, density=True, color='#BBBBBB', label=f'k (n={len(k)})')
        x = np.linspace(max(0, k.min()), hi, 400)
        dens = np.mean([growth_mixture_pdf(x, s_i, est, (k.min(), k.max()))
                        for s_i in k_se], axis=0)
        ax.plot(x, dens, color='black', lw=1.4, label='fitted mixture')
        mu = est['growth_rate']
        ax.axvline(mu, color='crimson', lw=1.2,
                   label=f'growth rate {mu:.4f} (Td {est["doubling_time"]:.1f})')
        if np.isfinite(est.get('growth_rate_lo', np.nan)):
            ax.axvspan(est['growth_rate_lo'], est['growth_rate_hi'], color='crimson', alpha=0.15)
        ax.set_xlabel('turnover rate k')
        ax.set_ylabel('density')
        ax.set_title(f'Growth rate from k distribution: {est["condition"]} '
                     f'(stable fraction {est["pi_stable"]:.2f})', fontsize=10)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig



_ID_METRICS = [('n_protein_groups', 'protein groups'), ('n_peptides', 'peptides')]
_ID_PALETTE = ['#4878CF', '#D65F5F', '#6ACC65', '#B47CC7', '#C4AD66', '#77BEDB']


def plot_id_depth_by_condition(counts, kind='box', conditions=None, metrics=None,
                               figsize_per_metric=(6.5, 4.8)):
    """Identified protein groups / peptides per run, one box or violin per condition.

    Parameters
    ----------
    counts : DataFrame
        One row per run with a ``Condition`` column and the metric columns
        (output of :func:`proteomeio.processing.run_id_counts`).
    kind : str
        ``'box'`` or ``'violin'``. Runs are overlaid as points either way.
    conditions : list or None
        Condition order (default: sorted).
    metrics : list of (column, label) or None
        Default: protein groups and peptides.

    The panel title gives the Kruskal-Wallis p across conditions when there
    are two or more.
    """
    from scipy import stats

    metrics = metrics or _ID_METRICS
    groups = conditions or sorted(counts['Condition'].dropna().unique())
    fig, axes = plt.subplots(1, len(metrics), squeeze=False,
                             figsize=(figsize_per_metric[0] * len(metrics),
                                      figsize_per_metric[1]))
    for ax, (col, nice) in zip(axes.ravel(), metrics):
        data = [counts.loc[counts['Condition'] == g, col].to_numpy(float) for g in groups]
        pos = [i for i, vals in enumerate(data, start=1) if len(vals)]
        colors = [_ID_PALETTE[(i - 1) % len(_ID_PALETTE)] for i in pos]
        if kind == 'violin':
            # violinplot needs 2+ distinct values per group for a KDE
            vpos = [i for i in pos if len(np.unique(data[i - 1])) > 1]
            if vpos:
                vp = ax.violinplot([data[i - 1] for i in vpos], positions=vpos, widths=0.7,
                                   showextrema=False, showmedians=True)
                for body, i in zip(vp['bodies'], vpos):
                    body.set_facecolor(_ID_PALETTE[(i - 1) % len(_ID_PALETTE)])
                    body.set_edgecolor('black')
                    body.set_linewidth(0.6)
                    body.set_alpha(0.45)
                vp['cmedians'].set_color('black')
                vp['cmedians'].set_linewidth(1.4)
        else:
            bp = ax.boxplot([data[i - 1] for i in pos], positions=pos, widths=0.55,
                            patch_artist=True, showfliers=False,
                            medianprops=dict(color='black', lw=1.4))
            for patch, colr in zip(bp['boxes'], colors):
                patch.set_facecolor(colr)
                patch.set_alpha(0.45)
        for i, colr in zip(pos, colors):
            vals = data[i - 1]
            jitter = np.linspace(-0.13, 0.13, len(vals))
            ax.plot(i + jitter, vals, 'o', ms=4, color=colr,
                    markeredgecolor='white', markeredgewidth=0.4, zorder=3)
            ax.annotate(f'n={len(vals)}', (i, vals.max()), textcoords='offset points',
                        xytext=(0, 7), ha='center', fontsize=8, color='#444444')
        title = f'{nice.capitalize()} per run by condition'
        nonempty = [d for d in data if len(d)]
        if len(nonempty) > 1 and len(np.unique(np.concatenate(nonempty))) > 1:
            title += f'\nKruskal-Wallis p = {stats.kruskal(*nonempty).pvalue:.3g}'
        ax.set_xticks(range(1, len(groups) + 1), groups,
                      rotation=30 if len(groups) > 4 else 0,
                      ha='right' if len(groups) > 4 else 'center')
        ax.set_xlabel('condition')
        ax.set_ylabel(f'identified {nice} per run')
        ax.set_title(title, fontsize=11)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(False)
    fig.suptitle('Identification depth by condition', fontsize=12)
    fig.tight_layout()
    return fig


def plot_run_cut(values, method, cut, label='identified peptides per run',
                 bins=30, figsize=(7.5, 4.5), ax=None, title=None):
    """Histogram of a per-run metric with the run-cut fit and cutoff.

    *cut* is the dict from :func:`proteomeio.processing.run_cut_smooth_min`
    (KDE overlay) or :func:`proteomeio.processing.run_cut_gmm` (component
    densities), or ``{'cutoff': x}`` for a manual threshold; *method* is
    ``'smooth-min'``, ``'gmm'`` or ``'manual'``. Draws into *ax* when given.
    """
    from scipy.stats import norm

    x = np.asarray(values, dtype=float)
    cutoff = cut.get('cutoff', np.nan)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    ax.hist(x, bins=bins, density=True, color='#BBBBBB', edgecolor='white',
            label=f'runs (n={len(x)})')
    if method == 'gmm' and cut.get('means') is not None:
        grid = np.linspace(x.min() - 0.1 * np.ptp(x), x.max() + 0.1 * np.ptp(x), 400)
        for (w, m, s), colr, name in zip(zip(cut['weights'], cut['means'], cut['sds']),
                                         ('#D65F5F', '#4878CF'), ('lower', 'upper')):
            ax.plot(grid, w * norm.pdf(grid, m, s), '--', color=colr, lw=1.4,
                    label=f'{name} component (mean {m:.0f}, w {w:.2f})')
        sub = f'BIC 1 comp {cut["bic1"]:.1f}, 2 comp {cut["bic2"]:.1f}'
    elif len(cut.get('grid', [])):
        ax.plot(cut['grid'], cut['density'], color='black', lw=1.2, label='smoothed density')
        sub = f'{len(cut["peaks"])} density peak(s)'
    else:
        sub = ''
    n_drop = int((x < cutoff).sum()) if np.isfinite(cutoff) else 0
    if np.isfinite(cutoff):
        ax.axvline(cutoff, color='black', ls=':', lw=1.5,
                   label=f'cutoff {cutoff:.0f} (drops {n_drop} run(s))')
    else:
        reason = cut.get('reason') or 'no lower mode'
        ax.plot([], [], ' ', label=f'no cut: {reason}')
    ax.set_xlabel(label)
    ax.set_ylabel('density')
    ax.set_title((title or f'Run cut ({method})') + (f'\n{sub}' if sub else ''), fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(False)
    fig.tight_layout()
    return fig
