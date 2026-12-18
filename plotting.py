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

try:
    from .hits import points as hit_points, tag_points, tag_grid, tag_bands
except ImportError:   # standalone (python process.py ...)
    from proteomeio.hits import points as hit_points, tag_points, tag_grid, tag_bands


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
    tag_bands(plt.gca(), 'x', 'run', counts['Run'].unique())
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
        tag_bands(ax, 'y', 'run', df.sort_values(by='Run')['Run'].unique())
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
        hit_points(ax, X[:, 0], X[:, 1], 'run', pcadf.index, z=X[:, 2])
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
    hit_points(ax, coords['dim1'], coords['dim2'], 'run', coords.index)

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
                 adjust_text=True, xlabel=None):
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
    xlabel : str or None
        x-axis label (default: *coef_col*).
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
    hit_points(ax, x, y, 'protein', limma_df.index,
               labels=limma_df['Genes'] if 'Genes' in limma_df else None)
    ax.set_xlabel(xlabel or coef_col)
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
        hx, hy, hid = [], [], []
        for i, colr in zip(pos, colors):
            vals = data[i - 1]
            jitter = np.linspace(-0.13, 0.13, len(vals))
            ax.plot(i + jitter, vals, 'o', ms=4, color=colr,
                    markeredgecolor='white', markeredgewidth=0.4, zorder=3)
            hx += list(i + jitter)
            hy += list(vals)
            hid += list(counts.index[(counts['Condition'] == groups[i - 1]).to_numpy()])
            ax.annotate(f'n={len(vals)}', (i, vals.max()), textcoords='offset points',
                        xytext=(0, 7), ha='center', fontsize=8, color='#444444')
        hit_points(ax, hx, hy, 'run', hid)
        title = f'{nice.capitalize()} per run by condition'
        nonempty = [d for d in data if len(d)]
        if len(nonempty) > 1 and len(np.unique(np.concatenate(nonempty))) > 1:
            title += f'\nKruskal-Wallis p = {stats.kruskal(*nonempty).pvalue:.3g}'
        ax.set_xticks(range(1, len(groups) + 1), groups,
                      rotation=30 if len(groups) > 4 else 0,
                      ha='right' if len(groups) > 4 else 'center')
        ax.set_xlabel('condition')
        ax.set_ylabel(f'identified {nice} per run')
        # Counts: the axis starts at 0, with room above for the n= labels.
        top = max((float(np.nanmax(d)) for d in data if len(d)), default=1.0)
        ax.set_ylim(0, max(ax.get_ylim()[1], top * 1.08, 1.0))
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


# ---------------------------------------------------------------------------
# QC, DE diagnostics and enrichment plots (analysis plot steps)
# ---------------------------------------------------------------------------

_PAL = ['#4878CF', '#D65F5F', '#6ACC65', '#B47CC7', '#C4AD66', '#77BEDB', '#E1974C',
        '#8C8C8C', '#E377C2', '#17BECF']


def _tidy(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(False)


def _grid(n, w=4.6, h=3.8, ncol=3):
    ncol = max(1, min(ncol, n))
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return fig, axes.ravel()[:n]


def _cond_colors(conds):
    u = sorted(pd.unique(pd.Series(conds).astype(str)))
    return {c: _PAL[i % len(_PAL)] for i, c in enumerate(u)}


def plot_id_counts(runs, metrics=(('n_peptides', 'peptides'),
                                  ('n_protein_groups', 'protein groups'))):
    """Identifications per run, bars coloured by whether the run is kept.

    *runs*: one row per run (index = run) with the metric columns and an
    optional boolean ``kept``."""
    runs = runs.sort_index()
    kept = runs['kept'].astype(bool) if 'kept' in runs else pd.Series(True, index=runs.index)
    metrics = [(c, n) for c, n in metrics if c in runs]
    fig, axes = plt.subplots(len(metrics), 1, squeeze=False,
                             figsize=(max(7, 0.22 * len(runs) + 2), 3.2 * len(metrics)))
    for ax, (col, nice) in zip(axes.ravel(), metrics):
        ax.bar(range(len(runs)), runs[col].to_numpy(float),
               color=np.where(kept, '#4878CF', '#CCCCCC'))
        tag_bands(ax, 'x', 'run', runs.index)
        ax.set_ylabel(nice)
        ax.set_xticks(range(len(runs)), runs.index, rotation=90, fontsize=6)
        _tidy(ax)
    axes.ravel()[0].set_title('Identifications per run (grey: dropped)', fontsize=11)
    fig.tight_layout()
    return fig


OVERLAP_LABEL_MAX = 150    # more runs than this: no run labels (strips only)


def _overlap_cell(k):
    """Cell size (inches) of a k x k overlap heatmap: about 12 inches across
    beyond 30 rows, so 1000 runs still make a readable picture."""
    return 0.62 if k <= 8 else 0.36 if k <= 30 else 12 / k


def _segments(values):
    """[(start, stop, value)] of the runs of equal consecutive values."""
    out, start = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            out.append((start, i, values[start]))
            start = i
    return out


def _overlap_ax(fig, ax, frac, n, title, what, conditions=None, dropped=(), vmin=0.0,
                annotate_max=90, kind=None):
    """One overlap heatmap: cell (r, c) = fraction of column c's identifications
    also found in row r, written in the cell when there is room."""
    k = len(frac)
    cell = _overlap_cell(k)
    data = frac.to_numpy(float)
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#eeeeee')
    im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=vmin, vmax=1,
                   interpolation='nearest')
    if kind:
        tag_grid(ax, im, rows=(kind, frac.index), cols=(kind, frac.columns))
    ax.grid(False)
    dropped = set(map(str, dropped))
    if k <= OVERLAP_LABEL_MAX:
        lab_fs = min(9, max(3, cell * 72 * 0.45))
        labels = [f'{r}  ({int(n.get(r, 0)):,})' for r in frac.index]
        ax.set_xticks(range(k), labels, rotation=90 if k > 6 else 0, fontsize=lab_fs)
        ax.set_yticks(range(k), labels, fontsize=lab_fs)
        for tl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            if tl.get_text().split('  (')[0] in dropped:
                tl.set_color('#999999')
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    if k <= annotate_max:
        fs = min(10, max(3.2, cell * 72 * 0.3))
        norm = plt.Normalize(vmin, 1)
        for i in range(k):
            for j in range(k):
                v = data[i, j]
                if np.isnan(v):
                    continue
                txt = '1' if v >= 1 else '>.99' if v > 0.995 else f'{v:.2f}'.lstrip('0')
                ax.text(j, i, txt, ha='center', va='center', fontsize=fs,
                        color='white' if norm(v) < 0.55 else 'black')
    # Strips outside the matrix: condition, and (without labels) dropped runs.
    t = max(0.8, 0.025 * k)
    strips = []
    if conditions is not None:
        cond = pd.Series(conditions).astype(str)
        rowc = [cond.get(r, 'unknown') for r in frac.index]
        cols = _cond_colors(rowc)
        strips.append([cols[c] for c in rowc])
        handles = [plt.Line2D([], [], marker='s', ls='', color=v, label=c)
                   for c, v in cols.items()]
        if k > OVERLAP_LABEL_MAX and dropped:
            handles.append(plt.Line2D([], [], marker='s', ls='', color='#333333',
                                      label='dropped run'))
        ax.legend(handles=handles, fontsize=7, frameon=False, bbox_to_anchor=(1.18, 1),
                  loc='upper left', title='condition', title_fontsize=8)
    if k > OVERLAP_LABEL_MAX and dropped:
        strips.append(['#333333' if str(r) in dropped else 'none' for r in frac.index])
    wmin = max(1.0, k / 250)   # a lone dropped run still shows at 1000 runs
    for depth, colors in enumerate(strips):
        off = -0.5 - (depth + 1) * (t + 0.15 * t)
        for a, b, col in _segments(colors):
            if col == 'none':
                continue
            w = max(b - a, wmin)
            a = (a + b) / 2 - w / 2
            ax.add_patch(plt.Rectangle((a - 0.5, off), w, t, color=col, clip_on=False,
                                       lw=0))
            ax.add_patch(plt.Rectangle((off, a - 0.5), t, w, color=col, clip_on=False,
                                       lw=0))
    ax.set_xlabel(f'column: reference {what} set'
                  + (f' ({k} runs, grouped by condition)' if k > OVERLAP_LABEL_MAX else ''))
    ax.set_ylabel('row: found in')
    # Title and y label clear of the strips, whatever size the axes end up.
    ext = len(strips) * 1.15 * t / k
    if strips and k <= OVERLAP_LABEL_MAX:
        ax.set_title(title, fontsize=11, pad=8 + 22 * len(strips))
    else:   # no tick labels: place by the strips' extent in axes fractions
        ax.set_title(title, fontsize=11, y=1 + ext + 0.01, pad=4)
        if strips:
            ax.yaxis.set_label_coords(-ext - 0.015, 0.5)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02,
                 label=f'fraction of the column\'s {what} found in the row')


def plot_id_overlap(panels, what, ncol=2, vmin=0.0, kind=None):
    """Shared-identification heatmaps (see :func:`processing.id_overlap`).

    *panels*: dicts with ``frac``, ``n``, ``title`` and optionally
    ``conditions`` ({run: condition}, drawn as colour strips) and ``dropped``
    (runs drawn with grey labels; a dark strip when there are too many runs
    to label). Panels share the colour scale
    [vmin, 1]. *kind*: what rows and columns are (e.g. 'run'), to make them
    selectable (see :mod:`proteomeio.hits`)."""
    k = max(len(p['frac']) for p in panels)
    cell = _overlap_cell(k)
    side = max(3.5, cell * k + 2.5)
    fig, axes = _grid(len(panels), w=side + 2.6, h=side + 0.8, ncol=ncol)
    for ax, p in zip(axes, panels):
        _overlap_ax(fig, ax, p['frac'], p['n'], p['title'], what,
                    conditions=p.get('conditions'), dropped=p.get('dropped', ()), vmin=vmin,
                    kind=kind)
    fig.tight_layout()
    return fig


def plot_missingness_heatmap(pcadf, conditions=None, max_proteins=4000):
    """Missing (white) / measured (dark) per sample and protein. Proteins
    sorted by how often they are missing, samples grouped by condition."""
    m = pcadf.notna()
    order = m.sum(axis=0).sort_values(ascending=False).index
    if len(order) > max_proteins:
        order = order[np.linspace(0, len(order) - 1, max_proteins).astype(int)]
    if conditions is not None:
        cond = pd.Series(conditions).reindex(m.index).astype(str)
        rows = cond.sort_values(kind='stable').index
    else:
        rows = m.index
    mat = m.loc[rows, order].to_numpy(float)
    fig, ax = plt.subplots(figsize=(10, max(3, 0.18 * len(rows) + 1.5)))
    ax.grid(False)
    im = ax.imshow(mat, aspect='auto', cmap='Greys', interpolation='nearest', vmin=0, vmax=1)
    tag_grid(ax, im, rows=('run', rows), cols=('protein', order))
    ax.set_yticks(range(len(rows)), [str(r) for r in rows], fontsize=6)
    ax.set_xlabel(f'protein groups, most to least often measured (n = {m.shape[1]})')
    frac = 1 - m.to_numpy().mean()
    ax.set_title(f'Missing values: {frac:.1%} of the matrix', fontsize=11)
    fig.tight_layout()
    return fig


def plot_cv(pcadf, conditions, min_obs=2):
    """Coefficient of variation (linear scale) of each protein within each
    condition, over samples where it is measured (at least *min_obs*)."""
    lin = np.exp(pcadf)
    cond = pd.Series(conditions).reindex(pcadf.index).astype(str)
    data, labels = [], []
    for c in sorted(cond.unique()):
        sub = lin[cond == c]
        ok = sub.notna().sum() >= min_obs
        cv = (sub.loc[:, ok].std() / sub.loc[:, ok].mean() * 100).dropna()
        if len(cv):
            data.append(cv.to_numpy())
            labels.append(c)
    if not data:
        raise ValueError(f'no protein measured in {min_obs}+ samples of a condition')
    fig, ax = plt.subplots(figsize=(max(5, 1.1 * len(data) + 2), 4.5))
    vp = ax.violinplot(data, showextrema=False, showmedians=True)
    for b, i in zip(vp['bodies'], range(len(data))):
        b.set_facecolor(_PAL[i % len(_PAL)])
        b.set_alpha(0.5)
    for i, d in enumerate(data, start=1):
        ax.annotate(f'median {np.median(d):.1f}%', (i, np.percentile(d, 97)), ha='center',
                    fontsize=8, xytext=(0, 4), textcoords='offset points')
    ax.set_xticks(range(1, len(labels) + 1), labels, rotation=30 if len(labels) > 4 else 0,
                  ha='right' if len(labels) > 4 else 'center')
    ax.set_ylabel('CV (%)')
    ax.set_ylim(0, np.percentile(np.concatenate(data), 99.5) * 1.15)
    ax.set_title('Coefficient of variation within conditions', fontsize=11)
    _tidy(ax)
    fig.tight_layout()
    return fig


def plot_rank_abundance(pcadf):
    """Mean log intensity of each protein against its rank (dynamic range)."""
    mean = pcadf.mean().dropna().sort_values(ascending=False) / np.log(10)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    line, = ax.plot(np.arange(1, len(mean) + 1), mean.to_numpy(), '.', ms=2, color='#4878CF')
    tag_points(line, 'protein', mean.index)
    ax.set_xlabel('protein rank')
    ax.set_ylabel('mean log10 intensity')
    span = mean.iloc[0] - mean.iloc[-1] if len(mean) else 0
    ax.set_title(f'Rank abundance: {len(mean)} proteins, {span:.1f} orders of magnitude',
                 fontsize=11)
    _tidy(ax)
    fig.tight_layout()
    return fig


def plot_sample_corr(mat, conditions=None, title='Sample correlation'):
    """Pearson correlation between samples (pairwise-complete), clustered."""
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.spatial.distance import squareform
    corr = mat.T.corr(min_periods=10)
    corr = corr.fillna(corr.stack().min() if corr.notna().any().any() else 0)
    d = (1 - corr).clip(lower=0).to_numpy(copy=True)
    np.fill_diagonal(d, 0)
    order = leaves_list(linkage(squareform(d, checks=False), 'average')) if len(d) > 2 \
        else np.arange(len(d))
    c = corr.iloc[order, order]
    n = len(c)
    fig, ax = plt.subplots(figsize=(max(5, 0.22 * n + 3), max(4.5, 0.22 * n + 2)))
    im = ax.imshow(c.to_numpy(), cmap='viridis', interpolation='nearest')
    tag_grid(ax, im, rows=('run', c.index), cols=('run', c.columns))
    ax.set_xticks(range(n), [str(x) for x in c.columns], rotation=90, fontsize=6)
    ax.set_yticks(range(n), [str(x) for x in c.index], fontsize=6)
    ax.grid(False)
    if conditions is not None:
        cols = _cond_colors(conditions.values)
        cond = pd.Series(conditions).astype(str)
        for i, s in enumerate(c.columns):
            ax.add_patch(plt.Rectangle((i - 0.5, -1.6), 1, 0.9, color=cols.get(cond.get(s), '#ccc'),
                                       clip_on=False))
        handles = [plt.Line2D([], [], marker='s', ls='', color=v, label=k) for k, v in cols.items()]
        ax.legend(handles=handles, fontsize=7, frameon=False, bbox_to_anchor=(1.25, 1),
                  loc='upper left', title='condition', title_fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.04, label='Pearson r')
    ax.set_title(title, fontsize=11, pad=14)
    fig.tight_layout()
    return fig


def plot_pval_hist(tables, col='P.value.cond'):
    """P-value histogram per comparison (flat, with a peak near 0, when calibrated)."""
    tables = {k: v for k, v in tables.items() if col in v}
    if not tables:
        raise ValueError('no comparison has p-values')
    fig, axes = _grid(len(tables), 4.2, 3.2)
    for ax, (k, df) in zip(axes, tables.items()):
        ax.hist(df[col].dropna(), bins=40, range=(0, 1), color='#4878CF', edgecolor='white')
        ax.set_title(k, fontsize=9)
        ax.set_xlabel('p-value')
        _tidy(ax)
    fig.tight_layout()
    return fig


def plot_ma(tables, mean_abund, adj_p=0.05):
    """log2 fold change against mean log2 abundance, significant proteins in colour."""
    fig, axes = _grid(len(tables), 4.6, 3.8)
    a = mean_abund / np.log(2)
    for ax, (k, df) in zip(axes, tables.items()):
        x = a.reindex(df.index)
        y = df['Coef.cond'] / np.log(2)
        sig = (df.get('adj.P.Val.cond', pd.Series(1, index=df.index)) < adj_p).to_numpy()
        up, dn = sig & (y > 0).to_numpy(), sig & (y < 0).to_numpy()
        ax.scatter(x[~sig], y[~sig], s=3, color='#BBBBBB', rasterized=True)
        ax.scatter(x[up], y[up], s=4, color='#D65F5F', label=f'up {up.sum()}')
        ax.scatter(x[dn], y[dn], s=4, color='#4878CF', label=f'down {dn.sum()}')
        hit_points(ax, x, y, 'protein', df.index,
                   labels=df['Genes'] if 'Genes' in df else None)
        ax.axhline(0, color='black', lw=0.6)
        ax.set_title(k, fontsize=9)
        ax.set_xlabel('mean log2 abundance')
        ax.set_ylabel('log2 FC')
        ax.legend(fontsize=7, frameon=False, markerscale=2)
        _tidy(ax)
    fig.tight_layout()
    return fig


def plot_se_trend(tables, mean_abund):
    """Standard error of each comparison against mean abundance, with the
    binned median (the mean-variance trend the moderated test relies on)."""
    tables = {k: v for k, v in tables.items() if 'SE.cond' in v}
    if not tables:
        raise ValueError('no comparison has standard errors')
    fig, axes = _grid(len(tables), 4.4, 3.6)
    a = mean_abund / np.log(2)
    for ax, (k, df) in zip(axes, tables.items()):
        x = a.reindex(df.index).to_numpy()
        y = (df['SE.cond'] / np.log(2)).to_numpy()
        ok = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[ok], y[ok], s=3, color='#999999', rasterized=True)
        hit_points(ax, x[ok], y[ok], 'protein', df.index[ok],
                   labels=df['Genes'][ok] if 'Genes' in df else None)
        if ok.sum() > 20:
            bins = np.quantile(x[ok], np.linspace(0, 1, 21))
            idx = np.clip(np.digitize(x[ok], bins[1:-1]), 0, 19)
            med = [np.median(y[ok][idx == i]) if (idx == i).any() else np.nan for i in range(20)]
            ax.plot((bins[1:] + bins[:-1]) / 2, med, color='#D65F5F', lw=1.6)
        ax.set_title(k, fontsize=9)
        ax.set_xlabel('mean log2 abundance')
        ax.set_ylabel('SE of log2 FC')
        _tidy(ax)
    fig.tight_layout()
    return fig


def plot_de_overlap(tables, adj_p=0.05, max_sets=10, max_bars=25):
    """UpSet-style overlap of significant proteins between comparisons."""
    sets = {k: set(df.index[df.get('adj.P.Val.cond', pd.Series(1, index=df.index)) < adj_p])
            for k, df in tables.items()}
    sets = dict(list(sets.items())[:max_sets])
    names = list(sets)
    if not names:
        raise ValueError('no comparisons')
    allp = set().union(*sets.values())
    combo = pd.Series({p: tuple(p in sets[n] for n in names) for p in allp}, dtype=object)
    counts = combo.value_counts().head(max_bars) if len(combo) else pd.Series(dtype=int)
    if counts.empty:
        fig, ax = plt.subplots(figsize=(6, 2.2))
        ax.axis('off')
        ax.text(0.5, 0.5, f'No protein is significant (adj. p < {adj_p}) in any of the '
                f'{len(names)} comparisons', ha='center', va='center', fontsize=10, wrap=True)
        return fig
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(6, 0.4 * len(counts) + 3),
                                                  2.8 + 0.3 * len(names)),
                                   gridspec_kw={'height_ratios': [3, max(1, 0.25 * len(names))]},
                                   sharex=True)
    x = np.arange(len(counts))
    ax1.bar(x, counts.to_numpy(), color='#4878CF')
    for xi, v in zip(x, counts.to_numpy()):
        ax1.annotate(str(v), (xi, v), ha='center', fontsize=7, xytext=(0, 2),
                     textcoords='offset points')
    ax1.set_ylabel('proteins')
    ax1.set_title(f'Significant proteins (adj. p < {adj_p}) shared between comparisons',
                  fontsize=11)
    _tidy(ax1)
    for xi, c in zip(x, counts.index):
        on = [i for i, f in enumerate(c) if f]
        ax2.scatter([xi] * len(names), range(len(names)), color='#DDDDDD', s=30)
        ax2.scatter([xi] * len(on), on, color='black', s=30)
        if len(on) > 1:
            ax2.plot([xi, xi], [min(on), max(on)], color='black', lw=1.2)
    ax2.set_yticks(range(len(names)), [f'{n} ({len(sets[n])})' for n in names], fontsize=7)
    ax2.set_xticks([])
    ax2.invert_yaxis()
    for s in ax2.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return fig


def plot_de_heatmap(mat, conditions, proteins, title='Top DE proteins', labels=None):
    """Z-scored abundance of *proteins* (rows, clustered) across samples
    (columns, grouped by condition)."""
    from scipy.cluster.hierarchy import linkage, leaves_list
    m = mat.reindex(columns=[p for p in proteins if p in mat.columns]).T
    if m.shape[0] < 2:
        raise ValueError('fewer than 2 proteins to show')
    z = m.sub(m.mean(axis=1), axis=0).div(m.std(axis=1).replace(0, np.nan), axis=0).fillna(0)
    rows = leaves_list(linkage(z.to_numpy(), 'average', metric='correlation')) \
        if z.shape[0] > 2 else np.arange(z.shape[0])
    cond = pd.Series(conditions).reindex(z.columns).astype(str)
    cols = cond.sort_values(kind='stable').index
    z = z.iloc[rows][cols]
    fig, ax = plt.subplots(figsize=(max(6, 0.2 * z.shape[1] + 3), max(4, 0.16 * z.shape[0] + 2)))
    ax.grid(False)
    im = ax.imshow(z.to_numpy(), aspect='auto', cmap='RdBu_r', vmin=-2.5, vmax=2.5,
                   interpolation='nearest')
    ylab = [str((labels or {}).get(p, p))[:30] for p in z.index]
    tag_grid(ax, im, rows=('protein', z.index, [str((labels or {}).get(p, p)) for p in z.index]),
             cols=('run', z.columns))
    ax.set_yticks(range(z.shape[0]), ylab, fontsize=6 if z.shape[0] > 40 else 7)
    ax.set_xticks(range(z.shape[1]), [str(c) for c in z.columns], rotation=90, fontsize=6)
    cc = _cond_colors(cond.values)
    for i, s in enumerate(z.columns):
        ax.add_patch(plt.Rectangle((i - 0.5, -1.6), 1, 0.9, color=cc[cond[s]], clip_on=False))
    handles = [plt.Line2D([], [], marker='s', ls='', color=v, label=k) for k, v in cc.items()]
    ax.legend(handles=handles, fontsize=7, frameon=False, bbox_to_anchor=(1.18, 1),
              loc='upper left')
    fig.colorbar(im, ax=ax, fraction=0.03, label='z-score')
    ax.set_title(title, fontsize=11, pad=14)
    fig.tight_layout()
    return fig


def _ratio(x):
    try:
        a, b = str(x).split('/')
        return float(a) / float(b)
    except (ValueError, ZeroDivisionError):
        return np.nan


def plot_enrich_dot(tables, top_n=15, notes=None):
    """Dot plot per enrichment list: the top terms by adjusted p; x = gene
    ratio (ORA) or NES (GSEA), size = genes, colour = -log10 adjusted p.

    A list that is empty or None gets an empty panel saying why: its entry
    in *notes*, or "no enriched terms"."""
    notes = notes or {}
    if not tables:
        fig, ax = plt.subplots(figsize=(6, 2.2))
        ax.axis('off')
        ax.text(0.5, 0.5, notes.get('', 'No enrichment results to show'), ha='center',
                va='center', fontsize=10, wrap=True)
        return fig
    fig, axes = _grid(len(tables), 6.4, max(3, 0.28 * top_n + 1.2), ncol=2)
    for ax, (k, df) in zip(axes, tables.items()):
        if df is None or not len(df):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(0.5, 0.5, notes.get(k, 'no enriched terms'), ha='center', va='center',
                    fontsize=9, color='#666666', transform=ax.transAxes)
            ax.set_title(k, fontsize=9)
            _tidy(ax)
            continue
        padj = 'p.adjust' if 'p.adjust' in df else next((c for c in df if 'adj' in c.lower()), None)
        d = df.sort_values(padj).head(top_n) if padj else df.head(top_n)
        desc = d.get('Description', d.iloc[:, 0]).astype(str).str.slice(0, 50)
        if 'NES' in d:
            x, xl = d['NES'].astype(float), 'NES'
        elif 'GeneRatio' in d:
            x, xl = d['GeneRatio'].map(_ratio), 'gene ratio'
        else:
            x, xl = pd.Series(np.arange(len(d)), index=d.index), ''
        size = d.get('Count', d.get('setSize', pd.Series(10, index=d.index))).astype(float)
        col = -np.log10(d[padj].astype(float).clip(lower=1e-300)) if padj else 1
        y = np.arange(len(d))[::-1]
        sc_ = ax.scatter(x, y, s=20 + 120 * size / max(size.max(), 1), c=col, cmap='viridis')
        ax.set_yticks(y, desc, fontsize=7)
        ax.set_xlabel(xl)
        ax.set_title(k, fontsize=9)
        fig.colorbar(sc_, ax=ax, fraction=0.04, label='-log10 adj. p')
        _tidy(ax)
    fig.tight_layout()
    return fig


def plot_cell_sizes(log2_size, conditions):
    """Estimated log2 cell size per sample (index), as points by condition."""
    cond = pd.Series(conditions).reindex(log2_size.index).astype(str)
    levels = sorted(cond.unique())
    cc = _cond_colors(cond.values)
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(max(4, 1.2 * len(levels) + 2), 4))
    for i, c in enumerate(levels):
        v = log2_size[cond == c].to_numpy(float)
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=18, alpha=0.8,
                   color=cc.get(c, '#4878CF'))
        ax.hlines(np.median(v), i - 0.3, i + 0.3, color='black', lw=1)
    ax.axhline(0, color='grey', lw=0.6, ls=':')
    ax.set_xticks(range(len(levels)), levels, rotation=45, ha='right')
    ax.set_ylabel('log2 cell size (relative)')
    _tidy(ax)
    fig.tight_layout()
    return fig


def plot_norm_compare(before, after, conditions=None, method=''):
    """Per-sample intensity densities and boxes, before and after normalisation
    (log2 precursor intensities; samples as columns)."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), gridspec_kw={'height_ratios': [1, 1.2]})
    cc = _cond_colors(pd.Series(conditions).reindex(before.columns).astype(str).values) \
        if conditions is not None else {}
    cond = pd.Series(conditions).reindex(before.columns).astype(str) if conditions is not None \
        else pd.Series('', index=before.columns)
    for j, (m, name) in enumerate(((before, 'before'), (after, f'after ({method})'))):
        ax = axes[0, j]
        vals = m.to_numpy(float)
        lo, hi = np.nanpercentile(vals, [0.5, 99.5])
        grid = np.linspace(lo, hi, 200)
        for s in m.columns:
            v = m[s].dropna().to_numpy()
            if len(v) < 10:
                continue
            h, e = np.histogram(v, bins=grid, density=True)
            ax.plot((e[1:] + e[:-1]) / 2, h, lw=0.8, alpha=0.7, color=cc.get(cond[s], '#4878CF'))
        ax.set_title(f'Intensity density, {name}', fontsize=10)
        ax.set_xlabel('log2 intensity')
        _tidy(ax)
        ax = axes[1, j]
        ax.boxplot([m[s].dropna().to_numpy() for s in m.columns], showfliers=False,
                   widths=0.6, medianprops=dict(color='black'))
        ax.set_xticks(range(1, m.shape[1] + 1), [str(s) for s in m.columns], rotation=90,
                      fontsize=6)
        ax.set_ylabel('log2 intensity')
        _tidy(ax)
    fig.tight_layout()
    return fig


def plot_outliers(stats, mad):
    """Robust z-scores of the outlier criteria per sample, with the cutoff."""
    cols = [c for c in ('corr_z', 'pca_z') if c in stats]
    fig, axes = plt.subplots(1, len(cols), figsize=(max(6, 0.2 * len(stats) + 2) * len(cols) / 1.4,
                                                    4.2), squeeze=False)
    for ax, c in zip(axes.ravel(), cols):
        s = stats[c]
        flag = stats['outlier'].astype(bool)
        ax.bar(range(len(s)), s.to_numpy(float), color=np.where(flag, '#D65F5F', '#4878CF'))
        tag_bands(ax, 'x', 'run', s.index)
        cut = -mad if c == 'corr_z' else mad
        ax.axhline(cut, color='black', ls=':', lw=1.2, label=f'cut {cut:+g}')
        ax.set_xticks(range(len(s)), [str(x) for x in s.index], rotation=90, fontsize=6)
        ax.set_ylabel('robust z')
        ax.set_title({'corr_z': 'Median correlation with other samples',
                      'pca_z': 'Distance from the centre in PCA space'}[c], fontsize=10)
        ax.legend(fontsize=8, frameon=False)
        _tidy(ax)
    fig.tight_layout()
    return fig


def plot_cluster_profiles(z, clusters, conditions):
    """One panel per cluster: z-scored condition-mean profiles of its
    proteins (grey) and the cluster mean (colour)."""
    ks = sorted(pd.unique(clusters))
    fig, axes = _grid(len(ks), 4.0, 3.2, ncol=4)
    x = np.arange(len(conditions))
    for ax, k in zip(axes, ks):
        sub = z.loc[clusters[clusters == k].index, conditions]
        for _, r in sub.iterrows():
            ax.plot(x, r.to_numpy(), color='#BBBBBB', lw=0.5, alpha=0.5)
        ax.plot(x, sub.mean().to_numpy(), color=_PAL[(int(k) - 1) % len(_PAL)], lw=2.2)
        ax.set_title(f'cluster {k} ({len(sub)} proteins)', fontsize=9)
        ax.set_xticks(x, conditions, rotation=45 if len(conditions) > 3 else 0, fontsize=7,
                      ha='right' if len(conditions) > 3 else 'center')
        ax.axhline(0, color='black', lw=0.5)
        _tidy(ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Localization, complexes, STRING
# ---------------------------------------------------------------------------

def _empty_fig(note, size=(6, 2.2)):
    fig, ax = plt.subplots(figsize=size)
    ax.axis('off')
    ax.text(0.5, 0.5, note, ha='center', va='center', fontsize=10, color='0.35', wrap=True)
    return fig


def _stars(p):
    return '**' if p < 0.01 else '*' if p < 0.05 else ''


def plot_compartments(tables, directions=None):
    """Per comparison (one panel each): log2 enrichment of each compartment
    among the up (blue) and down (orange) proteins; *tables*: {key: the
    annotate step's compartments_<key>.tsv}."""
    if not tables:
        return _empty_fig('No comparisons with compartments')
    directions = directions or {}
    bgcol = lambda t: 'in_measured' if 'in_measured' in t else 'in_background'  # noqa: E731
    comps = list(dict.fromkeys(c for t in tables.values() for c in t['compartment']))
    comps = [c for c in comps if any(((t['compartment'] == c) & (t[bgcol(t)] > 0)).any()
                                     for t in tables.values())]
    n = len(tables)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n + 1.6, 0.34 * len(comps) + 1.6),
                             sharey=True, squeeze=False)
    colours = {'up': '#2f6fd0', 'down': '#d97a1f', 'in': '#4a7fb5'}
    y = np.arange(len(comps))
    for ax, (key, t) in zip(axes[0], tables.items()):
        lim = 1.0
        sides = [x for x in ('up', 'down', 'in') if (t['list'] == x).any()]
        for k, side in enumerate(sides):
            s = t[t['list'] == side].set_index('compartment').reindex(comps)
            v = s['log2_enrichment'].astype(float).replace(-np.inf, np.nan)
            floor = -3.0
            vals = v.fillna(0).clip(lower=floor).to_numpy()
            off = 0.0 if len(sides) == 1 else (-0.2 if k == 0 else 0.2)
            ax.barh(y + off, vals, height=0.38 if len(sides) > 1 else 0.6,
                    color=colours[side],
                    label=f'{side if side != "in" else "list"} '
                          f'({int(np.nan_to_num(s["list_size"].max()))})')
            lim = max(lim, np.nanmax(np.abs(vals)) if len(vals) else 1)
            for i, (val, row) in enumerate(zip(vals, s.itertuples())):
                if not np.isfinite(getattr(row, 'in_list', np.nan)):
                    continue
                pm, pf = getattr(row, 'adj_p_more', 1), getattr(row, 'adj_p_fewer', 1)
                star = _stars(min(pm if np.isfinite(pm) else 1, pf if np.isfinite(pf) else 1))
                txt = f'{int(row.in_list)}{star}'
                ax.text(val + (0.05 if val >= 0 else -0.05), i + off, txt, va='center',
                        ha='left' if val >= 0 else 'right', fontsize=7, color='0.2')
        ax.axvline(0, color='0.3', lw=0.8)
        ax.set_xlim(-lim * 1.25, lim * 1.25)
        ax.set_yticks(y)
        ax.set_yticklabels(comps, fontsize=8)
        d = directions.get(key) or {}
        if isinstance(d, str):
            ax.set_title(d, fontsize=8)
        else:
            ax.set_title(f'{key}' + (f'\nup: {d["up"]}' if d.get('up') else ''), fontsize=8)
        vs = (str(t['background'].iloc[0]) if 'background' in t and len(t) else 'measured')
        ax.set_xlabel(f'log2 enrichment vs {vs}', fontsize=8)
        ax.tick_params(axis='x', labelsize=7)
        ax.legend(fontsize=7, loc='lower right', frameon=False)
        ax.grid(axis='x', alpha=0.3)
    axes[0][0].invert_yaxis()   # shared: once for all panels
    fig.tight_layout()
    return fig


def plot_complexes(complexes, members, top_n=25, note='', title=''):
    """The top complexes (rows) of one comparison, a dot per subunit coloured
    by log2 fold change (hollow grey: not measured; ringed: in the up / down
    list). *complexes*: complexes_<key>.tsv (in its order); *members*:
    complex_members_<key>.tsv."""
    if complexes is None or complexes.empty or members is None or members.empty:
        return _empty_fig(note or 'No complexes with enough measured subunits')
    top = complexes.head(top_n)
    max_dots = 40
    fig_h = 0.32 * len(top) + 1.4
    fig, ax = plt.subplots(figsize=(11, fig_h))
    fcs = members.loc[members['measured'].astype(str).str.lower() == 'true', 'log2FC'].astype(float)
    has_fc = bool(len(fcs.dropna()))
    vmax = float(np.nanpercentile(np.abs(fcs), 98)) if has_fc else 1.0
    vmax = max(vmax, 0.5)
    norm = plt.Normalize(-vmax, vmax)
    cmap = plt.get_cmap('RdBu_r')
    xs, ys, cs, ids, labs, ring = [], [], [], [], [], []
    for i, row in enumerate(top.itertuples()):
        m = members[members['complex'] == row.complex].copy()
        m['is_m'] = m['measured'].astype(str).str.lower() == 'true'
        m = m.sort_values(['is_m', 'log2FC'], ascending=[False, False])
        shown = m.head(max_dots)
        for j, s in enumerate(shown.itertuples()):
            if s.is_m:
                xs.append(j); ys.append(i); cs.append(float(s.log2FC))
                ids.append(str(m.loc[s.Index, 'Protein.Group']))
                labs.append(f'{s.gene} ({row.name})')
                ring.append(s.list in ('up', 'down', 'in'))
            else:
                ax.scatter([j], [i], s=34, facecolors='none', edgecolors='0.7', linewidths=0.8)
        if len(m) > max_dots:
            ax.text(max_dots - 0.3, i, f'+{len(m) - max_dots}', va='center', fontsize=7,
                    color='0.4')
        name = str(row.name)
        name = name if len(name) <= 48 else name[:47] + '…'
        ax.text(-1, i, name, ha='right', va='center', fontsize=8)
        adj = np.nanmin([getattr(row, f'adj_p_{x}', np.nan) for x in ('up', 'down', 'in')])
        star = _stars(adj) if np.isfinite(adj) else ''
        counts = (f'↑{int(row.up)} ↓{int(row.down)}' if hasattr(row, 'up')
                  else f'in list {int(getattr(row, "in_list", 0))}')
        ax.text(max_dots + 2.2, i, f'{int(row.measured)}/{int(row.subunits)}  {counts} {star}',
                va='center', fontsize=7, color='0.25')
    if xs and has_fc:
        sc_ = ax.scatter(xs, ys, c=cs, cmap=cmap, norm=norm, s=40,
                         edgecolors=['black' if r else 'none' for r in ring], linewidths=0.9)
        tag_points(sc_, 'protein', ids, labs)
        cb = fig.colorbar(sc_, ax=ax, fraction=0.025, pad=0.12)
        cb.set_label('log2 FC', fontsize=8)
        cb.ax.tick_params(labelsize=7)
    elif xs:
        sc_ = ax.scatter(xs, ys, color='#4a7fb5', s=40,
                         edgecolors=['black' if r else 'none' for r in ring], linewidths=0.9)
        tag_points(sc_, 'protein', ids, labs)
    ax.set_xlim(-0.8, max_dots + 8)
    ax.set_ylim(len(top) - 0.5, -0.5)
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=9, loc='left')
    fig.subplots_adjust(left=0.3, right=0.95, top=1 - 0.5 / fig_h, bottom=0.15 / fig_h)
    return fig


def _force_layout(n, edges, weights=None, iters=300, seed=0):
    """Fruchterman-Reingold positions (n x 2) for n nodes and edges [(i, j)]
    with weights in (0, 1], plus a weak pull to the centre (keeps separate
    components on the canvas)."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-1, 1, (n, 2))
    if n <= 1:
        return np.zeros((n, 2))
    k = np.sqrt(4.0 / n)
    e = np.asarray(edges, dtype=int).reshape(-1, 2)
    w = np.ones(len(e)) if weights is None else np.asarray(weights, dtype=float)
    t = 0.2
    for _ in range(iters):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((delta ** 2).sum(-1)) + 1e-9
        disp = (delta * (k * k / dist ** 2)[..., None]).sum(1)
        if len(e):
            d = pos[e[:, 0]] - pos[e[:, 1]]
            dl = np.sqrt((d ** 2).sum(-1)) + 1e-9
            f = (d * (dl / k * w)[:, None])
            np.add.at(disp, e[:, 0], -f)
            np.add.at(disp, e[:, 1], f)
        disp -= pos * 0.05 * k * n ** 0.5
        ln = np.sqrt((disp ** 2).sum(-1)) + 1e-9
        pos += disp / ln[:, None] * np.minimum(ln, t)[:, None]
        t = max(t * 0.985, 0.002)
    return pos


def plot_string_network(nodes, edges, label_max=80, note='', title=''):
    """The proteins of one comparison that have STRING interactions: colour
    log2 fold change, size the number of interactions, line width the score."""
    if nodes is None or nodes.empty:
        return _empty_fig(note or 'No proteins')
    if edges is None or edges.empty:
        return _empty_fig(f'No interactions among the {len(nodes)} proteins at this score')
    from matplotlib.collections import LineCollection
    linked = [g for g in nodes['Protein.Group'] if g in set(edges['group_a']) | set(edges['group_b'])]
    nd = nodes.set_index('Protein.Group').loc[linked]
    idx = {g: i for i, g in enumerate(linked)}
    score = (pd.to_numeric(edges['score'], errors='coerce') if 'score' in edges
             else pd.Series(0.7, index=edges.index)).fillna(0.7)
    pairs, sc_w = [], []
    for a, b, w in zip(edges['group_a'], edges['group_b'], score):
        if a in idx and b in idx:
            pairs.append((idx[a], idx[b]))
            sc_w.append(w)
    sc_w = np.asarray(sc_w, dtype=float)
    pos = _force_layout(len(linked), pairs, sc_w)
    side = 8 if len(linked) < 120 else 11
    fig, ax = plt.subplots(figsize=(side + 1.5, side))
    segs = [[pos[a], pos[b]] for a, b in pairs]
    ax.add_collection(LineCollection(segs, colors='0.55', alpha=0.35,
                                     linewidths=0.4 + 2.0 * np.clip(sc_w - 0.4, 0, 0.6)))
    fc = nd['log2FC'].astype(float).to_numpy()
    has_fc = bool(np.isfinite(fc).any())
    vmax = max(float(np.nanpercentile(np.abs(fc), 98)) if has_fc else 1.0, 0.5)
    deg = nd['degree'].astype(float).to_numpy()
    if has_fc:
        sc_ = ax.scatter(pos[:, 0], pos[:, 1], c=fc, cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                         s=18 + 14 * np.sqrt(deg), edgecolors='0.25', linewidths=0.4, zorder=3)
    else:
        sc_ = ax.scatter(pos[:, 0], pos[:, 1], color='#4a7fb5', s=18 + 14 * np.sqrt(deg),
                         edgecolors='0.25', linewidths=0.4, zorder=3)
    tag_points(sc_, 'protein', linked, list(nd['name'].astype(str)))
    order = np.lexsort((nd['P.value'].astype(float).to_numpy(), -deg))[:label_max]
    for i in order:
        ax.text(pos[i, 0], pos[i, 1] + 0.025, str(nd['name'].iloc[i]), fontsize=6,
                ha='center', va='bottom', zorder=4, color='0.15')
    if has_fc:
        cb = fig.colorbar(sc_, ax=ax, fraction=0.03, pad=0.02)
        cb.set_label('log2 FC', fontsize=8)
    lone = len(nodes) - len(linked)
    unknown = int((nodes['string_id'].fillna('') == '').sum()) if 'string_id' in nodes else 0
    ax.set_title(title, fontsize=9, loc='left')
    ax.text(0.0, -0.02, f'{len(linked)} proteins with interactions, {len(pairs)} interactions; '
                        f'{lone} without (not shown), of which {unknown} not in STRING.',
            transform=ax.transAxes, fontsize=7, color='0.35', va='top')
    ax.set_aspect('equal')
    ax.axis('off')
    ax.margins(0.05)
    return fig
