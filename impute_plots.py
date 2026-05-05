"""
proteomeio.impute_plots
=======================
Diagnostic plots for imputation quality and missingness structure:
missingness-vs-difference, missingness-vs-median (2D heatmap),
truth-vs-imputed, and runs-per-protein histogram.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
## Imputation plots
# ---------------------------------------------------------------------------

# Missingness-vs-difference (DEA scatter)
def plot_missingness_vs_difference(pca_bycondition, limma_df,
                               cond_a='Old', cond_b='Young',
                               pval_col='P.value.cond',
                               figsize=(8, 6)):
    """Scatter: log10(NaN-count ratio) vs median difference, colored by
    limma p-value.

    Parameters
    ----------
    pca_bycondition : dict
        ``{condition: Run×Protein DataFrame}``.
    limma_df : DataFrame
        Limma results.
    cond_a, cond_b : str
        Two condition labels.
    pval_col : str
        Column in limma_df to use for colouring. If not present, the first
        ``P.value.*`` column found is used instead.
    """
    from scipy.stats import linregress

    # ── resolve pval_col robustly ──────────────────────────────────────────
    if pval_col not in limma_df.columns:
        candidates = [c for c in limma_df.columns if c.startswith('P.value.')]
        if candidates:
            pval_col = candidates[0]
        else:
            pval_col = None  # will colour all points grey / NaN

    zero_ratio, median_ratio, colors = [], [], []
    genes = limma_df.index[1:]  # skip header artefact if present
    for gene in genes:
        gene_str = ';'.join(gene.split('.'))
        a_vals = pca_bycondition[cond_a].get(gene_str, pd.Series(dtype=float))
        b_vals = pca_bycondition[cond_b].get(gene_str, pd.Series(dtype=float))
        na_a = a_vals.isna().sum() if len(a_vals) else 0
        na_b = max(b_vals.isna().sum(), 1) if len(b_vals) else 1
        zero_ratio.append(np.log10(na_a / na_b))
        a_nz = a_vals.dropna()
        b_nz = b_vals.dropna()
        if len(b_nz) == 0:
            median_ratio.append(np.nan)
            colors.append(np.nan)
        else:
            median_ratio.append(np.median(a_nz) - np.median(b_nz))
            if pval_col is not None and gene in limma_df.index:
                colors.append(limma_df.loc[gene, pval_col])
            else:
                colors.append(np.nan)

    zr = np.array(zero_ratio)
    mr = np.array(median_ratio)
    cl = np.array(colors)
    base_mask = (~np.isnan(mr) & ~np.isnan(zr) &
                 ~np.isinf(mr) & ~np.isinf(zr))
    # include colour mask only when p-values are available
    if pval_col is not None:
        mask = base_mask & ~np.isnan(cl)
    else:
        mask = base_mask

    plt.figure(figsize=figsize)
    if pval_col is not None:
        scatt = plt.scatter(zr[mask], mr[mask], c=cl[mask],
                            cmap='viridis_r', alpha=0.7, edgecolor='k')
        plt.colorbar(scatt, label=pval_col)
    else:
        plt.scatter(zr[mask], mr[mask], alpha=0.7, edgecolor='k')
    if np.sum(mask) > 1:
        sl, intc, r, *_ = linregress(zr[mask], mr[mask])
        xv = np.linspace(zr[mask].min(), zr[mask].max(), 100)
        plt.plot(xv, sl * xv + intc, color='red',
                 label=f'slope={sl:.2f}, $R^2$={r**2:.2f}')
        plt.legend()
    plt.xlabel(f'log10(NaN count {cond_a} / {cond_b})')
    plt.ylabel(f'Median diff ({cond_a} - {cond_b})')
    plt.title('Missingness vs Difference')
    plt.tight_layout()
    plt.show()


# Missingness-vs-median (2D heatmap)
def plot_missingness_vs_median(pcadf, n_median_bins=50, figsize=(8, 5)):
    """2-D heat-map: x = number of missing values per protein column,
    y = median of non-missing values for that column.

    Parameters
    ----------
    pcadf : DataFrame
        Run × Protein matrix.  Missing values must be ``NaN`` (not zero).
    n_median_bins : int
        Number of linear bins along the median (y) axis.
    figsize : tuple
        Figure size.
    """
    # treat zeros as missing
    mat = pcadf.replace(0, np.nan)

    nan_counts = mat.isna().sum(axis=0).astype(int)
    medians, cols = [], []
    for col in mat.columns:
        vals = pd.to_numeric(mat[col], errors='coerce').dropna()
        med = vals.median()
        if not np.isnan(med):
            cols.append(col)
            medians.append(med)

    medians = np.array(medians)
    nan_counts = nan_counts.reindex(cols).values.astype(int)

    maxc = int(nan_counts.max()) if nan_counts.size else 0
    xedges = np.arange(0, maxc + 2)

    ymin, ymax = np.nanmin(medians), np.nanmax(medians)
    if ymin == ymax:
        ymin -= 0.5
        ymax += 0.5
    yedges = np.linspace(ymin, ymax, n_median_bins + 1)

    H, xe, ye = np.histogram2d(nan_counts, medians, bins=[xedges, yedges])

    fig, ax = plt.subplots(figsize=figsize)
    X, Y = np.meshgrid(xe, ye)
    pcm = ax.pcolormesh(X, Y, H.T, cmap='viridis')
    cbar = plt.colorbar(pcm, ax=ax)
    cbar.set_label('count')
    ax.set_xlabel('Number of missing values per protein')
    ax.set_ylabel('Protein median (non-missing)')
    ax.set_title('Missingness vs Median')
    plt.tight_layout()
    plt.show()

    return H, xe, ye


# Mask-entries weighted missingness-vs-median
def plot_mask_missingness_vs_median(pcadf, truth_mask,
                                    n_median_bins=50, figsize=(16, 5)):
    """Side-by-side 2-D heat-maps comparing the original missingness structure
    of *pcadf* with the distribution of entries introduced by *truth_mask*.

    Left panel
        Standard missingness-vs-median heatmap (one count per protein column),
        identical to :func:`plot_missingness_vs_median`.

    Right panel
        Each artificially-masked entry (``truth_mask == True``) contributes one
        count at the ``(nan_count, median)`` coordinates of its *column* in
        *pcadf*.  Columns that receive many new MVs accumulate higher counts
        (double-counting fully allowed), making it easy to see whether the
        masking scheme faithfully reproduces the original missingness pattern.

    Parameters
    ----------
    pcadf : DataFrame
        Run × Protein matrix used as the reference (``NaN`` or ``0`` = missing).
        Typically ``bench_input`` (the pre-masking DataFrame).
    truth_mask : DataFrame
        Boolean mask of the same shape as *pcadf* — ``True`` where values were
        artificially removed.
    n_median_bins : int
        Number of linear bins along the value (median / y) axis.  Default 50.
    figsize : tuple
        Figure size.  Default ``(16, 5)``.

    Returns
    -------
    H0 : ndarray
        2-D histogram array for the left (original) panel.
    H  : ndarray
        2-D histogram array for the right (mask-weighted) panel.
    xe : ndarray
        Bin edges along the x (NaN-count) axis.
    ye : ndarray
        Bin edges along the y (median value) axis.
    """
    mat = pcadf.replace(0, np.nan)

    # per-column stats
    nan_counts = mat.isna().sum(axis=0).astype(int)
    col_medians = {}
    for col in mat.columns:
        vals = pd.to_numeric(mat[col], errors='coerce').dropna()
        med = vals.median()
        if np.isfinite(med):
            col_medians[col] = float(med)

    # shared bin edges
    maxc = int(nan_counts.max()) if nan_counts.size else 0
    xe = np.arange(0, maxc + 2, dtype=float)

    valid_cols = list(col_medians.keys())
    all_medians = np.array([col_medians[c] for c in valid_cols], dtype=float)
    ymin, ymax = np.nanmin(all_medians), np.nanmax(all_medians)
    if ymin == ymax:
        ymin -= 0.5
        ymax += 0.5
    ye = np.linspace(ymin, ymax, n_median_bins + 1)

    # left panel: 1 count per column
    all_nan = nan_counts.reindex(valid_cols).values.astype(int)
    H0, _, _ = np.histogram2d(all_nan, all_medians, bins=[xe, ye])

    # right panel: 1 count per mask entry, attributed to its column
    mask_nan_counts, mask_medians = [], []
    mask_cols = truth_mask.stack()[lambda s: s].index.get_level_values(1)
    for col in mask_cols:
        if col in col_medians:
            mask_nan_counts.append(nan_counts[col])
            mask_medians.append(col_medians[col])

    if mask_nan_counts:
        H, _, _ = np.histogram2d(
            np.array(mask_nan_counts, dtype=int),
            np.array(mask_medians, dtype=float),
            bins=[xe, ye],
        )
    else:
        H = np.zeros_like(H0)

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    Xm, Ym = np.meshgrid(xe, ye)
    pcm0 = axes[0].pcolormesh(Xm, Ym, H0.T, cmap='viridis')
    plt.colorbar(pcm0, ax=axes[0]).set_label('# columns')
    axes[0].set_xlabel('Number of missing values per protein')
    axes[0].set_ylabel('Protein median (non-missing)')
    axes[0].set_title('Missingness vs Median (columns of pcadf)')

    pcm = axes[1].pcolormesh(Xm, Ym, H.T, cmap='viridis')
    plt.colorbar(pcm, ax=axes[1]).set_label('# new MVs from mask')
    axes[1].set_xlabel('Number of missing values per protein')
    axes[1].set_ylabel('Protein median (non-missing)')
    n_total = int(np.sum(H))
    axes[1].set_title(f'Mask entries by column missingness & median  (n={n_total})')

    plt.tight_layout()
    plt.show()

    return H0, H, xe, ye


# Truth-vs-imputed
def plot_truth_vs_imputed(original, imputed, figsize=(10, 8), ax=None):
    """2-D histogram comparing observed values to imputed values.

    Parameters
    ----------
    original : DataFrame
        Original (zero-filled) Run × Protein matrix.
    imputed : DataFrame
        Imputed Run × Protein matrix.
    ax : matplotlib.axes.Axes, optional
        If provided, the plot will be drawn on this axis instead of creating a
        new figure. The ``figsize`` argument is ignored when ``ax`` is used.
    """
    from matplotlib.colors import LogNorm
    from scipy.stats import linregress

    rows = original.index.intersection(imputed.index)
    cols = original.columns.intersection(imputed.columns)
    x = original.loc[rows, cols].values.ravel()
    y = imputed.loc[rows, cols].values.ravel()
    mask = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[mask], y[mask]

    create_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        create_fig = True
    else:
        fig = ax.figure

    ax.set_aspect('equal', adjustable='datalim')
    hb = ax.hist2d(x, y, bins=100, cmap='viridis', norm=LogNorm())
    fig.colorbar(hb[3], ax=ax).set_label('Counts (log)')
    if len(x) > 1:
        m, b, r, *_ = linregress(x, y)
        xv = np.linspace(x.min(), x.max(), 100)
        ax.plot(xv, m * xv + b, color='red',
                label=f'y={m:.2f}x+{b:.2f}, r²={r**2:.3f}')
    lims = [min(x.min(), y.min()), max(x.max(), y.max())]
    ax.plot(lims, lims, color='k', linestyle='--', label='y=x')
    ax.set_xlabel('Original')
    ax.set_ylabel('Imputed')
    ax.legend()
    if create_fig:
        plt.tight_layout()
        plt.show()
        return fig


# Runs-present-per-protein histogram
def plot_runs_per_protein(pcadf, figsize=(10, 5)):
    """Histogram of how many runs each protein is detected in.

    Parameters
    ----------
    pcadf : DataFrame
        Run × Protein matrix (NaN = missing).
    """
    counts = pcadf.notna().sum(axis=0).values
    fig, ax = plt.subplots(figsize=figsize)
    ax.hist(counts, bins=np.arange(0, pcadf.shape[0] + 1))
    ax.set_title('Runs present per protein')
    median = np.median(counts)
    q1, q3 = np.percentile(counts, [25, 75])
    ax.axvline(median, color='red', linestyle='--', label=f'Median={median:.1f}')
    ax.axvline(q1, color='green', linestyle=':', label=f'Q1={q1:.1f}')
    ax.axvline(q3, color='blue', linestyle=':', label=f'Q3={q3:.1f}')
    ax.legend()
    plt.show()
    return fig
