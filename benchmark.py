"""
proteomeio.benchmark
====================
Imputation benchmarking: R-method wrapper, scikit-learn iterative impute alias,
and masking utilities for ground-truth evaluation.
"""

import os
import numpy as np
import pandas as pd

from .processing import iterative_impute


# ---------------------------------------------------------------------------
## Imputation benchmarking
# ---------------------------------------------------------------------------

# Wrapper for R imputation methods
def r_impute(pcadf, methods=None, output_dir=None,
             input_path=None, rscript='Rscript'):
    """Run R-based imputation via ``imputes.r`` (bundled with this package).

    .. deprecated::
        Not part of :func:`proteomeio.process.run_pipeline`'s call graph
        (was only reachable via direct/manual use already) — see the
        deprecation note in ``imputes.r`` / on
        :func:`proteomeio.processing.iterative_impute`. Kept for
        manual/direct benchmarking use.

    Parameters
    ----------
    pcadf : DataFrame or str
        Run × Protein matrix (NaN = missing), or path to a CSV on disk.
    methods : list[str] or None
        R imputation methods to run.  Supported: ``'mindet'``, ``'rf'``,
        ``'soft'``.  Defaults to ``['mindet', 'rf', 'soft']``.
    output_dir : str or None
        Directory for result CSVs.  Defaults to the directory of the input CSV.
    input_path : str or None
        Where to write the temporary input CSV when *pcadf* is a DataFrame.
        Defaults to ``<output_dir>/r_impute_input.csv``.
    rscript : str
        Path to the ``Rscript`` executable.

    Returns
    -------
    results : dict[str, DataFrame]
        ``{method: imputed_dataframe}`` for each method that completed.
    """
    import subprocess

    if methods is None:
        methods = ['mindet', 'rf', 'soft']

    _pkg_dir = os.path.dirname(os.path.abspath(__file__))
    r_script_path = os.path.join(_pkg_dir, 'imputes.r')

    if isinstance(pcadf, str):
        csv_path = pcadf
        if output_dir is None:
            output_dir = os.path.dirname(csv_path)
    else:
        if output_dir is None:
            output_dir = os.getcwd()
        csv_path = input_path or os.path.join(output_dir, 'r_impute_input.csv')
        pcadf.to_csv(csv_path)

    os.makedirs(output_dir, exist_ok=True)

    cmd = [rscript, r_script_path, csv_path, output_dir] + methods
    print(f'Running: {" ".join(cmd)}')
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f'R imputation failed (exit {result.returncode})')

    results = {}
    for m in methods:
        out_file = os.path.join(output_dir, f'{m}.csv')
        if os.path.exists(out_file):
            results[m] = pd.read_csv(out_file, index_col=0)
    return results


# Iterative impute (re-exported convenience alias)
iterative_impute_benchmark = iterative_impute


# Generate mask according to observed missingness
def mask_by_missingness(pcadf, total_target=1000, n_median_bins=50, seed=42):
    """Randomly mask observed values using a value-aware scheme that reproduces
    the global relationship between missingness counts and protein abundance.

    Algorithm
    ---------
    1. For each column compute: integer NaN count and median of observed values.
    2. Build a 2D histogram: x-axis = integer NaN-count bins (one bin per
       integer value 0..max), y-axis = column-median bins (``n_median_bins``
       linear bins across the observed range).
    3. Weight each x-bin by its integer value (the NaN count itself), then sum
       over x to obtain a weighted 1D histogram over the y (median) bins.
    4. Rescale the 1D histogram so its total equals ``total_target`` (integer,
       preserving the sum exactly via largest-remainder rounding).
    5. For each y-bin with a non-zero rescaled count, randomly pick that many
       *individual entries* from ``pcadf`` whose observed values fall within the
       bin's value range and set them to NaN.

    Parameters
    ----------
    pcadf : DataFrame
        Run × Protein matrix (NaN = missing).
    total_target : int
        Target number of new missing values to introduce.  Default 1000.
    n_median_bins : int
        Number of bins along the value (median) axis.  Default 50.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    masked : DataFrame
        Copy with ``total_target`` additional values set to NaN.
    truth : DataFrame
        Boolean mask — True where a value was artificially removed.
    """
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Step 1 – per-column statistics
    # ------------------------------------------------------------------
    num = pcadf.apply(pd.to_numeric, errors='coerce')
    nan_counts = num.isna().sum(axis=0).astype(int)

    valid_cols = []
    col_medians = []
    for col in num.columns:
        med = num[col].dropna().median()
        if np.isfinite(med):
            valid_cols.append(col)
            col_medians.append(med)

    if not valid_cols:
        raise ValueError('No columns with finite medians found in pcadf.')

    nan_counts_arr = nan_counts.reindex(index=valid_cols).values.astype(int)
    medians_arr = np.array(col_medians, dtype=float)

    # ------------------------------------------------------------------
    # Step 2 – 2D histogram (x = NaN-count integer bins, y = median bins)
    # ------------------------------------------------------------------
    maxc = int(nan_counts_arr.max()) if nan_counts_arr.size else 0
    x_edges = np.arange(0, maxc + 2, dtype=float)   # integer-count bins

    ymin, ymax = np.nanmin(medians_arr), np.nanmax(medians_arr)
    if ymin == ymax:
        ymin -= 0.5
        ymax += 0.5
    y_edges = np.linspace(ymin, ymax, n_median_bins + 1)

    H, _, _ = np.histogram2d(nan_counts_arr, medians_arr, bins=[x_edges, y_edges])
    # H shape: (n_x_bins, n_median_bins)

    # ------------------------------------------------------------------
    # Step 3 – weighted 1D histogram: weight each x-bin by its NaN count
    # ------------------------------------------------------------------
    x_bin_values = x_edges[:-1].astype(int)            # integer NaN-count for each bin
    weighted = x_bin_values[:, None] * H               # broadcast multiply
    counts_1d = weighted.sum(axis=0)                   # shape: (n_median_bins,)

    if counts_1d.sum() <= 0:
        raise ValueError(
            'Weighted 1D histogram sums to zero; no missingness signal in pcadf.'
        )

    # ------------------------------------------------------------------
    # Step 4 – rescale to total_target (largest-remainder integer rounding)
    # ------------------------------------------------------------------
    scaled = counts_1d * (float(total_target) / float(counts_1d.sum()))
    floored = np.floor(scaled).astype(int)
    remainder = int(total_target - floored.sum())
    if remainder > 0:
        fracs = scaled - np.floor(scaled)
        top_idx = np.argsort(-fracs)[:remainder]
        floored[top_idx] += 1
    counts_norm = floored                              # sums to total_target

    # ------------------------------------------------------------------
    # Step 5 – sample individual entries by value
    # ------------------------------------------------------------------
    masked = pcadf.copy()
    truth = pd.DataFrame(False, index=pcadf.index, columns=pcadf.columns)

    for i in range(len(counts_norm)):
        c = int(counts_norm[i])
        if c <= 0:
            continue
        left = float(y_edges[i])
        right = float(y_edges[i + 1])

        # candidate positions: observed and value in [left, right)
        cond = num.ge(left) & num.lt(right)
        # for the last bin also include the right edge
        if i == len(counts_norm) - 1:
            cond = cond | (num == right)
        cand = cond.stack()[lambda s: s].index.tolist()   # [(row, col), ...]

        n_cand = len(cand)
        if n_cand == 0:
            continue

        picks = rng.choice(n_cand, size=min(c, n_cand), replace=False)
        if c > n_cand:
            extra = rng.choice(n_cand, size=c - n_cand, replace=True)
            picks = np.concatenate([picks, extra])

        for pi in picks:
            row, col = cand[int(pi)]
            masked.at[row, col] = np.nan
            truth.at[row, col] = True

    return masked, truth


# Drop lowest-intensity values to simulate MNAR
def drop_lowest(pcadf, frac=0.1, seed=42):
    """Set the lowest *frac* of observed values per column to NaN.

    Returns
    -------
    masked : DataFrame
    truth : DataFrame (bool)
    """
    rng = np.random.default_rng(seed)
    masked = pcadf.copy()
    truth = pd.DataFrame(False, index=pcadf.index, columns=pcadf.columns)

    for col in pcadf.columns:
        vals = pcadf[col].dropna().sort_values()
        n_drop = max(1, int(len(vals) * frac))
        drop_idx = vals.index[:n_drop]
        masked.loc[drop_idx, col] = np.nan
        truth.loc[drop_idx, col] = True

    return masked, truth
