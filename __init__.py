"""
proteomeio
==========
A proteomics analysis toolkit for DIA-NN data.

Modules
-------
processing    : Data loading, filtering, normalization, batch correction, limma.
plotting      : PG counts, boxplots, 3-D PCA, volcano, Leiden sweep.
benchmark     : Imputation benchmarking — R methods, masking utilities.
impute_plots  : Diagnostic plots for imputation quality and missingness.
"""

from .processing import (
    fromreport,
    cleanreport,
    remove_contam_precursors,
    assign_metadata,
    maxlfq_normalize,
    median_normalize,
    apply_normalization,
    build_pcadf,
    filter_runs,
    split_by_group,
    harmony_correct,
    iterative_impute,
    knn_impute,
    feature_cut_smooth_min,
    read_imputed,
    run_limma,
    run_limma_with_cov,
    limma_covariate_correct,
    run_limma_multicond_cov, run_limma_multicond,
    read_limma,
    limma_batch_correct,
    run_limpa_pipeline,
    propagate_batch_correction_se,
    run_limpa_mds,
    go_enrichment,
    go_enrichment_clusterprofiler,
)

from .plotting import (
    plot_pg_counts,
    plot_pg_hist,
    plot_quan_boxplots,
    plot_pca_3d,
    plot_mds_se,
    plot_volcano,
    plot_std_vs_median,
    leiden_sweep,
)

from .benchmark import (
    r_impute,
    iterative_impute_benchmark,
    mask_by_missingness,
    drop_lowest,
)

from .impute_plots import (
    plot_missingness_vs_median,
    plot_mask_missingness_vs_median,
    plot_missingness_vs_difference,
    plot_truth_vs_imputed,
    plot_runs_per_protein,
)

from .process import run_pipeline

__all__ = [
    # processing
    'fromreport', 'cleanreport', 'remove_contam_precursors', 'assign_metadata',
    'maxlfq_normalize', 'median_normalize', 'apply_normalization', 'build_pcadf',
    'filter_runs', 'split_by_group', 'harmony_correct', 'iterative_impute',
    'knn_impute', 'feature_cut_smooth_min', 'read_imputed',
    'run_limma', 'run_limma_with_cov', 'limma_covariate_correct',
    'run_limma_multicond', 'run_limma_multicond_cov', 'read_limma',
    'limma_batch_correct', 'run_limpa_pipeline', 'propagate_batch_correction_se',
    'run_limpa_mds', 'go_enrichment', 'go_enrichment_clusterprofiler',
    # pipeline
    'run_pipeline',
    # plotting
    'plot_pg_counts', 'plot_pg_hist', 'plot_quan_boxplots', 'plot_pca_3d',
    'plot_mds_se', 'plot_volcano', 'plot_std_vs_median', 'leiden_sweep',
    # benchmark
    'r_impute', 'iterative_impute_benchmark', 'mask_by_missingness', 'drop_lowest',
    # impute_plots
    'plot_missingness_vs_median', 'plot_mask_missingness_vs_median',
    'plot_missingness_vs_difference',
    'plot_truth_vs_imputed', 'plot_runs_per_protein',
]
