#!/usr/bin/env Rscript
# DEPRECATED: no longer called by proteomeio.process.run_pipeline, which
# quantifies via limpa_pipeline.r (limpa's dpcQuant produces a complete
# protein matrix directly from precursor data, with per-cell standard
# errors, so there is no separate impute step). Kept for manual/direct use
# via proteomeio.benchmark.r_impute.
#
# Generic R imputation wrapper for proteomeio
# Called via: Rscript imputes.r <input_csv> <output_dir> <method1> [method2] ...
#
# Supported methods: mindet, rf, soft
#
# Input CSV: rows = samples, columns = features (first column = row names).
# Outputs: <output_dir>/<method>.csv for each requested method.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) {
    stop("Usage: Rscript imputes.r <input_csv> <output_dir> <method1> [method2] ...")
}

input_csv  <- args[1]
output_dir <- args[2]
methods    <- args[3:length(args)]

# ---- Load libraries (install only if missing) ----
if (!requireNamespace("BiocManager", quietly = TRUE))
    install.packages("BiocManager", repos = "https://cloud.r-project.org")
for (pkg in c("MsCoreUtils", "missForest", "softImpute")) {
    if (!requireNamespace(pkg, quietly = TRUE))
        BiocManager::install(pkg, ask = FALSE)
}
library("MsCoreUtils")
library("missForest")
library("softImpute")

# ---- Read data ----
raw <- read.csv(input_csv, row.names = 1, check.names = FALSE)
raw <- data.frame(apply(raw, 2, function(x) as.numeric(as.character(x))))

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

# ---- Run requested methods ----
for (m in methods) {
    cat(sprintf("Running method: %s\n", m))
    if (m == "mindet") {
        result <- impute_MinDet(raw, q = 0.01, MARGIN = 2L)
        write.csv(result,
                  file.path(output_dir, "mindet.csv"),
                  row.names = TRUE)
    } else if (m == "rf") {
        result <- impute_RF(raw, MARGIN = 2L, maxiter = 10)
        write.csv(result,
                  file.path(output_dir, "rf.csv"),
                  row.names = TRUE)
    } else if (m == "soft") {
        fit <- softImpute(raw, trace = TRUE, type = "svd")
        result <- complete(raw, fit)
        write.csv(result,
                  file.path(output_dir, "soft.csv"),
                  row.names = TRUE)
    } else {
        warning(sprintf("Unknown method: %s — skipping.", m))
    }
    cat(sprintf("Done: %s\n", m))
}

cat("All imputation methods complete.\n")
