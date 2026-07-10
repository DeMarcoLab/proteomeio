#!/usr/bin/env Rscript
# DEPRECATED: no longer called by proteomeio.process.run_pipeline, which
# runs DEA via limpa_pipeline.r (dpcDE, precision-weighted by limpa's
# quantification standard errors). Kept for manual/direct use.
#
# Generic limma differential expression wrapper for proteomeio
# Called via:
#   Rscript limma.r <input_csv> <output_tsv> <condition_pattern> <batch1> [batch2] ...
#
# Arguments:
#   input_csv         : CSV with rows = samples, columns = proteins.
#                        First column = row names (run IDs containing
#                        condition and batch substrings).
#   output_tsv        : Path for the output limma results table.
#   condition_pattern : Substring present in "condition A" run names
#                        (e.g. "Old").  Runs NOT matching are "condition B".
#   batch1 ...        : One or more batch name substrings.  Each becomes a
#                        covariate in the design matrix.
#
# Design matrix layout (columns = variables, rows = samples):
#   x1 = condition indicator (1 if run name contains condition_pattern)
#   x2..xN = batch indicators (one per batch argument)
#   intercept = 1
#
# Output: limma write.fit TSV with coefficients and p-values.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) {
    stop("Usage: Rscript limma.r <input_csv> <output_tsv> <condition_pattern> [batch1] [batch2] ...")
}

input_csv         <- args[1]
output_tsv        <- args[2]
condition_pattern <- args[3]
batches           <- if (length(args) >= 4) args[4:length(args)] else character(0)

# ---- Load libraries ----
for (pkg in c("limma", "edgeR")) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
        if (!requireNamespace("BiocManager", quietly = TRUE))
            install.packages("BiocManager", repos = "https://cloud.r-project.org")
        BiocManager::install(pkg, ask = FALSE)
    }
}
library("limma")
library("edgeR")

# ---- Read data ----
raw <- read.csv(input_csv, check.names = FALSE)

# Build condition vector from the first column (run IDs)
run_ids <- raw[, 1]
base_cond <- as.numeric(grepl(condition_pattern, run_ids, fixed = TRUE))

# Convert everything to numeric (drops the run-ID column)
raw_numeric <- data.frame(apply(raw, 2, function(x) as.numeric(as.character(x))))

# ---- Build design matrix ----
cond <- matrix(base_cond, nrow = 1)
for (b in batches) {
    cond <- rbind(cond, as.numeric(grepl(b, run_ids, fixed = TRUE)))
}
# Intercept
cond <- rbind(cond, rep(1, ncol(cond)))

cat(sprintf("Design matrix: %d variables x %d samples\n", nrow(cond), ncol(cond)))
cat(sprintf("Condition '%s': %d / %d samples\n",
            condition_pattern, sum(base_cond), length(base_cond)))

# ---- Fit limma ----
fit <- lmFit(t(raw_numeric), t(cond))
fit <- eBayes(fit)

cat("Top table (condition coefficient):\n")
print(topTable(fit, coef = 1))

# ---- Write results ----
dir.create(dirname(output_tsv), recursive = TRUE, showWarnings = FALSE)
write.fit(fit, file = output_tsv)

cat(sprintf("Results written to: %s\n", output_tsv))
