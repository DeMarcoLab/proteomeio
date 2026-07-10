#!/usr/bin/env Rscript
# DEPRECATED: no longer called by proteomeio.process.run_pipeline — see the
# deprecation note in limma.r; limpa_pipeline.r (dpcDE) is its replacement.
# Kept for manual/direct use.
#
# limma_cov.r - like limma.r but supports extra numeric covariates
# Called via:
#   Rscript limma_cov.r <input_csv> <output_tsv> <condition_pattern> <cov_csv> [batch1] [batch2] ...
#
# Arguments:
#   input_csv         : CSV with rows=samples, columns=proteins. First column = run IDs.
#   output_tsv        : Path for the output limma results table.
#   condition_pattern : Substring present in "condition A" run names (e.g. "Old").
#   cov_csv           : CSV with run IDs as row names, one column per numeric covariate.
#   batch1 ...        : Optional batch name substrings (binary indicators via grepl).
#
# Design matrix order: condition, batch1..batchN, cov1..covM, intercept

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) {
    stop("Usage: Rscript limma_cov.r <input_csv> <output_tsv> <condition_pattern> <cov_csv> [batch1] ...")
}

input_csv         <- args[1]
output_tsv        <- args[2]
condition_pattern <- args[3]
cov_csv           <- args[4]
batches           <- if (length(args) >= 5) args[5:length(args)] else character(0)

for (pkg in c("limma", "edgeR")) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
        if (!requireNamespace("BiocManager", quietly = TRUE))
            install.packages("BiocManager", repos = "https://cloud.r-project.org")
        BiocManager::install(pkg, ask = FALSE)
    }
}
library("limma")

# ---- Read data ----
raw     <- read.csv(input_csv, check.names = FALSE)
run_ids <- raw[, 1]
base_cond <- as.numeric(grepl(condition_pattern, run_ids, fixed = TRUE))
raw_numeric <- data.frame(apply(raw, 2, function(x) as.numeric(as.character(x))))

# ---- Read covariates (rows=runs, cols=covariate names) ----
cov_data <- read.csv(cov_csv, row.names = 1, check.names = FALSE)
cov_data <- cov_data[match(run_ids, rownames(cov_data)), , drop = FALSE]

# ---- Build design matrix ----
cond <- matrix(base_cond, nrow = 1)
for (b in batches) {
    cond <- rbind(cond, as.numeric(grepl(b, run_ids, fixed = TRUE)))
}
for (cn in colnames(cov_data)) {
    cond <- rbind(cond, as.numeric(cov_data[[cn]]))
}
cond <- rbind(cond, rep(1, ncol(cond)))

cat(sprintf("Design matrix: %d variables x %d samples\n", nrow(cond), ncol(cond)))
cat(sprintf("Condition '%s': %d / %d samples\n",
            condition_pattern, sum(base_cond), length(base_cond)))
cat(sprintf("Batches: %s\n", paste(batches, collapse=", ")))
cat(sprintf("Covariates: %s\n", paste(colnames(cov_data), collapse=", ")))

# ---- Fit limma ----
fit <- lmFit(t(raw_numeric), t(cond))
fit <- eBayes(fit)

cat("Top table (condition coefficient):\n")
print(topTable(fit, coef = 1))

# ---- Write results ----
out_dir <- dirname(output_tsv)
if (nchar(out_dir) > 0 && out_dir != ".") {
    dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
}
write.fit(fit, file = output_tsv)
cat(sprintf("Results written to: %s\n", output_tsv))
