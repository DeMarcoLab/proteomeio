#!/usr/bin/env Rscript
# DEPRECATED: no longer called by proteomeio.process.run_pipeline — see the
# deprecation note in limma.r; limpa_pipeline.r (dpcDE) is its replacement.
# Kept for manual/direct use.
#
# Multi-condition limma: one indicator column per timepoint, each vs rest.
# Called via:
#   Rscript limma_multicond.r <input_csv> <output_dir> <cond1> <cond2> ... BATCHES <batch1> [batch2] ...
#
# Design: ~0 + cond_X + ... + batch_Y + ... (no intercept)
# Contrasts: each condX vs mean of all other conditions.
# Output: one TSV per condition at <output_dir>/limma_<condX>.tsv

args <- commandArgs(trailingOnly = TRUE)

# Parse args: split on "BATCHES" sentinel
sentinel_pos <- which(args == "BATCHES")
if (length(sentinel_pos) == 0) {
    stop("Usage: Rscript limma_multicond.r input_csv output_dir cond1 cond2 ... BATCHES batch1 [batch2] ...")
}
input_csv  <- args[1]
output_dir <- args[2]
conds      <- args[3:(sentinel_pos - 1)]
batches    <- args[(sentinel_pos + 1):length(args)]

if (length(conds) < 2) stop("Need at least 2 conditions.")

cat(sprintf("Conditions: %s\n", paste(conds, collapse=", ")))
cat(sprintf("Batches:    %s\n", paste(batches, collapse=", ")))

# Load libraries
for (pkg in c("limma")) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
        if (!requireNamespace("BiocManager", quietly = TRUE))
            install.packages("BiocManager", repos = "https://cloud.r-project.org")
        BiocManager::install(pkg, ask = FALSE)
    }
}
library("limma")

# Read data
raw     <- read.csv(input_csv, check.names = FALSE)
run_ids <- raw[, 1]

# Build numeric matrix (dropping run-ID column)
mat <- data.frame(apply(raw[, -1, drop = FALSE], 2,
                        function(x) as.numeric(as.character(x))))
mat <- t(mat)   # proteins × samples

# ---- Build design matrix ----
design_cols <- list()

# One indicator per condition
for (cond in conds) {
    design_cols[[paste0("cond.", cond)]] <- as.numeric(grepl(cond, run_ids, fixed = TRUE))
}
# One indicator per batch
for (b in batches) {
    design_cols[[paste0("batch.", b)]] <- as.numeric(grepl(b, run_ids, fixed = TRUE))
}

design <- do.call(cbind, design_cols)
rownames(design) <- run_ids
colnames(design) <- names(design_cols)

cat(sprintf("Design matrix: %d samples x %d variables\n", nrow(design), ncol(design)))
cat("Samples per condition:\n")
for (cond in conds) {
    cat(sprintf("  %s: %d\n", cond, sum(grepl(cond, run_ids, fixed = TRUE))))
}

# Fit
fit <- lmFit(mat, design)
fit <- eBayes(fit)

# ---- Contrasts: each condition vs mean of all others ----
n_conds <- length(conds)
cond_colnames <- paste0("cond.", conds)

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

for (i in seq_along(conds)) {
    focal <- cond_colnames[i]
    others <- cond_colnames[-i]
    # contrast vector: +1 for focal, -1/(n-1) for each other, 0 for batches
    contrast_vec <- rep(0, ncol(design))
    names(contrast_vec) <- colnames(design)
    contrast_vec[focal]  <- 1
    contrast_vec[others] <- -1 / (n_conds - 1)

    cont_mat <- matrix(contrast_vec, ncol = 1,
                       dimnames = list(colnames(design), conds[i]))

    fit2 <- contrasts.fit(fit, cont_mat)
    fit2 <- eBayes(fit2)

    out_path <- file.path(output_dir, sprintf("limma_%s.tsv", conds[i]))
    write.fit(fit2, file = out_path)
    cat(sprintf("Written: %s\n", out_path))
}

cat("Done.\n")
