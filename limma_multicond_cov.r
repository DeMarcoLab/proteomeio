#!/usr/bin/env Rscript
# DEPRECATED: no longer called by proteomeio.process.run_pipeline, which now
# runs DEA via limpa_pipeline.r (dpcDE, precision-weighted by limpa's
# quantification standard errors) — the direct replacement for this script's
# reference-level + covariate design. Kept for manual/direct use.
#
# limma_multicond_cov.r
#
# Multicondition limma with a single reference level and continuous covariates.
#
# Called via:
#   Rscript limma_multicond_cov.r <input_csv> <output_tsv> <ref_cond> <cov_csv> <cond1> [cond2 ...]
#
# Arguments:
#   input_csv  : CSV rows=samples, columns=proteins. First column = run IDs.
#   output_tsv : Path for output limma results TSV.
#   ref_cond   : Reference condition substring. Runs matching this are the
#                reference level (all condition indicators = 0).
#   cov_csv    : CSV with run IDs as row names, one column per numeric covariate.
#   cond1 ...  : One or more non-reference condition substrings. Each gets its
#                own binary indicator column (grepl, fixed=TRUE).
#
# Design matrix column order:
#   cond1_indicator, cond2_indicator, ..., cov1, cov2, ..., intercept
#
# Output: write.fit TSV — columns x1..xN hold condition coefficients,
#         xN+1..xM hold covariate coefficients, last = intercept.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 5) {
    stop(paste(
        "Usage: Rscript limma_multicond_cov.r",
        "<input_csv> <output_tsv> <ref_cond> <cov_csv> <cond1> [cond2 ...]"
    ))
}

input_csv  <- args[1]
output_tsv <- args[2]
ref_cond   <- args[3]
cov_csv    <- args[4]
conditions <- args[5:length(args)]   # non-reference conditions

for (pkg in c("limma")) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
        if (!requireNamespace("BiocManager", quietly = TRUE))
            install.packages("BiocManager", repos = "https://cloud.r-project.org")
        BiocManager::install(pkg, ask = FALSE)
    }
}
library("limma")

# ---- Read data ----
raw        <- read.csv(input_csv, check.names = FALSE)
run_ids    <- raw[, 1]
raw_num    <- data.frame(apply(raw, 2, function(x) as.numeric(as.character(x))))

# ---- Read covariates ----
cov_data <- read.csv(cov_csv, row.names = 1, check.names = FALSE)
cov_data <- cov_data[match(run_ids, rownames(cov_data)), , drop = FALSE]

# ---- Validate reference ----
ref_mask <- grepl(ref_cond, run_ids, fixed = TRUE)
cat(sprintf("Reference '%s': %d / %d samples\n",
            ref_cond, sum(ref_mask), length(run_ids)))

# ---- Build design matrix ----
# Rows = variables, cols = samples (limma convention for t(design))
design_rows <- list()
for (cond in conditions) {
    indicator <- as.numeric(grepl(cond, run_ids, fixed = TRUE))
    cat(sprintf("  Condition '%s': %d samples\n", cond, sum(indicator)))
    design_rows[[cond]] <- indicator
}
for (cn in colnames(cov_data)) {
    design_rows[[cn]] <- as.numeric(cov_data[[cn]])
}
design_rows[["intercept"]] <- rep(1, length(run_ids))

design_mat <- do.call(rbind, design_rows)
rownames(design_mat) <- names(design_rows)

cat(sprintf("Design matrix: %d variables x %d samples\n",
            nrow(design_mat), ncol(design_mat)))
cat(sprintf("Variables: %s\n", paste(rownames(design_mat), collapse = ", ")))

# ---- Fit limma ----
fit <- lmFit(t(raw_num), t(design_mat))
fit <- eBayes(fit)

cat("Top table (first condition coefficient):\n")
print(topTable(fit, coef = 1))

# ---- Write results ----
out_dir <- dirname(output_tsv)
if (nchar(out_dir) > 0 && out_dir != ".")
    dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
write.fit(fit, file = output_tsv)

# Append per-condition BH-adjusted p-values via topTable
res <- read.delim(output_tsv, row.names = 1, check.names = FALSE)
for (i in seq_along(conditions)) {
    tt <- topTable(fit, coef = i, number = Inf, sort.by = "none")
    col_name <- paste0("adj.P.Val.", rownames(design_mat)[i])
    res[[col_name]] <- tt[rownames(res), "adj.P.Val"]
}
write.table(res, file = output_tsv, sep = "\t", quote = FALSE)
cat(sprintf("Results written to: %s\n", output_tsv))
