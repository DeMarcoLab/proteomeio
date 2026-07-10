#!/usr/bin/env Rscript
# limpa_pipeline.r
#
# Single-invocation limpa quantification + differential expression, replacing
# the old iterative/KNN imputation + limma_multicond_cov.r flow.
#
#   Rscript limpa_pipeline.r <report_path> <output_dir> <manifest_csv>
#
# Arguments:
#   report_path  : DIA-NN report (.parquet or .tsv), precursor-level,
#                  UNLOGGED (natural intensity scale), already restricted by
#                  the caller to the runs/protein-groups it wants quantified.
#   output_dir   : Directory for quantification outputs.
#   manifest_csv : CSV with one row per DEA contrast group, columns:
#                    design_csv  - path to a CSV: rows = raw DIA-NN Run
#                                  names (matching readDIANN's column
#                                  names), columns = design-matrix
#                                  coefficients (condition indicators,
#                                  batch indicators, numeric covariates).
#                                  An "(Intercept)" column of 1s is added
#                                  automatically; do not include it.
#                    output_tsv  - where to write this group's DE results.
#                    conditions  - semicolon-separated list of column
#                                  names (from design_csv) that are the
#                                  focal condition coefficients for this
#                                  group; these get adj.P.Val.<name> and
#                                  SE.<name> columns appended.
#
# Steps: readDIANN -> proteotypic/compound/singleton filters -> dpc() once
# -> dpcQuant() once (protein-level, complete matrix + SE) -> dpcImpute()
# once (precursor-level, for QC parity with the old imputation_qc.png) ->
# dpcDE()+eBayes() once per manifest row (design differs per row, but the
# expensive dpc()/dpcQuant() steps are not repeated).
#
# Scale note: readDIANN(log=TRUE) works in log2, but the rest of this
# package works in natural log (np.log). Estimates and SEs are converted
# log2 -> ln (x log(2)) before saving so they line up with the rest of the
# pipeline. logFC/SE columns in the DE output are also converted to ln.

suppressMessages(library(limpa))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3)
    stop("Usage: Rscript limpa_pipeline.r <report_path> <output_dir> <manifest_csv>")
report_path  <- args[1]
out_dir      <- args[2]
manifest_csv <- args[3]
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

LN2 <- log(2)

# ---------------------------------------------------------------------
# Quantification (once)
# ---------------------------------------------------------------------
y.prec <- readDIANN(report_path,
                    qty.column = "Precursor.Normalised",
                    q.columns  = c("Q.Value", "Lib.Q.Value", "Lib.PG.Q.Value"),
                    q.cutoffs  = 0.01)

y.prec <- filterNonProteotypicPeptides(y.prec)
y.prec <- filterCompoundProteins(y.prec)
y.prec <- filterSingletonPeptides(y.prec, min.n.peptides = 2)

dpcest <- dpc(y.prec)

y.protein <- dpcQuant(y.prec, protein.id = "Protein.Group", dpc = dpcest)
y.prec.imp <- dpcImpute(y.prec, dpc = dpcest)

write.csv(y.protein$E * LN2,
          file.path(out_dir, "protein_quant.csv"))
write.csv(y.protein$other$standard.error * LN2,
          file.path(out_dir, "protein_se.csv"))
write.csv(y.protein$genes, file.path(out_dir, "protein_genes.csv"))
write.csv(y.prec.imp$E * LN2,
          file.path(out_dir, "precursor_impute.csv"))
write.csv(y.prec.imp$other$standard.error * LN2,
          file.path(out_dir, "precursor_se.csv"))

cat("limpa quantification done:\n")
cat("  proteins  :", nrow(y.protein),  "x", ncol(y.protein),  "\n")
cat("  precursors:", nrow(y.prec.imp), "x", ncol(y.prec.imp), "\n")

# ---------------------------------------------------------------------
# Differential expression (once per manifest row)
# ---------------------------------------------------------------------
manifest <- read.csv(manifest_csv, stringsAsFactors = FALSE)

run_names <- colnames(y.protein)

for (i in seq_len(nrow(manifest))) {
    design_csv <- manifest$design_csv[i]
    output_tsv <- manifest$output_tsv[i]
    conditions <- strsplit(manifest$conditions[i], ";", fixed = TRUE)[[1]]

    cov_data <- read.csv(design_csv, row.names = 1, check.names = FALSE)
    cov_data <- cov_data[match(run_names, rownames(cov_data)), , drop = FALSE]
    if (anyNA(cov_data))
        stop(sprintf("design_csv '%s' is missing rows for some runs in the report", design_csv))

    design <- as.matrix(cbind(`(Intercept)` = 1, cov_data))
    storage.mode(design) <- "double"
    rownames(design) <- run_names

    cat(sprintf("\n[DE group %d/%d] design: %d samples x %d coefficients (%s)\n",
                i, nrow(manifest), nrow(design), ncol(design),
                paste(colnames(design), collapse = ", ")))

    fit <- dpcDE(y.protein, design, plot = FALSE)
    fit <- eBayes(fit)

    out_subdir <- dirname(output_tsv)
    if (nchar(out_subdir) > 0 && out_subdir != ".")
        dir.create(out_subdir, recursive = TRUE, showWarnings = FALSE)
    write.fit(fit, file = output_tsv)

    # Convert logFC/SE columns from log2 -> ln, and append adjusted p-values
    # + standard errors for the focal condition coefficients.
    res <- read.delim(output_tsv, row.names = 1, check.names = FALSE)
    for (coef_name in colnames(design)) {
        coef_col <- paste0("Coef.", coef_name)
        if (coef_col %in% colnames(res))
            res[[coef_col]] <- res[[coef_col]] * LN2
    }
    for (cond in conditions) {
        coef_idx <- match(cond, colnames(design))
        if (is.na(coef_idx)) {
            warning(sprintf("condition '%s' not found in design columns; skipping", cond))
            next
        }
        tt <- topTable(fit, coef = coef_idx, number = Inf, sort.by = "none")
        res[[paste0("adj.P.Val.", cond)]] <- tt[rownames(res), "adj.P.Val"]
        se <- sqrt(fit$s2.post) * fit$stdev.unscaled[, coef_idx]
        names(se) <- rownames(fit)
        res[[paste0("SE.", cond)]] <- (se * LN2)[rownames(res)]
    }
    write.table(res, file = output_tsv, sep = "\t", quote = FALSE)
    cat(sprintf("  written to: %s\n", output_tsv))
}

cat(sprintf("\nAll outputs written to %s\n", normalizePath(out_dir)))
