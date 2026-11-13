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
#                  Quantification saves the protein EList as
#                  <output_dir>/y_protein.rds; giving that .rds file here
#                  skips quantification and runs DE only. A manifest with no
#                  rows quantifies only.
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
#                    block_csv     - (optional column; empty/NA = none) CSV
#                                    of Run -> block id, passed to
#                                    dpcDE(..., block=) (e.g. the MS run of
#                                    each channel-sample in multiplexed data).
#                    contrasts_csv - (optional column; empty/NA = none) CSV
#                                    contrast matrix: rows = "(Intercept)" +
#                                    design columns, one column per contrast.
#                                    Each contrast gets Coef./P.value./
#                                    adj.P.Val./SE./t.<contrast> columns
#                                    appended to output_tsv.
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
is_matrix <- grepl("\\.csv$", report_path)
if (grepl("\\.rds$", report_path)) {
    y.protein <- readRDS(report_path)
    cat("limpa quantification read from", report_path, "\n")
} else if (is_matrix) {
    # An already complete protein matrix (proteins x runs, natural log), e.g.
    # PG.MaxLFQ with imputation: fitted with limma (no limpa precision weights).
    m <- as.matrix(read.csv(report_path, row.names = 1, check.names = FALSE)) / LN2
    y.protein <- new("EList", list(E = m))
    cat("protein matrix read from", report_path, ":", nrow(m), "x", ncol(m), "\n")
} else {
    y.prec <- readDIANN(report_path,
                        qty.column = "Precursor.Normalised",
                        q.columns  = c("Q.Value", "Lib.Q.Value", "Lib.PG.Q.Value"),
                        q.cutoffs  = 0.01)

    # limpa's filters fail cryptically on an empty EList (e.g. filterSingletonPeptides:
    # "argument 2 is not a vector"), so report counts and stop clearly instead.
    check_prec <- function(y, step) {
        cat(sprintf("  precursors after %-22s: %d\n", step, nrow(y)))
        if (nrow(y) == 0)
            stop(sprintf("no precursors left after %s (report: %s)", step, report_path))
        y
    }
    y.prec <- check_prec(y.prec, "readDIANN (q <= 0.01)")
    y.prec <- check_prec(filterNonProteotypicPeptides(y.prec), "proteotypic filter")
    y.prec <- check_prec(filterCompoundProteins(y.prec), "compound-protein filter")
    y.prec <- check_prec(filterSingletonPeptides(y.prec, min.n.peptides = 2), "singleton filter")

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
    saveRDS(y.protein, file.path(out_dir, "y_protein.rds"))
}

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

    opt_path <- function(col) {
        if (!(col %in% colnames(manifest))) return(NA_character_)
        v <- manifest[[col]][i]
        if (is.na(v) || !nzchar(v)) NA_character_ else v
    }
    block_csv     <- opt_path("block_csv")
    contrasts_csv <- opt_path("contrasts_csv")

    opt_val <- function(col, default) {
        if (!(col %in% colnames(manifest))) return(default)
        v <- manifest[[col]][i]
        if (is.na(v) || !nzchar(as.character(v))) default else v
    }
    treat_lfc <- as.numeric(opt_val("treat_lfc", 0))
    p_adjust  <- as.character(opt_val("p_adjust", "BH"))
    moderate <- function(f) if (treat_lfc > 0) treat(f, lfc = treat_lfc) else eBayes(f)
    top <- function(f, coef) {
        if (treat_lfc > 0) topTreat(f, coef = coef, number = Inf, sort.by = "none",
                                    adjust.method = p_adjust)
        else topTable(f, coef = coef, number = Inf, sort.by = "none", adjust.method = p_adjust)
    }
    if (treat_lfc > 0) cat(sprintf("  treat: |log2 FC| > %g\n", treat_lfc))

    if (is_matrix) {
        if (is.na(block_csv)) {
            fit0 <- lmFit(y.protein, design)
        } else {
            block_df <- read.csv(block_csv, row.names = 1, check.names = FALSE,
                                 stringsAsFactors = FALSE)
            block <- block_df[match(run_names, rownames(block_df)), 1]
            corfit <- duplicateCorrelation(y.protein, design, block = block)
            fit0 <- lmFit(y.protein, design, block = block, correlation = corfit$consensus)
            cat(sprintf("  blocked on %d groups; consensus correlation = %.3f\n",
                        length(unique(block)), corfit$consensus))
        }
    } else if (is.na(block_csv)) {
        fit0 <- dpcDE(y.protein, design, plot = FALSE)
    } else {
        block_df <- read.csv(block_csv, row.names = 1, check.names = FALSE,
                             stringsAsFactors = FALSE)
        block <- block_df[match(run_names, rownames(block_df)), 1]
        if (anyNA(block))
            stop(sprintf("block_csv '%s' is missing rows for some runs in the report", block_csv))
        fit0 <- dpcDE(y.protein, design, plot = FALSE, block = block)
        cat(sprintf("  blocked on %d groups; consensus correlation = %.3f\n",
                    length(unique(block)),
                    if (is.null(fit0$correlation)) NA else fit0$correlation))
    }
    fit <- moderate(fit0)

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
        tt <- top(fit, coef_idx)
        res[[paste0("adj.P.Val.", cond)]] <- tt[rownames(res), "adj.P.Val"]
        se <- sqrt(fit$s2.post) * fit$stdev.unscaled[, coef_idx]
        names(se) <- rownames(fit)
        res[[paste0("SE.", cond)]] <- (se * LN2)[rownames(res)]
    }
    if (!is.na(contrasts_csv)) {
        cm <- as.matrix(read.csv(contrasts_csv, row.names = 1, check.names = FALSE))
        cm <- cm[match(colnames(design), rownames(cm)), , drop = FALSE]
        if (anyNA(cm))
            stop(sprintf("contrasts_csv '%s' rows must match the design columns", contrasts_csv))
        rownames(cm) <- colnames(design)
        cfit <- moderate(contrasts.fit(fit0, cm))
        cse  <- sqrt(cfit$s2.post) * cfit$stdev.unscaled
        for (j in seq_len(ncol(cm))) {
            cn <- colnames(cm)[j]
            tt <- top(cfit, j)
            res[[paste0("Coef.", cn)]]      <- (cfit$coefficients[, j] * LN2)[rownames(res)]
            res[[paste0("t.", cn)]]         <- cfit$t[rownames(res), j]
            res[[paste0("P.value.", cn)]]   <- cfit$p.value[rownames(res), j]
            res[[paste0("adj.P.Val.", cn)]] <- tt[rownames(res), "adj.P.Val"]
            res[[paste0("SE.", cn)]]        <- (cse[, j] * LN2)[rownames(res)]
        }
        cat(sprintf("  %d contrast(s) appended\n", ncol(cm)))
    }
    write.table(res, file = output_tsv, sep = "\t", quote = FALSE)
    cat(sprintf("  written to: %s\n", output_tsv))
}

cat(sprintf("\nAll outputs written to %s\n", normalizePath(out_dir)))
