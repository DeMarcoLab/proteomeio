#!/usr/bin/env Rscript
# rna_limma.r: differential expression of an RNA table with limma.
#
#   Rscript rna_limma.r <expr_csv> <design_csv> <contrasts_csv> <mode> <p_adjust> <out_dir>
#
# expr_csv      : genes x samples (first column: gene)
# design_csv    : samples x conditions, 0/1 (~0 + condition)
# contrasts_csv : conditions x contrasts, weights
# mode          : voom  (counts; TMM normalisation when edgeR is installed)
#                 trend (log values; limma-trend)
# Writes <out_dir>/contrast_<j>.csv (gene, log2FC, AveExpr, t, P.Value, adj.P.Val),
# one per contrast column, in order.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 6) stop("rna_limma.r: expected 6 arguments (see the header)")
expr_csv <- args[[1]]; design_csv <- args[[2]]; contrasts_csv <- args[[3]]
mode <- args[[4]]; padj <- args[[5]]; out_dir <- args[[6]]

if (!requireNamespace("limma", quietly = TRUE))
    stop("R package 'limma' is not installed (BiocManager::install('limma'))")
suppressPackageStartupMessages(library(limma))

x <- as.matrix(read.csv(expr_csv, row.names = 1, check.names = FALSE))
design <- as.matrix(read.csv(design_csv, row.names = 1, check.names = FALSE))
cm <- as.matrix(read.csv(contrasts_csv, row.names = 1, check.names = FALSE))
x <- x[, rownames(design), drop = FALSE]
cm <- cm[colnames(design), , drop = FALSE]

if (mode == "voom") {
    if (requireNamespace("edgeR", quietly = TRUE)) {
        d <- edgeR::calcNormFactors(edgeR::DGEList(counts = x))
        v <- voom(d, design)
        cat("voom, TMM normalisation (edgeR)\n")
    } else {
        v <- voom(x, design)
        cat("voom, library-size normalisation (edgeR not installed)\n")
    }
    fit <- lmFit(v, design)
    trend <- FALSE
} else {
    fit <- lmFit(x, design)
    trend <- TRUE
    cat("limma-trend on log values\n")
}
fit2 <- eBayes(contrasts.fit(fit, cm), trend = trend, robust = TRUE)
for (j in seq_len(ncol(cm))) {
    tt <- topTable(fit2, coef = j, number = Inf, sort.by = "none", adjust.method = padj)
    out <- data.frame(gene = rownames(tt), log2FC = tt$logFC, AveExpr = tt$AveExpr,
                      t = tt$t, P.Value = tt$P.Value, adj.P.Val = tt$adj.P.Val,
                      check.names = FALSE)
    write.csv(out, file.path(out_dir, sprintf("contrast_%d.csv", j)), row.names = FALSE)
    cat(sprintf("%s: %d genes at adj. p < 0.05\n", colnames(cm)[j], sum(out$adj.P.Val < 0.05)))
}
