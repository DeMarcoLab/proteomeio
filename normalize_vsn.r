#!/usr/bin/env Rscript
# normalize_vsn.r: VSN normalisation of an intensity matrix.
#
#   Rscript normalize_vsn.r <in_csv> <out_csv>
#
# in_csv : features x samples, natural-scale intensities (NA = missing).
# out_csv: same shape, vsn::justvsn output (glog2 scale; NA kept).
suppressMessages({
    if (!requireNamespace("vsn", quietly = TRUE))
        stop("R package 'vsn' is not installed (BiocManager::install('vsn'))")
    library(vsn)
})
args <- commandArgs(trailingOnly = TRUE)
x <- as.matrix(read.csv(args[1], row.names = 1, check.names = FALSE))
y <- justvsn(x, verbose = FALSE)
write.csv(y, args[2])
cat(sprintf("vsn: %d features x %d samples\n", nrow(y), ncol(y)))
