#!/usr/bin/env Rscript
# limpa_mds.r
#
# SE-weighted MDS ("leading z-statistic") coordinates via limpa's
# plotMDSUsingSEs, run with plot=FALSE so the coordinates can be extracted
# and re-plotted in Python with styling consistent with the rest of the
# pipeline's plots (batch/condition coloring, run labels, etc.).
#
#   Rscript limpa_mds.r <quant_csv> <se_csv> <output_csv> [top]
#
# Arguments:
#   quant_csv, se_csv : CSV, rows = proteins, columns = runs -- i.e. the
#                       SAME orientation dpcQuant's EList uses natively
#                       (NOT the Run x Protein orientation of Python's
#                       pcadf). Any consistent log scale works: the
#                       z-statistic plotMDSUsingSEs computes is a ratio of
#                       squared differences to squared SEs, so a common
#                       log-base rescaling of both E and SE cancels out.
#   output_csv        : written with columns Run, dim1, dim2,
#                       var.explained.1, var.explained.2 (variance-explained
#                       values are the same on every row -- one CSV, no
#                       separate metadata file).
#   top               : number of top (largest z-statistic) proteins used
#                       per pairwise sample comparison. Default 500
#                       (limpa's own default).

suppressMessages(library(limpa))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3)
    stop("Usage: Rscript limpa_mds.r <quant_csv> <se_csv> <output_csv> [top]")
quant_csv  <- args[1]
se_csv     <- args[2]
output_csv <- args[3]
top        <- if (length(args) >= 4) as.integer(args[4]) else 500

E  <- as.matrix(read.csv(quant_csv, row.names = 1, check.names = FALSE))
SE <- as.matrix(read.csv(se_csv,    row.names = 1, check.names = FALSE))
SE <- SE[rownames(E), colnames(E), drop = FALSE]

# plotMDSUsingSEs only needs $E and $other$standard.error -- a plain list
# works fine, no need to construct a full EList object.
y <- list(E = E, other = list(standard.error = SE))
mds <- plotMDSUsingSEs(y, top = top, plot = FALSE)

out_dir <- dirname(output_csv)
if (nchar(out_dir) > 0 && out_dir != ".")
    dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

out <- data.frame(
    Run = colnames(E),
    dim1 = mds$x,
    dim2 = mds$y,
    var.explained.1 = mds$var.explained[mds$dim.plot[1]],
    var.explained.2 = mds$var.explained[mds$dim.plot[2]]
)
write.csv(out, output_csv, row.names = FALSE)
cat(sprintf("MDS written to %s (top=%d, %d samples, %d proteins)\n",
            output_csv, top, ncol(E), nrow(E)))
