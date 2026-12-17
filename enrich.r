#!/usr/bin/env Rscript
# enrich.r: over-representation (ORA) or GSEA with clusterProfiler, against
# GO, KEGG or Reactome.
#
#   Rscript enrich.r <mode> <database> <input_csv> <out_prefix> <orgdb> <ont>
#                    <p_adjust_method> <qvalue_cutoff> <universe_csv> <simplify>
#                    <kegg_org> <reactome_org>
#
# mode       : ora | gsea
# input_csv  : ora: columns gene,direction (up/down); gsea: columns gene,score
# out_prefix : ora writes <out_prefix>_up.csv and _down.csv; gsea <out_prefix>_gsea.csv;
#              both <out_prefix>_map.csv (gene, mapped, symbol: each input identifier)
# universe   : csv with column gene (ORA background), or "" for none
# simplify   : 1 to merge redundant GO terms (clusterProfiler::simplify)
#
# Protein identifiers (UniProt accessions, possibly ";"-separated groups) are
# mapped with the OrgDb: to SYMBOL for GO, to ENTREZID for KEGG / Reactome.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 12) stop("enrich.r: expected 12 arguments (see the header)")
mode <- args[[1]]; db <- args[[2]]; input_csv <- args[[3]]; out_prefix <- args[[4]]
orgdb_pkg <- args[[5]]; ont <- args[[6]]; padj <- args[[7]]
qcut <- as.numeric(args[[8]]); universe_csv <- args[[9]]; do_simplify <- args[[10]] == "1"
kegg_org <- args[[11]]; reactome_org <- args[[12]]

need <- function(pkg) {
    if (!requireNamespace(pkg, quietly = TRUE))
        stop(sprintf("R package '%s' is not installed (BiocManager::install('%s'))", pkg, pkg))
}
need("clusterProfiler"); need("AnnotationDbi"); need(orgdb_pkg)
if (db == "Reactome") need("ReactomePA")
suppressPackageStartupMessages({
    library(clusterProfiler)
    library(AnnotationDbi)
    library(orgdb_pkg, character.only = TRUE)
})
orgdb <- get(orgdb_pkg)
to_type <- if (db == "GO") "SYMBOL" else "ENTREZID"

first_token <- function(x) {
    x <- sub("[,;|].*$", "", as.character(x))
    x <- sub("^(sp|tr)\\|", "", x)
    x <- sub("-\\d+$", "", x)
    trimws(sub("\\.\\d+$", "", x))
}
is_uniprot <- function(x) grepl("^[A-Z][0-9][A-Z0-9]{3}[0-9]$|^A0A[0-9A-Z]{7,}$", x)

# id -> mapped id (first match); identifiers that are not UniProt accessions
# are taken as gene symbols.
map_ids <- function(ids) {
    tok <- first_token(ids)
    out <- rep(NA_character_, length(tok))
    up <- is_uniprot(tok)
    lookup <- function(keys, keytype, col) {
        # select() fails when none of the keys is valid (e.g. gene symbols that
        # look like accessions): no match then.
        m <- tryCatch(suppressMessages(AnnotationDbi::select(orgdb, keys = unique(keys),
                                                             columns = col, keytype = keytype)),
                      error = function(e) NULL)
        if (is.null(m)) return(rep(NA_character_, length(keys)))
        m <- m[!is.na(m[[col]]) & !duplicated(m[[keytype]]), ]
        m[[col]][match(keys, m[[keytype]])]
    }
    if (any(up)) out[up] <- lookup(tok[up], "UNIPROT", to_type)
    # Identifiers that are not (mapped) UniProt accessions are taken as symbols,
    # matched to the OrgDb's symbols ignoring case (ACTB / Actb).
    rest <- is.na(out)
    if (any(rest)) {
        sym <- canon_symbol(tok[rest])
        if (to_type == "SYMBOL") out[rest] <- sym
        else out[rest] <- lookup(sym, "SYMBOL", "ENTREZID")
    }
    out
}

org_symbols <- keys(orgdb, keytype = "SYMBOL")
canon_symbol <- function(x) {
    hit <- org_symbols[match(toupper(x), toupper(org_symbols))]
    ifelse(x %in% org_symbols | is.na(hit), x, hit)
}

# Stop with a clear message when the identifiers are not of this organism
# (e.g. mouse symbols against org.Hs.eg.db): enrichment would find nothing.
check_known <- function(mapped, what, min_frac = 0.05) {
    n <- sum(!is.na(mapped))
    known <- if (to_type == "SYMBOL") sum(mapped %in% org_symbols) else n
    cat(sprintf("%s: %d / %d identifiers known to %s\n", what, known, length(mapped), orgdb_pkg))
    if (length(mapped) >= 20 && known < min_frac * length(mapped))
        stop(sprintf(paste0("only %d of %d %s identifiers are genes of %s: is the organism ",
                            "right? (e.g. %s)"), known, length(mapped), what, orgdb_pkg,
                     paste(head(unique(na.omit(mapped)), 4), collapse = ", ")))
}

as_df <- function(res) {
    if (is.null(res)) return(data.frame())
    if (do_simplify && db == "GO" && ont != "ALL") {
        res <- tryCatch(clusterProfiler::simplify(res), error = function(e) {
            message("simplify skipped: ", conditionMessage(e)); res })
    }
    if (db != "GO") res <- tryCatch(setReadable(res, OrgDb = orgdb, keyType = "ENTREZID"),
                                    error = function(e) res)
    out <- as.data.frame(res)
    if (is.null(out)) data.frame() else out
}

in_df <- read.csv(input_csv, stringsAsFactors = FALSE)
in_df$mapped <- map_ids(in_df$gene)
cat(sprintf("mapped %d / %d identifiers to %s\n", sum(!is.na(in_df$mapped)), nrow(in_df), to_type))
check_known(in_df$mapped, "input", if (mode == "gsea") 0.3 else 0.05)
# The input identifiers with their gene symbols (as the result tables'
# geneID / core_enrichment name them), for drawing terms with their proteins.
sym <- if (to_type == "SYMBOL") in_df$mapped else {
    ok <- !is.na(in_df$mapped)
    out <- rep(NA_character_, nrow(in_df))
    if (any(ok)) {
        m <- tryCatch(suppressMessages(AnnotationDbi::select(orgdb, keys = unique(in_df$mapped[ok]),
                                                             columns = "SYMBOL", keytype = "ENTREZID")),
                      error = function(e) NULL)
        if (!is.null(m)) out[ok] <- m$SYMBOL[match(in_df$mapped[ok], m$ENTREZID)]
    }
    out
}
write.csv(data.frame(gene = in_df$gene, mapped = in_df$mapped, symbol = sym),
          paste0(out_prefix, "_map.csv"), row.names = FALSE)

if (mode == "ora") {
    universe <- NULL
    if (nzchar(universe_csv) && file.exists(universe_csv)) {
        u <- read.csv(universe_csv, stringsAsFactors = FALSE)
        universe <- map_ids(u[[1]])
        check_known(universe, "universe", 0.3)
        universe <- unique(na.omit(universe))
        if (length(universe) == 0) universe <- NULL
    }
    run <- function(genes) {
        genes <- unique(na.omit(genes))
        if (length(genes) == 0) return(data.frame())
        res <- switch(db,
            GO = enrichGO(genes, OrgDb = orgdb, keyType = "SYMBOL", ont = ont,
                          universe = universe, pvalueCutoff = 1, pAdjustMethod = padj,
                          qvalueCutoff = 1),
            KEGG = enrichKEGG(genes, organism = kegg_org, keyType = "ncbi-geneid",
                              universe = universe, pvalueCutoff = 1, pAdjustMethod = padj,
                              qvalueCutoff = 1),
            Reactome = ReactomePA::enrichPathway(genes, organism = reactome_org,
                                                 universe = universe, pvalueCutoff = 1,
                                                 pAdjustMethod = padj, qvalueCutoff = 1))
        out <- as_df(res)
        if (nrow(out)) out <- out[out$p.adjust < qcut, , drop = FALSE]
        out
    }
    for (side in c("up", "down")) {
        out <- run(in_df$mapped[tolower(in_df$direction) == side])
        write.csv(out, paste0(out_prefix, "_", side, ".csv"), row.names = FALSE)
        cat(sprintf("%s: %d terms at adj. p < %g\n", side, nrow(out), qcut))
    }
} else {
    d <- in_df[!is.na(in_df$mapped) & is.finite(in_df$score), ]
    d <- d[order(-abs(d$score)), ]
    d <- d[!duplicated(d$mapped), ]
    gl <- sort(setNames(d$score, d$mapped), decreasing = TRUE)
    set.seed(1)
    res <- switch(db,
        GO = gseGO(gl, OrgDb = orgdb, keyType = "SYMBOL", ont = ont, pvalueCutoff = 1,
                   pAdjustMethod = padj, verbose = FALSE),
        KEGG = gseKEGG(gl, organism = kegg_org, keyType = "ncbi-geneid", pvalueCutoff = 1,
                       pAdjustMethod = padj, verbose = FALSE),
        Reactome = ReactomePA::gsePathway(gl, organism = reactome_org, pvalueCutoff = 1,
                                          pAdjustMethod = padj, verbose = FALSE))
    out <- as_df(res)
    if (nrow(out)) out <- out[out$p.adjust < qcut, , drop = FALSE]
    write.csv(out, paste0(out_prefix, "_gsea.csv"), row.names = FALSE)
    cat(sprintf("GSEA: %d ranked genes, %d sets at adj. p < %g\n", length(gl), nrow(out), qcut))
}
