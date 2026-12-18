#!/usr/bin/env Rscript
# annotate.r: gene symbols and cellular compartments (GO cellular component,
# with every ancestor term: OrgDb GOALL) of protein identifiers.
#
#   Rscript annotate.r <input_csv> <compartments_csv> <orgdb> <out_csv> [experimental]
#                      [proteome_csv]
#
# input_csv        : column id (UniProt accessions, ";"-separated groups, or symbols)
# compartments_csv : columns go,name (the compartments to report)
# out_csv          : columns id,symbol,compartments (names joined by ";")
# experimental     : 1 to count only annotations with experimental evidence
#                    (EXP, IDA, IPI, IMP, IGI, IEP and the high-throughput HTP, HDA,
#                    HMP, HGI, HEP); default 0 (every evidence code)
# proteome_csv     : if given, the whole proteome's counts: columns name, genes (genes
#                    of the organism with a UniProt entry annotated to the compartment;
#                    name "" : with any of them), proteome (genes with a UniProt entry)
#
# Identifiers are mapped as in enrich.r: UniProt accessions with the OrgDb,
# the rest taken as gene symbols (case ignored).

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) stop("annotate.r: expected 4 arguments (see the header)")
input_csv <- args[[1]]; comp_csv <- args[[2]]; orgdb_pkg <- args[[3]]; out_csv <- args[[4]]
experimental <- length(args) >= 5 && args[[5]] == "1"
EXPERIMENTAL <- c("EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "HTP", "HDA", "HMP", "HGI", "HEP")

for (pkg in c("AnnotationDbi", orgdb_pkg))
    if (!requireNamespace(pkg, quietly = TRUE))
        stop(sprintf("R package '%s' is not installed (BiocManager::install('%s'))", pkg, pkg))
suppressPackageStartupMessages({
    library(AnnotationDbi)
    library(orgdb_pkg, character.only = TRUE)
})
orgdb <- get(orgdb_pkg)

first_token <- function(x) {
    x <- sub("[,;].*$", "", as.character(x))
    x <- sub("^(sp|tr)\\|([^|]+)\\|.*$", "\\2", x)
    x <- sub("-\\d+$", "", x)
    trimws(sub("\\.\\d+$", "", x))
}
is_uniprot <- function(x) grepl("^[OPQ][0-9][A-Z0-9]{3}[0-9]$|^[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}$", x)

lookup <- function(keys, keytype, col) {
    if (!length(keys)) return(character(0))
    m <- tryCatch(suppressMessages(AnnotationDbi::select(orgdb, keys = unique(keys),
                                                         columns = col, keytype = keytype)),
                  error = function(e) NULL)
    if (is.null(m)) return(rep(NA_character_, length(keys)))
    m <- m[!is.na(m[[col]]) & !duplicated(m[[keytype]]), ]
    m[[col]][match(keys, m[[keytype]])]
}

org_symbols <- keys(orgdb, keytype = "SYMBOL")
canon_symbol <- function(x) {
    hit <- org_symbols[match(toupper(x), toupper(org_symbols))]
    ifelse(x %in% org_symbols | is.na(hit), x, hit)
}

ids <- read.csv(input_csv, stringsAsFactors = FALSE, colClasses = "character")$id
tok <- first_token(ids)
entrez <- rep(NA_character_, length(tok))
up <- is_uniprot(tok)
if (any(up) && "UNIPROT" %in% keytypes(orgdb)) entrez[up] <- lookup(tok[up], "UNIPROT", "ENTREZID")
rest <- is.na(entrez)
if (any(rest)) entrez[rest] <- lookup(canon_symbol(tok[rest]), "SYMBOL", "ENTREZID")
symbol <- rep(NA_character_, length(tok))
ok <- !is.na(entrez)
symbol[ok] <- lookup(entrez[ok], "ENTREZID", "SYMBOL")
cat(sprintf("mapped %d / %d identifiers to %s genes\n", sum(ok), length(tok), orgdb_pkg))

comp <- read.csv(comp_csv, stringsAsFactors = FALSE)
compartments <- rep("", length(tok))
if (any(ok)) {
    g <- tryCatch(suppressMessages(AnnotationDbi::select(orgdb, keys = unique(entrez[ok]),
                                                         columns = c("GOALL", "ONTOLOGYALL", "EVIDENCEALL"),
                                                         keytype = "ENTREZID")),
                  error = function(e) NULL)
    if (!is.null(g)) {
        g <- g[!is.na(g$GOALL) & g$ONTOLOGYALL == "CC" & g$GOALL %in% comp$go, ]
        if (experimental) g <- g[g$EVIDENCEALL %in% EXPERIMENTAL, ]
        g$name <- comp$name[match(g$GOALL, comp$go)]
        g$rank <- match(g$GOALL, comp$go)
        g <- unique(g[order(g$rank), c("ENTREZID", "name")])
        per <- tapply(g$name, g$ENTREZID, function(v) paste(unique(v), collapse = ";"))
        hit <- as.character(per[entrez])
        compartments <- ifelse(is.na(hit), "", hit)
    }
}
cat(sprintf("%d identifiers with a compartment\n", sum(nzchar(compartments))))
write.csv(data.frame(id = ids, symbol = ifelse(is.na(symbol), "", symbol),
                     compartments = compartments),
          out_csv, row.names = FALSE)

if (length(args) >= 6 && nzchar(args[[6]])) {
    genes <- if ("UNIPROT" %in% keytypes(orgdb)) {
        m <- suppressMessages(AnnotationDbi::select(orgdb, keys = keys(orgdb, keytype = "UNIPROT"),
                                                    columns = "ENTREZID", keytype = "UNIPROT"))
        unique(na.omit(m$ENTREZID))
    } else keys(orgdb, keytype = "ENTREZID")
    per_go <- lapply(comp$go, function(go) {
        a <- tryCatch(suppressMessages(AnnotationDbi::select(orgdb, keys = go,
                                                             columns = c("ENTREZID", "EVIDENCEALL"),
                                                             keytype = "GOALL")),
                      error = function(e) NULL)
        if (is.null(a)) return(character(0))
        if (experimental) a <- a[a$EVIDENCEALL %in% EXPERIMENTAL, ]
        intersect(unique(na.omit(a$ENTREZID)), genes)
    })
    names_u <- unique(comp$name)
    per_name <- lapply(names_u, function(nm) unique(unlist(per_go[comp$name == nm])))
    any_c <- unique(unlist(per_name))
    write.csv(data.frame(name = c(names_u, ""), genes = c(lengths(per_name), length(any_c)),
                         proteome = length(genes)),
              args[[6]], row.names = FALSE)
    cat(sprintf("proteome: %d genes, %d with a compartment\n", length(genes), length(any_c)))
}
