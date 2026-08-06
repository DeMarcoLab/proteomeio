#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) {
  stop("Usage: Rscript clusterprofiler_go.r <input_csv> <up_out_csv> <down_out_csv> [orgdb] [ont] [keytype] [p_adjust_method] [qvalue_cutoff] [universe_csv]")
}

input_csv <- args[[1]]
up_out <- args[[2]]
down_out <- args[[3]]
orgdb_pkg <- if (length(args) >= 4) args[[4]] else "org.Mm.eg.db"
ont <- if (length(args) >= 5) args[[5]] else "BP"
keytype <- if (length(args) >= 6) args[[6]] else "AUTO"
p_adjust_method <- if (length(args) >= 7) args[[7]] else "BH"
qvalue_cutoff <- if (length(args) >= 8) as.numeric(args[[8]]) else 0.05
universe_csv <- if (length(args) >= 9) args[[9]] else ""

ensure_cran_pkg <- function(pkg) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    message(sprintf("Installing missing CRAN package: %s", pkg))
    install.packages(pkg, repos = "https://cloud.r-project.org")
  }
  if (!requireNamespace(pkg, quietly = TRUE)) {
    stop(sprintf("Failed to install required CRAN package: %s", pkg))
  }
}

ensure_bioc_pkg <- function(pkg) {
  if (requireNamespace(pkg, quietly = TRUE)) return(invisible(NULL))
  stop(sprintf(
    paste0(
      "Required R package '%s' is not installed.\n",
      "Install it in R with:\n",
      "  BiocManager::install('%s')\n",
      "or in the conda environment:\n",
      "  conda install -c conda-forge -c bioconda bioconductor-%s\n",
      "Or pass rscript='/usr/local/bin/Rscript' to run_pipeline() to use a system R that has it."
    ),
    pkg, pkg, tolower(pkg)
  ))
}

ensure_bioc_pkg("clusterProfiler")
ensure_bioc_pkg("AnnotationDbi")
ensure_bioc_pkg(orgdb_pkg)
ensure_cran_pkg("readr")

suppressPackageStartupMessages(library(clusterProfiler))
suppressPackageStartupMessages(library(readr))
suppressPackageStartupMessages(library(AnnotationDbi))
suppressPackageStartupMessages(library(orgdb_pkg, character.only = TRUE))

orgdb <- get(orgdb_pkg)

in_df <- readr::read_csv(input_csv, show_col_types = FALSE)
if (!all(c("gene", "direction") %in% colnames(in_df))) {
  stop("Input CSV must contain columns: gene,direction")
}

split_tokens <- function(x) {
  toks <- unlist(strsplit(as.character(x), "[,;|]", perl = TRUE))
  toks <- trimws(toks)
  toks[toks != ""]
}

clean_token <- function(x) {
  x <- trimws(as.character(x))
  x <- sub("^sp\\|", "", x)
  x <- sub("^tr\\|", "", x)
  x <- sub("\\|.*$", "", x)
  x <- sub("-\\d+$", "", x)
  x <- sub("\\.\\d+$", "", x)
  trimws(x)
}

normalize_genes <- function(gene_vec) {
  toks <- unique(unlist(lapply(gene_vec, split_tokens)))
  toks <- toks[toks != ""]
  if (length(toks) == 0) {
    return(character(0))
  }

  cleaned <- unique(vapply(toks, clean_token, FUN.VALUE = ""))

  if (toupper(keytype) != "AUTO") {
    return(unique(cleaned[cleaned != ""]))
  }

  # Standard UniProt accessions start with any letter (including O/P/Q, which
  # a previous [A-NR-Z] character class incorrectly excluded, silently
  # failing to recognize accessions like P12345/Q9Y6K9/O43426 as UniProt IDs
  # and falling through to treating them as unmapped gene symbols).
  is_uniprot <- grepl("^[A-Z][0-9][A-Z0-9]{3}[0-9]$|^A0A[0-9A-Z]{7,}$", cleaned)
  if (sum(is_uniprot) == 0) {
    return(unique(toks))
  }

  mapped <- AnnotationDbi::select(
    orgdb,
    keys = unique(cleaned[is_uniprot]),
    columns = c("SYMBOL", "UNIPROT"),
    keytype = "UNIPROT"
  )
  syms <- unique(mapped$SYMBOL[!is.na(mapped$SYMBOL) & mapped$SYMBOL != ""])
  if (length(syms) == 0) {
    return(unique(toks))
  }
  return(unique(syms))
}

run_enrich <- function(genes) {
  genes <- normalize_genes(genes)
  genes <- unique(genes[!is.na(genes) & genes != ""])
  if (length(genes) == 0) {
    return(data.frame())
  }

  universe_genes <- NULL
  if (nzchar(universe_csv) && file.exists(universe_csv)) {
    uni_df <- readr::read_csv(universe_csv, show_col_types = FALSE)
    if (nrow(uni_df) > 0) {
      uni_col <- if ("gene" %in% colnames(uni_df)) "gene" else colnames(uni_df)[1]
      universe_genes <- normalize_genes(uni_df[[uni_col]])
      universe_genes <- unique(universe_genes[!is.na(universe_genes) & universe_genes != ""])
      if (length(universe_genes) == 0) {
        universe_genes <- NULL
      }
    }
  }

  resolved_keytype <- ifelse(toupper(keytype) == "AUTO", "SYMBOL", keytype)
  enr <- clusterProfiler::enrichGO(
    gene = genes,
    universe = universe_genes,
    OrgDb = orgdb,
    keyType = resolved_keytype,
    ont = ont,
    pvalueCutoff = 1,
    pAdjustMethod = p_adjust_method,
    qvalueCutoff = qvalue_cutoff
  )

  if (is.null(enr)) {
    return(data.frame())
  }

  out <- as.data.frame(enr)
  if (is.null(out) || nrow(out) == 0) {
    return(data.frame())
  }
  out
}

genes_up <- in_df$gene[tolower(in_df$direction) == "up"]
genes_down <- in_df$gene[tolower(in_df$direction) == "down"]

enrich_up <- run_enrich(genes_up)
enrich_down <- run_enrich(genes_down)

write.csv(enrich_up, up_out, row.names = FALSE)
write.csv(enrich_down, down_out, row.names = FALSE)
