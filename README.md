# proteomeio

A Python toolkit for end-to-end DIA-NN proteomics analysis: loading, QC,
limpa-based quantification (with propagated standard errors, no separate
imputation step), differential abundance (limpa's `dpcDE`), and GO
enrichment. Wraps R statistical tools (limpa, clusterProfiler) via subprocess
while keeping the primary workflow in Python/pandas.

> **Deprecated methods.** Earlier versions of this pipeline quantified via
> scikit-learn imputation (`iterative_impute`/`knn_impute`) and ran DEA via
> hand-rolled limma R scripts. Those functions/scripts still exist and work,
> but `run_pipeline` no longer calls them — see "R scripts" and the module
> reference below for what's deprecated vs. current.

---

## Installation

The package is not on PyPI. Install directly from the local path:

```bash
pip install -e /path/to/proteomeio
```

Or add the parent directory to `sys.path`:

```python
import sys
sys.path.insert(0, '/path/to/packages')
import proteomeio as pio
```

### Dependencies

**Python:** pandas, numpy, scipy, scikit-learn, matplotlib, seaborn, scanpy,
anndata, harmonypy

**R** (must be on `PATH`): limpa (Bioconductor), clusterProfiler, org.*.eg.db
annotation packages for each organism you'll analyze. (limma, needed by the
deprecated R scripts, is a limpa dependency so it's present regardless.)

---

## Quick start — full pipeline

```python
import proteomeio as pio

# All pairwise comparisons (default — no reference_condition needed)
results = pio.run_pipeline(
    report_path='diann-result/report.parquet',
    output_dir='./analysis_out',
    condition_substrings={'DMSO': 'DMSO', 'AGX51withVITE': 'Combo', 'AGX51': 'AGX51', 'VITE': 'VITE'},
    go_organism='hsapiens',
)
# results['dea'] is a dict keyed by comparison label:
#   {'AGX51_vs_DMSO': df, 'VITE_vs_DMSO': df, 'Combo_vs_DMSO': df,
#    'VITE_vs_AGX51': df, 'Combo_vs_AGX51': df, 'Combo_vs_VITE': df}

# Single reference (limit to comparisons against DMSO)
results = pio.run_pipeline(
    ...,
    condition_substrings={'DMSO': 'DMSO', 'AGX51': 'AGX51', 'VITE': 'VITE'},
    reference_condition='DMSO',
    go_organism='hsapiens',
)
# results['dea'] → {'AGX51_vs_DMSO': df, 'VITE_vs_DMSO': df}

# results keys:
# results['pcadf_qc']       — pre-quantification QC matrix (diagnostic only)
# results['pcadf']          — limpa-quantified run × protein matrix (complete, no NaNs)
# results['se']             — per-cell standard errors matching pcadf
# results['corrected']      — batch + missingness corrected matrix
# results['corrected_se']   — SEs matching corrected (correction uncertainty propagated in)
# results['dea']            — dict[comparison_key → DE DataFrame]
# results['go_results']     — dict[comparison_key → (up_df, down_df)]
# results['mds']            — dict['quantified_uncorrected'|'quantified_corrected' → coords df]
# results['protein_genes']  — per-protein annotation/QC (NPeptides, PropObs) from dpcQuant
# results['peptide_quant']  — precursor-level quantities from dpcImpute (manual use)
# results['peptide_se']     — precursor-level SEs from dpcImpute (manual use)
```

Outputs are written step by step to `./analysis_out/nodes/` (see "Analysis
as a tree of steps" below). Calling `run_pipeline` again reuses every step whose
outputs are current for its arguments, so changing e.g. `run_cut` reruns the
run cut and the steps after it only; `recompute=True` reruns everything. Any
step parameter without its own argument can be set with
`overrides={step: {param: value}}` (e.g. `{'normalize': {'skip': False,
'method': 'quantile'}}`; version-1 stage names such as `qc` still work).

---

## Analysis as a tree of steps

An analysis is a tree of **nodes**: each node is one step with its parameters,
and a node's children continue the analysis from it. Two children of one node
are two **branches**, e.g. the same data with two run cuts or two
normalisations, analysed side by side. **Plot** nodes hang off a data node,
never have children, and never branch.

Steps exchange **artifacts** (`clean`: the filtered precursor report, `runs`:
run decisions, `qcmat`: the QC matrix, `quant`: the protein matrix, `de`:
differential abundance, `matrix`: the corrected matrix, ...). A node reads each
artifact it needs from its nearest ancestor that provides it. A skipped node
provides nothing, so the data passes through it; multiplex-only steps are
skipped the same way on a label-free report.

A node's **key** hashes its step, the step's code version, its parameters (and
the size/mtime of any input file) and the keys of the nodes it reads. Its
outputs are written to `OUT/nodes/<step>/<key>/` (data, plots, tables and
`stage.json`: key, parameters, the keys it read, a summary and a manifest).
So a node is *current* when that folder exists; editing a node makes it and
everything reading from it *stale*, nothing else; and two branches whose
upstream nodes are identical share those outputs. A node is computed in
`<key>.new/` and swapped in only on success; a failed node blocks the nodes
that read it, and independent ones still run.

| Step | Reads | Does |
|---|---|---|
| `read` | report | read the report (or several, merged or as distinct runs), drop runs by name; channels, duplicate runs |
| `channel_norm` *(multiplexed)* | report | normalise every channel on a spike-in channel |
| `channel_split` *(multiplexed)* | report | per-channel samples, or total protein (summed channels); fork it to analyse both |
| `precursor_filter` | report | q-value filters, log transform |
| `peptide_filter` | clean | proteotypic, minimum peptides, unmodified, charges |
| `contaminants` | clean | contaminant protein groups and groups sharing their precursors |
| `protein_sets` *(skipped by default)* | clean | named sets of protein groups (organism, source, name, counts, rules) and shared-precursor categories between sets: `protein_sets.csv` |
| `protein_select` *(skipped by default)* | clean | removes protein groups by hand from the data (whole group ids, any accession in a group, or whole protein sets): `removed_proteins.csv` |
| `samples` | clean | samples table (condition, batch, subject, covariates, pulse time, include), overrides, identification counts |
| `run_filter` | runs | duplicate runs, minimum proteins |
| `run_cut` | runs | smooth-min / GMM / manual cut on identifications |
| `qc_matrix` | clean, runs | samples x protein groups matrix (PG.MaxLFQ, missing kept) |
| `outlier_qc` | qcmat, runs | median correlation and PCA distance (robust z, within condition) |
| `feature_cut` | qcmat | smooth-min / max missing |
| `normalize` | clean, qcmat | median, quantile or VSN normalisation of precursor intensities, or cell-size rulers for single cells (see [References](#references)) |
| `quant` | clean, qcmat | limpa `dpcQuant`, or PG.MaxLFQ + KNN / iterative imputation (sensitivity checks) |
| `de_fit` | qcmat, quant | limpa `dpcDE` (limma for imputed matrices): pairwise / reference / vs-mean / custom contrasts, subject blocking, sample covariates, `treat`, p-adjust method, minimum observations |
| `correct` | quant (de) | regress batch / missingness / covariates out (coefficients from the DE fit, or its own regression), SEs propagated |
| `enrich` | de | ORA or GSEA on GO / KEGG / Reactome (clusterProfiler), or g:Profiler ORA; `genemap_<comparison>.tsv` maps the proteins to the gene symbols the term tables name them by, with their fold changes |
| `annotate` | de | Localization & complexes. Compartments: GO cellular component from the OrgDb (`annotate.r`, all or experimental evidence), rolled up to 17 main compartments, with Fisher tests of each up / down list against the measured proteins. Complexes: Complex Portal (downloaded once per species into `~/.cache/proteomeio/complexportal/`, refreshed after 90 days, or a local file), each complex's subunits with their fold changes and Fisher tests for more subunits up / down than expected |
| `string_network` *(not in the default workflow)* | de | STRING web API (string-db.org): the up / down proteins of each comparison (at most `max_proteins`) mapped to STRING and their interactions at a minimum score (functional or physical network). Sends accessions to string-db.org; needs internet on the node |
| `set_enrich` | psets | ORA of protein sets (optionally per run / condition / batch / source) against a background set |
| `cluster_profiles` | de, quant | k-means / hierarchical clusters of condition-mean profiles |
| `rna_load` | quant, qcmat | RNA table (counts / TPM / log): samples table with conditions and matched protein runs; protein groups mapped to genes (report `Genes`) |
| `rna_corr` | rna, quant | protein vs RNA: mean abundance, condition fold changes (vs the other shared conditions), PC loadings alignment, per-gene correlation and sample matching over matched samples |
| `rna_de` | rna (de, enrich) | limma voom / trend with the protein DE's comparisons; the Enrichment step's analysis on the RNA genes |
| `turnover_fit`, `growth_rate`, `turnover_rates` *(multiplexed)* | quant, runs | fraction new and turnover fits; growth rate; synthesis / degradation |

Plot steps (`plot_ids`, `plot_quantities`, `plot_pg_counts`, `plot_pg_hist`,
`plot_id_depth`, `plot_missingness`, `plot_missing_vs_intensity`, `plot_cv`,
`plot_rank_abundance`, `plot_sample_corr`, `plot_runs_per_protein`, `plot_id_overlap`,
`plot_quant_qc`, `plot_pca`, `plot_mds`, `plot_volcano`, `plot_pval_hist`,
`plot_ma`, `plot_se_trend`, `plot_de_overlap`, `plot_de_heatmap`,
`plot_enrich_dot`, `plot_compartments`, `plot_complexes`, `plot_string`,
`plot_rna_de_overlap`, `plot_rna_go_overlap`) draw from the node they hang off: a PCA under the
quantification shows the uncorrected matrix, under the correction the
corrected one.

`plot_id_overlap` (default under the feature cut) shows the protein groups and
precursors shared between runs and between conditions (a condition's set: the
union of its runs), before the QC cuts (every run) and after them (kept runs,
proteins kept by the feature cut). Cell (row, column) is the fraction of the
column's identifications also identified in the row, so a shallow run's set
sits mostly inside a deep run's but not the reverse. `overlap_conditions.csv`
has the condition numbers (level, stage, row, column, shared, fraction, n_row,
n_column). Per run, `overlap_runs_summary.csv` gives its identifications and
the median fraction of them found in the other runs (all, same condition,
other conditions) and of theirs it finds. The full run x run matrices of
shared counts (diagonal: each run's count) are in
`overlap_runs_<level>_<stage>.parquet`. Up to 150 runs there is also the
per-pair `overlap_runs.csv` and the heatmaps label every run. Above 150 runs the
pair table is left out, since it has 4·n² rows, and the heatmaps show
condition strips and a dark strip for dropped runs instead of labels. The step
reads the report once per level and handles 1000 runs (33M report rows) in
about 15 s. `processing.id_incidence` / `overlap_from_incidence` (or
`id_overlap` in one call) compute the numbers.

**Selectable plots (hit maps).** Plots that draw one mark per run or protein
group save a `<plot>.hits.json` next to the PNG (its manifest entry names it
under `hits`): where each run (named as in the samples table; multiplexed: the
MS run, labelled with the channel sample) or protein group sits, in pixels of
the PNG. Points are listed one by one; heatmaps and bar / box charts as a box
with their row and column ids. Axes that open a table are listed too. The
autodiann UI lays a layer over the image from it, so runs and proteins can be
picked from plots. Tagged: `plot_ids`, `plot_quantities`, `plot_pg_counts`,
`plot_id_depth`, `plot_missingness`, `plot_missing_vs_intensity`,
`plot_rank_abundance`, `plot_sample_corr`, the run heatmaps of
`plot_id_overlap`, `plot_pca`, `plot_mds`, `plot_volcano`, `plot_ma`,
`plot_se_trend`, `plot_de_heatmap`, and the plots of `outlier_qc` and
`feature_cut`. Plotting code tags what it draws with `proteomeio.hits`
(`tag_points`, `points` for an invisible tagged scatter, `tag_grid`,
`tag_bands`, `tag_axis`). The tags are plain attributes and do nothing
outside `stages._save_fig`. Tables of runs or proteins record their id column
(`item` in the manifest), so their rows can be selected too.

`plot_pca` also writes `pca_loadings.csv` (each protein's weight in PC0–PC2) and
`plot_mds` writes `mds_loadings.csv`. MDS has no loadings, so that table holds
each protein's correlation across samples with each dimension. Their axes are
tagged to open these tables.

**Manual feature cuts.** The Feature cut step takes `drop_proteins`, which are
always left out, and `only_proteins`, a hand-picked set that replaces the
automatic cut. `drop_proteins` still applies to the hand-picked set.
`feature_cut_mode: none` applies only these lists. `proteins.csv` gives each
protein's `reason`: automatic cut, dropped by hand, or not in the chosen set.
Like the automatic cut, these lists decide what later steps show and test for
enrichment. Quantification and the DE fit still use every QC-passed protein.
To take proteins out of the data itself (contaminants the FASTA does not tag,
proteins that should not be there), use **Manual protein removal**
(`protein_select`), which comes right after contaminant removal. It has
`drop_proteins`, `only_proteins` and `match`. With `group`, ids are whole
`Protein.Group` ids. With `member`, any accession in a group matches. Every
precursor of the removed groups leaves the report, so later steps run without
them, including run counts, normalisation, quantification and the DE fit.

### Several reports, protein sets and organisms

**Several reports.** The Read report step takes further reports (`more_reports`,
one per line: a path or `label = path`; labels default to the report's folder
name). `combine: merge` is for the same raw files searched separately (e.g. one
FASTA per organism): runs are matched by name and their identifications pooled.
A protein group found by more than one search is renamed `label:accession` per
search, and a precursor found by more than one search is kept once per search
(its id prefixed `label:`), with `Shared.Sources` naming the searches that found
it in that run and `Precursor.Original` its id. Each search was normalised by
DIA-NN on its own, so use the Normalisation step (the UI turns it on).
`combine: distinct` keeps every run, named `label/run`. Either way every row has
`Source`, and the runs tables have a `source` column (the samples table can
set batch or condition from it).

**Protein sets** (`protein_sets`) label protein groups without removing them.
Every group gets its organism (the UniProt species codes of its entry names,
e.g. `ALBU_HUMAN` → HUMAN, joined by `+` for mixed groups; else its source),
source, identified peptides / precursors / runs, and contaminant and shared
flags. With `auto_sets` there is one set per organism and per source. Further
sets are `name = rule` lines: `organism:X`, `source:X`, `contains:text`,
`regex:pattern`, `ids:A,B`, `contaminant`, `shared`, `peptides<=1` (also
`precursors`, `runs`; `<= >= < > =`) and `set:name`, combined with `&`, `|`,
`not` and brackets.
`compare` lines (`dros vs human`) classify each group of the first set by its
precursors matching those of the second set's groups (m/z ± ppm and RT.Start /
RT.Stop ± tolerance, or the same precursor; within a run or across runs): clean
(none), mixed (some), degen (all), contaminant. This gives the sets
`dros.clean`, `dros.mixed`, ..., the columns `dros vs human`,
`... matched` and `... partner` (the group sharing most precursors), and later
rules can use the new sets.

Sets are used by: Manual protein removal and the feature cut (`keep_sets`,
`drop_sets`, e.g. one organism per branch for its own quantification and DE),
`set_enrich`, Shared identifications (`only_sets`, `group_by` condition / batch /
source / subject, `match` by accession) and the plots `plot_set_counts`
(groups or peptides per run stacked by category or set, single-peptide groups
hatched, blocks by batch / condition / source), `plot_set_heatmap`
(PG.MaxLFQ of sets across runs or groups, and a wide table with precursors per
column and categories), `plot_set_summary` (geometric mean precursors per group
by category) and `plot_set_enrich` (overlap of significant terms between lists,
top terms). Selections in plots can be saved as a set from the UI.

### RNA alongside the proteins

Add **RNA table** at the end of a branch (below Enrichment); the UI chains
**RNA-protein comparison** and **RNA differential expression** below it, with
the two overlap plots. The table is genes x samples (CSV / TSV, optionally
gzipped), rows named by a symbol column (`gene_name`, `symbol`, ...) or the
first column; Ensembl-only tables are refused (add a symbol column). Genes are
joined to protein groups by symbol, ignoring case; per gene the most
abundant protein group is used.

The RNA samples table (UI: *Load samples from the table*) sets, per sample
column, whether it is used, its **condition** and its **matched protein run**.
The two are independent:

- *Condition level* — name RNA conditions as the protein conditions (below a
  channel split: the condition without the channel). Shared conditions give
  the fold-change comparison (each condition's mean minus the mean of the other
  shared conditions' means), and RNA DE uses the protein DE's comparisons
  (those using a condition the RNA lacks are left out), so DE genes and
  enriched terms can be compared per comparison.
- *Sample level* — with at least 3 RNA samples matched to protein runs:
  per-gene correlation across the matched samples (against shuffled pairings)
  and a sample x sample correlation heatmap that shows mislabelled pairs.

Mean abundance and the PC alignment (loading correlations and principal
angles between the top-k PC subspaces of each modality, on the same genes,
against shuffled genes) need neither.

Steps, parameters, types, defaults and help are defined once, in
`options.py` (standard library only): `python process.py describe` prints them
as JSON with the default workflows (the autodiann UI builds its page from
this). The config lives in `OUT/analysis.json`:

```json
{"version": 2,
 "nodes": {"n1": {"step": "read", "parent": null, "params": {"report": "/x/report.parquet"}},
           "n2": {"step": "precursor_filter", "parent": "n1", "params": {}},
           "n7": {"step": "run_cut", "parent": "n6", "params": {"run_cut": "gmm"}, "skip": false},
           "p1": {"step": "plot_pca", "parent": "n12", "params": {}}},
 "order": ["n1", "n2", "...", "p1"],
 "ui": {"hidden": []}}
```

Missing parameters take their defaults. Version-1 configs (one parameter set
per stage, outputs in `stages/<id>/`) convert with `python options.py migrate
OUT`; their old outputs are not reused (`python options.py gc OUT --legacy`
deletes them).

```bash
python process.py run OUT                   # every node that is not current
python process.py run OUT --through n12     # what is not current up to node n12
python process.py run OUT --nodes n7,n9     # n7 and n9 (even if current, with their plots)
python process.py run OUT --stages run_cut  # every node of a step
python process.py status OUT                # state of every node (JSON)
python process.py check OUT                 # validate OUT/analysis.json
python options.py gc OUT                    # delete outputs no node refers to
```

From Python: `pio.run_stages(OUT, nodes=['n7'])`, `pio.options.status(OUT)`,
`pio.options.fork(config, 'n7', params={'run_cut': 'gmm'})` (a branch beside
n7 with everything below it), `pio.options.remove(config, node)`,
`pio.load_results(OUT)` (the `run_pipeline` result dict from the main line of
finished nodes), `pio.build_config(report, ...)` (the default workflow from
`run_pipeline`-style arguments).

When a step's computation changes, bump its `code` number in `options.py`
so outputs written by older code show as stale. Tests:
`python -m unittest discover -s proteomeio/tests` from the folder holding
`proteomeio` (the R calls are replaced by stand-ins).

---

## Command-line interface

`process.py` is directly executable. The form below configures the default
workflow from flags (written to `OUT/analysis.json`) and runs every node that
is not current; see "Analysis as a tree of steps" for `run` / `status` /
`check` / `describe`.

```bash
# All pairwise comparisons (no --reference-condition needed)
python /path/to/proteomeio/process.py report.parquet ./out \
    --condition DMSO=DMSO \
    --condition AGX51withVITE=Combo \
    --condition AGX51=AGX51 \
    --condition VITE=VITE \
    --organism hsapiens

# Single reference
python process.py report.parquet ./out \
    --condition Old=Old --condition Young=Young \
    --reference-condition Young \
    --batch ms25dec31b=B1 --batch ms25nov04b=B2 \
    --organism mmusculus \
    --no-go-analysis

# External metadata CSV (for complex batch/condition logic)
python process.py report.parquet ./out \
    --metadata-csv run_metadata.csv \
    --organism mmusculus

# Each condition vs mean of all others
python process.py report.parquet ./out \
    --condition ctrl=ctrl --condition trtA=trtA --condition trtB=trtB \
    --dea-vs-mean \
    --organism hsapiens

# Custom feature cut (drop proteins missing in >20 runs)
python process.py report.parquet ./out \
    --condition ctrl=ctrl --condition trt=trt \
    --feature-cut 20 \
    --no-missingness-covariate
```

### All CLI options

| Flag | Default | Description |
|---|---|---|
| `--metadata-csv PATH` | *(none)* | CSV with columns `run,batch,condition` (+ optional numeric `time` for SILAC turnover); supersedes `--batch`/`--condition`. |
| `--batch SUBSTR=LABEL` | *(none)* | Batch substring mapping; repeat for each batch. Omit for single-batch mode. |
| `--condition SUBSTR=LABEL` | *(none)* | Condition substring mapping; repeat for each condition. |
| `--reference-condition` | *(none)* | Limit DEA to comparisons against this condition. Omit for all pairwise. |
| `--dea-vs-mean` | `False` | Compare each condition to mean of all others instead of pairwise. |
| `--contam-keywords KW …` | DIA-NN defaults | Run-name keywords to exclude as blanks/washes. |
| `--contam-tag TAG` | `auto` | `Protein.Group` substring identifying contaminants. `auto` detects `Cont_` (0602_Universal_Contaminants.fasta) or `cRAP` (older camprotR database); pass an explicit tag to force one. |
| `--rna-path` | *(none)* | Path to genes×samples RNA CSV for protein–RNA correlation. |
| `--no-remove-contaminants` | remove=True | Disable cRAP contaminant removal. |
| `--feature-cut true\|false\|N` | `true` | Feature filtering: smooth-min, none, or max-missing-runs threshold. |
| `--no-go-analysis` | go=True | Skip GO enrichment. |
| `--go-method` | `clusterprofiler-universe` | `clusterprofiler-universe` or `gseapy`. |
| `--organism` | `hsapiens` | `hsapiens`, `mmusculus`, `rnorvegicus`, `drerio`, `dmelanogaster`, `celegans`. |
| `--go-ontology` | `BP` | `BP`, `CC`, `MF`, or `ALL`. |
| `--no-missingness-covariate` | covariate=True | Remove global missingness term from the DEA design. |
| `--min-proteins-per-run` | `2000` | Minimum proteins per run; runs below this are dropped. |
| `--run-cut none\|smooth-min\|gmm\|manual` | `none` | Data-driven cut on identified peptides per run (after `--min-proteins-per-run`); see "Run cut" under step 3. |
| `--pval-thresh` | `0.01` | P-value cutoff for DEA significance and GO gene selection. |
| `--fc-min` / `--fc-max` | `1.0` / `6.0` | \|log2FC\| window for selecting DE proteins for GO input. |
| `--recompute` | `False` | Rerun every stage even if its outputs are current. |
| `--set STAGE.KEY=VALUE` | — | Any stage parameter, e.g. `--set qc.run_cut_by=condition`, `--set qc.force_drop="r1 r2"`, `--set enabled.go=false`. Repeatable. |
| `--channels`, `--sum-channels`, `--normalize-channel`, `--channel-qvalue`, `--channel-contrasts`, `--turnover-new/--turnover-old` | — | Multiplexed reports only; see "Multiplexed / pulsed SILAC reports". |

`--no-normalize`, `--no-impute`, `--impute-method`, and `--normalization-method`
have been removed: limpa's `dpc`/`dpcQuant` consume DIA-NN's already
between-run-normalized `Precursor.Normalised` values directly and produce a
complete (imputation-free) protein matrix, so there's no separate
normalize/impute step to toggle in the current pipeline.

---

## Multiplexed / pulsed SILAC reports

Reports from autodiann with `MULTIPLEX=true` (DIA-NN `--channels`) have one
row per precursor **per channel**, with the channel name in `Channel` (L / M /
H) and a channel-level `Channel.Q.Value`. `run_pipeline` detects this
automatically (two or more non-empty `Channel` values); label-free reports,
whose `Channel` is empty, go through the unchanged pipeline above.

```python
results = pio.run_pipeline(
    'final/report.parquet', './out',
    run_metadata=pd.read_csv('runs.csv'),   # run,batch,condition[,time]
    sum_channels=['M', 'H'],                # total protein = M + H (optional)
    normalize_channel=None,                 # e.g. 'L' for a spike-in standard
    turnover={'new': 'H', 'old': 'M'},      # needs a numeric `time` per run
    reference_condition='ctrl',
)
results['channels']   # per-channel analysis (same keys as label-free + 'samples')
results['total']      # summed-channel analysis (same keys as label-free) or None
results['turnover']   # fraction_new / fraction_new_se / fits / comparisons, or None
results['channel_info']
```

```bash
python process.py report.parquet ./out --metadata-csv runs.csv \
    --sum-channels M,H --turnover-new H --turnover-old M \
    --reference-condition ctrl
```

**Per channel (`stages/*/channels/`).** Each (MS run, channel) is a sample: `Run`
becomes `"{run}#{channel}"` (original kept in `MS.Run`) and the channel is an
extra condition axis, `Condition = "{condition}_{channel}"`. Rows failing
`Channel.Q.Value <= channel_qval` (default 0.01) are dropped. All channels are
quantified in **one** limpa fit, and DE is one joint `dpcDE` fit with the MS
run as a blocking factor (channels of a run are paired), from which the
`channel_contrasts` are estimated:

| Kind | Key | Meaning |
|---|---|---|
| `within` | `trt_vs_ctrl__H` | condition contrast within one channel |
| `interaction` | `trt_vs_ctrl__H_over_M` | change of log(H/M) between conditions — the single-pulse "did turnover change" test |
| `between` | `H_vs_M__ctrl` | channel contrast within a condition |

Condition pairs follow the label-free scheme (`reference_condition`,
all pairs, or `dea_vs_mean`). Channel pairs follow the order of `channels`
(later over earlier; default L, M, H). Batch indicators, the missingness
covariate and `extra_covariates` are per MS run and shared by its channels,
so batch correction works as for label-free data. Run filtering
(`min_proteins_per_run`), the feature cut and the missingness covariate are
judged per **MS run** (protein seen in any channel), so a channel that is
sparse by design — heavy early in a pulse — doesn't drop runs or proteins or
get regressed out.

If pulse time varies within a condition, the per-channel DE pools time
points (a warning is printed); put time into the condition labels
(`ctrl_t24`, ...) to compare like with like. Turnover fitting uses `time`
separately.

**Total protein (`stages/*/total/`).** `sum_channels` adds the unlogged
intensities of those channels per (run, precursor) — a channel missing for
that precursor counts as 0, and `Channel.Q.Value` is not applied, so low
early-pulse H contributes ~0 instead of dropping the precursor — and the
result is analysed exactly like a label-free report. `PG.MaxLFQ` (QC only) is
summed per protein group the same way.

**Normalisation.** By default DIA-NN's `Precursor.Normalised` is used as-is
(autodiann's `--channel-run-norm` for pulsed SILAC keeps channel ratios within
a run). `normalize_channel='L'` instead normalises on that channel alone
(e.g. a spike-in standard): quantities are rebuilt from un-normalised
`Precursor.Quantity`, and each run is shifted by the median offset of its
reference-channel precursors, applied to all channels of the run. The shifts
are written to `stages/load/channel_normalization_shifts.csv`. The reference channel
is still quantified but left out of DE contrasts.

**Turnover (`stages/turnover/`).** With `turnover={'new': 'H', 'old': 'M'}` and a
numeric `time` per run (`run_metadata` / `--metadata-csv` column):

- `fraction_new` = new / (new + old) per MS run and protein, from the
  per-channel limpa quantities: `r = log H - log M`,
  `f = 1 / (1 + e^-r)`, `SE_f = f(1-f) * sqrt(se_H^2 + se_M^2)`. Shifts common
  to both channels (batch, loading) cancel. **Measured values only by
  default:** a run contributes a fraction for a protein only when that protein
  was observed (passing `Channel.Q.Value`) in both the new and old channels
  of the run — limpa's matrix is complete, and a fraction from imputed
  channels (≈0.5 when both are imputed) is not a measurement.
  `turnover={'use_imputed': True, ...}` / `--turnover-use-imputed` restores
  the imputed behaviour.
- `fit_turnover` fits `f(t) = 1 - exp(-k t)` per protein and condition
  (weighted NLS, `k >= 0`) → `k`, `k_se`, `half_life = ln2 / k`. `k` is the
  apparent rate and includes dilution by growth (`k_deg = k - k_growth`).
  A single pulse time is enough (the curve passes through the origin): then
  `k = -ln(1 - f̄) / t` with `f̄` the inverse-variance weighted mean over
  runs. Needs `min_points` (default 3) runs with a measured fraction per
  protein and condition; `min_times` (default 1) sets the number of distinct
  pulse times required.
- `compare_turnover` z-tests `k` between conditions (BH-adjusted), against
  `reference_condition` if given, otherwise all pairs.
- **Synthesis / degradation (steady state)**, with
  `turnover={..., 'doubling_time': T}` (or `'growth_rate': mu`; either may
  be a dict per condition) / `--doubling-time T`: `turnover_rates` gives
  degradation `k_deg = k - ln2/T` (`deg_half_life = ln2/k_deg`) and synthesis
  `k_syn = k * P`, `P` the protein's new+old abundance (weighted mean of
  `log P` over the condition's runs, measured values only). `k_syn` is in
  quantification units per unit time: comparable between conditions as far
  as run normalisation allows (use `normalize_channel` with a spike-in), and
  between proteins only as far as intensity tracks copy number.
  `compare_rates` z-tests `k_deg` differences and `log k_syn` ratios
  between conditions (BH-adjusted). `k_deg <= 0` (turnover no faster than
  dilution) is kept, half-life NaN.
- **Growth rate from the data**: `'doubling_time': 'estimate'` (pooled over
  conditions) or `'estimate_by_condition'` / `--doubling-time estimate`.
  `estimate_growth_rate` fits the lower edge of the `k` distribution — at
  steady state `k = mu + k_deg` with `k_deg >= 0`, so stable proteins pile up
  at `k = mu` — by maximum likelihood: `k_i = mu + d_i + e_i`, `d_i = 0` for
  a stable fraction and exponential otherwise, `e_i ~ N(0, k_se_i^2 + tau^2)`,
  plus a small uniform outlier term; bootstrap CI over proteins. Any bias
  common to all `k` (e.g. a label-incorporation lag) moves `mu` with it, so
  `k_deg = k - mu` stays self-consistent; it assumes some proteins are
  effectively stable. Writes `growth_rate_estimate.tsv`, `growth_rate_fit.png`.

Outputs: `fraction_new.csv`, `fraction_new_se.csv`, `turnover_fits.tsv`,
`turnover_{a}_vs_{b}.tsv`, `turnover_k_{a}_vs_{b}.png`, `turnover_curves.png`;
with a doubling time also `turnover_rates.tsv`, `rates_{a}_vs_{b}.tsv`,
`synthesis_degradation.png` (and `growth_rate_estimate.tsv`,
`growth_rate_fit.png` when estimated).

| Parameter / flag | Default | Description |
|---|---|---|
| `channels` / `--channels L,M,H` | all | Channels to analyse, in contrast order |
| `sum_channels` / `--sum-channels M,H` | none | Channels summed into the total-protein analysis |
| `normalize_channel` / `--normalize-channel CH` | none | Spike-in channel used alone for run normalisation |
| `channel_qval` / `--channel-qvalue` | `0.01` | `Channel.Q.Value` cutoff (per-channel analysis only) |
| `channel_contrasts` / `--channel-contrasts` | `within,interaction,between` | Per-channel contrast kinds |
| `turnover` / `--turnover-new H --turnover-old M` | none | Fraction-new and turnover fitting |
| `turnover['use_imputed']` / `--turnover-use-imputed` | `False` | Include limpa-imputed values in fraction new |
| `turnover['doubling_time']` / `--doubling-time T` | none | Steady-state synthesis and degradation rates; `'estimate'` infers it from the `k` distribution |

The channel-agnostic precursor key for summing is `Precursor.Id`;
`sum_channels_report` raises if no precursor appears in more than one channel
of a run (i.e. if the id turned out to be channel-specific).

---

## Pipeline steps

`run_pipeline` executes these steps in order:

### 1. Load and clean

```python
diann_report = pio.fromreport(report_path, contamkw=['Buffer', 'Chromacare', 'HeLa'])
clean = pio.cleanreport(diann_report)
clean = pio.remove_contam_precursors(clean)   # toggle: remove_contaminants
```

`fromreport` reads `.parquet` or `.tsv`, excludes runs whose names match
`contamkw`. `cleanreport` applies lib-PG and precursor Q-value filters and
log-transforms quantity columns. `remove_contam_precursors` removes protein
groups that share precursor features with contaminant entries.

**Contaminant tag must match the search database.** `remove_contam_precursors`
identifies contaminants by substring match on `Protein.Group`, and the prefix
depends on which contaminant FASTA the search used: **`Cont_`** for the current
`0602_Universal_Contaminants.fasta`, `cRAP` for the older camprotR database. A
tag that matches nothing is otherwise a silent no-op — DIA-NN's
`--cont-quant-exclude` still protects its own normalisation, but contaminant
protein groups and contaminant-sharing groups would stay in the matrix, the DE
tests and the GO input.

`run_pipeline` therefore takes `contam_tag`, defaulting to `'auto'`: it detects
which prefix is present in the report (`Cont_`, then `cRAP`), prints the tag it
chose and the protein-group count before/after removal, and **skips the step
with a warning instead of running a no-op** when no tag matches. Pass an
explicit tag to force one:

```python
results = pio.run_pipeline(..., contam_tag='Cont_')   # or 'auto' (default)
```

```bash
python process.py report.parquet ./out --contam-tag Cont_
```

Calling the underlying function directly (notebook flow) still requires the
tag explicitly, since its own default is unchanged:

```python
clean = pio.remove_contam_precursors(clean, contam_tag='Cont_')
```

### 2. Metadata assignment

**Substring matching** (simple datasets): batch and condition labels are assigned
by matching substrings against run names. Longer substrings are tried first to
handle overlaps (e.g. `'AGX51withVITE'` is matched before `'AGX51'`).

```python
results = pio.run_pipeline(
    ...,
    batch_substrings={'BR1': 'BR1', 'BR2': 'BR2'},
    condition_substrings={'TE': 'TE_iBlastoids', 'EPI': 'EPI_iBlastoids'},
)
```

`batch_substrings=None` assigns all runs to a single `'all'` batch (no batch
correction term in the limma model).

**Explicit mapping** (complex datasets): pass a prebuilt dict or DataFrame
directly via `run_metadata`. This bypasses substring matching and supports
arbitrary logic — batch-conditional rules, external lookup files, etc.

```python
# Build mapping with custom logic (e.g. batch-conditional condition assignment)
run_meta = {}
for run in clean['Run'].unique():
    batch = get_batch_from_csv(run)
    condition = getcond(batch, run)           # dataset-specific function
    run_meta[run] = {'batch': batch, 'condition': condition}

results = pio.run_pipeline(
    report_path, output_dir,
    run_metadata=run_meta,
    condition_substrings=None,   # ignored when run_metadata is provided
)
```

DataFrame form (e.g. loaded from CSV with columns `run,batch,condition`):

```python
meta_df = pd.read_csv('run_metadata.csv')
results = pio.run_pipeline(..., run_metadata=meta_df)
```

### 3. QC matrix and feature selection

```python
fullprotdf, pcadf = pio.build_pcadf(clean, min_runs=0)
fullprotdf, clean, counts = pio.filter_runs(fullprotdf, clean, min_proteins=2000)
```

`build_pcadf` pivots the long-form report into a **Run × Protein** matrix
(`pcadf`, `PG.MaxLFQ`-based, real NaNs for missing values). `filter_runs`
drops runs with fewer than `min_proteins` quantified protein groups. This
`pcadf` is *not* the matrix used for quantification or DEA — it exists purely
to drive QC plots, run filtering, and feature-cut protein selection:

```python
proteins_to_keep = pio.feature_cut_smooth_min(pcadf)
```

Selects features whose NaN count is at or below the point where the smoothed
maximum-variance curve reaches its minimum — a natural separation between
well-detected and sporadically detected proteins. A simpler count threshold
can be used instead (`feature_cut=20` → drop proteins missing in >20 runs).

**Run cut (optional, `run_cut=`).** After the protein filter, low-identification
runs can be dropped by a cut on identified peptides (or protein groups,
`qc.run_cut_metric`) per run (`run_id_counts`: unique `Stripped.Sequence` at
`Q.Value`/`PG.Q.Value` ≤ `load.id_qval`; multiplexed reports count per MS run
and keep or drop all its channels), over all runs or within each condition or
batch (`qc.run_cut_by`):

- `'smooth-min'` (`run_cut_smooth_min`) — Gaussian-KDE density of the counts;
  cut at the density minimum between the lowest mode and the next mode up.
  No cut when the smoothed density is unimodal.
- `'gmm'` (`run_cut_gmm`) — two-component Gaussian mixture; cut where the
  lower component's weighted density stops exceeding the upper's (between the
  two means). No cut unless BIC prefers two components over one.

- `'manual'` — drop runs below `qc.run_cut_threshold`.

`qc.force_keep` / `qc.force_drop` override every run filter. Diagnostics:
`stages/qc/run_cut_<method>.png`; every run's decision and reason is in
`stages/qc/runs.csv`. Duplicate runs (identical precursors and quantities,
flagged by `load`) are dropped unless `qc.drop_duplicates` is false.

### 4. Quantification — limpa (`dpc` / `dpcQuant`, no separate imputation step)

`run_pipeline` quantifies via `run_limpa_pipeline`, a single R subprocess that
runs limpa's `readDIANN` → `dpc` (fits a per-run detection probability curve)
→ `dpcQuant` (protein-level quantities + standard errors) → `dpcImpute`
(precursor-level, for manual use) once per pipeline run, on every QC-passed
protein (not just the feature-cut subset, so limpa's empirical Bayes variance
shrinkage sees the full protein set):

```python
result = pio.run_limpa_pipeline(
    report_path,               # natural-scale (unlogged) precursor-level report
    output_dir,
    contrast_groups=[...],     # see step 5 — DEA designs, fit in the same call
    rscript='/usr/local/bin/Rscript',
)
# result['protein_quant'], result['protein_se']   — Run × Protein, natural log, complete (no NaNs)
# result['protein_genes']                          — NPeptides, PropObs per protein
# result['peptide_quant'], result['peptide_se']    — precursor-level, from dpcImpute
# result['dea']                                     — dict[group_name → DE DataFrame]
```

Unlike `iterative_impute`/`knn_impute` (deprecated — see "R scripts" below),
`dpcQuant` produces a complete matrix directly from precursor data by
modeling missingness probabilistically, with no separate impute step and a
genuine per-cell standard error rather than an imputed-value placeholder.

Because DIA-NN's own `Precursor.Normalised` column (limpa's default input) is
already between-run normalized, there's no separate MaxLFQ/median
normalization step before quantification either.

### 5. Differential abundance — limpa (`dpcDE`, precision-weighted)

`run_pipeline` builds one design matrix per reference-condition group
(condition indicators + batch indicators + optional global-missingness
covariate, indexed by raw DIA-NN `Run` name) and fits it with `dpcDE`, which
internally calls `voomaLmFitWithImputation` to turn `dpcQuant`'s per-cell
standard errors into precision weights before fitting — this is how
quantification uncertainty propagates into the DE statistics.

**All pairwise (default, `reference_condition=None`):** one `dpcDE` fit per
reference condition, covering every unique unordered pair.

```python
results = pio.run_pipeline(
    ...,
    condition_substrings={'ctrl': 'ctrl', 'trtA': 'trtA', 'trtB': 'trtB'},
    # reference_condition omitted → computes ctrl_vs_trtA, ctrl_vs_trtB, trtA_vs_trtB
)
```

**Single reference:** limits comparisons to one reference level.

```python
results = pio.run_pipeline(..., reference_condition='ctrl')
# dea keys: 'trtA_vs_ctrl', 'trtB_vs_ctrl'
```

**Each vs mean (`dea_vs_mean=True`):**

```python
results = pio.run_pipeline(..., dea_vs_mean=True)
# dea keys: 'ctrl_vs_others', 'trtA_vs_others', 'trtB_vs_others'
```

Result keys follow the pattern `'{focal}_vs_{ref}'` (pairwise) or
`'{focal}_vs_others'` (vs-mean). Each value is a DataFrame indexed by protein
group with columns `Coef.cond`, `P.value.cond`, `adj.P.Val.cond`, `SE.cond`
(the DE-level standard error, propagated from limpa's quantification SEs),
plus `Coef.*` columns for each batch/covariate in the model.

### 6. Batch and missingness correction (residuals, with SE propagation)

Using the same DE result, `run_pipeline` subtracts `covariate × coefficient`
element-wise for each term (unchanged from the pre-limpa pipeline) and, new
in the limpa flow, inflates the corrected matrix's standard errors to reflect
the correction coefficient's own uncertainty:

```python
corrected = pio.limma_covariate_correct(
    quant, dea_full, run_miss, coef_col='Coef.global_missingness'
)
corrected_se = pio.propagate_batch_correction_se(
    quant_se, dea_full['SE.global_missingness'], run_miss
)
# Repeat per batch column with Coef.<batch> / SE.<batch>
```

`limma_batch_correct` (legacy, pairwise path) subtracts per-batch offsets using
dedicated batch columns from the deprecated `run_limma` / `run_limma_with_cov`
output — not used by `run_pipeline`.

### PCA and SE-weighted MDS

`run_pipeline` plots two views of the quantified matrix, before and after
correction: ordinary PCA (`plot_pca_3d`, unweighted — every protein
contributes to the covariance structure regardless of how confidently it
was quantified) and an SE-weighted MDS (`plot_mds_se`) that uses limpa's own
`plotMDSUsingSEs` routine:

```python
coords = pio.run_limpa_mds(quant_fc, quant_se_fc, 'mds_uncorrected.csv', rscript='/usr/local/bin/Rscript')
fig = pio.plot_mds_se(coords, batches, conditions, run_labels=run_labels)
```

Distances on the MDS plot approximate the "leading z-statistic" between
samples: for each pair of runs, limpa computes a per-protein z-statistic
`(E_i - E_j) / sqrt(SE_i**2 + SE_j**2)`, RMS-averages the top (default 500)
largest-magnitude ones, and uses that as the pairwise distance. A
poorly-quantified protein (large SE) contributes a small z-statistic and is
naturally excluded from the "leading" set — the same uncertainty-propagation
idea as `dpcDE`'s precision weighting, applied to a QC/ordination plot.
`run_limpa_mds` only extracts the 2-D coordinates and variance-explained
from `plotMDSUsingSEs(..., plot=FALSE)` (a small standalone `limpa_mds.r`
script); the actual plot is redrawn in Python (`plot_mds_se`) so it uses the
same batch/condition coloring conventions as `plot_pca_3d`. Requires at
least 3 runs; skipped otherwise.

### 7. GO enrichment

```python
# clusterProfiler with detected proteome as universe (default)
up, down = pio.go_enrichment_clusterprofiler(
    limma_df,
    conditions_col='Coef.cond',
    pval_col='P.value.cond',
    fc_range=(1.0, 6.0),
    pval_thresh=0.01,
    orgdb='org.Hs.eg.db',
    ont='BP',
    universe=list(pcadf.columns),
)

# gseapy / g:Profiler alternative
up, down = pio.go_enrichment(
    limma_df,
    conditions_col='Coef.cond',
    pval_col='P.value.cond',
    organism='hsapiens',
)
```

Both return `(enrich_up, enrich_down)` DataFrames of enriched GO terms for
proteins above and below the FC window respectively.

---

## Outputs from `run_pipeline`

```
{output_dir}/
  analysis.json                    — the analysis config
  stages/run.json                  — the last run: plan, per-stage state, errors
  stages/<id>/stage.json           — key, parameters, upstream keys, summary, manifest
  stages/load/
    runs.csv                       — per run: identifications, n_quantified, duplicate_of
    <branch>/clean.parquet         — cleaned report;  <branch>/id_counts.csv
  stages/qc/
    runs.csv                       — per run: metadata, kept, reason
    run_cut_{method}.png           — run-cut fit and cutoff (per group)
    <branch>/pcadf_qc.parquet      — QC matrix (PG.MaxLFQ, real NaNs);  samples.csv
    <branch>/qc_quantities.png, qc_pg_counts_bar.png, qc_pg_hist.png
  stages/features/<branch>/
    proteins.csv                   — n_missing, kept
    runs_per_protein.png, feature_cut_smoothed_variance.png, qc_quantities_filtered.png
  stages/quant/<branch>/
    quant.parquet, quant_se.parquet — limpa protein matrix (natural log) and SEs, all proteins
    peptide_quant.parquet, peptide_se.parquet, protein_genes.csv
    limpa/y_protein.rds            — the EList DE runs on
    quantification_qc.png
  stages/dea/<branch>/
    dea_{key}.tsv                  — one per comparison, all proteins
    corrected.parquet, corrected_se.parquet, contrasts.json
  stages/explore/<branch>/
    pca_quantified_{uncorrected,corrected}.png, mds_quantified_{...}.png/.csv
    id_depth_box.png, id_depth_violin.png, id_depth_by_run.csv
    volcano_{key}.png
  stages/go/<branch>/go_{key}_{up,down}.tsv
  stages/rna/<branch>/rna_protein_correlation.png
  stages/turnover/                 — fraction_new.csv, turnover_fits.tsv, rates, plots
```

The feature cut is applied when results are read (`load_results`) and by
`explore` / `go` / `rna` / `turnover`; `quant` and `dea` keep every protein.

---

## Module reference

### `processing`

| Function | Description |
|---|---|
| `fromreport(report, contamkw, dropcontam)` | Load DIA-NN `.parquet` or `.tsv`; exclude blank/wash runs |
| `cleanreport(df, lib_pg_qval, qval, quan_cols)` | Q-value filter + log-transform |
| `remove_contam_precursors(clean, contam_tag)` | Remove contaminant-overlapping protein groups. `contam_tag` must match the search database's accession prefix (`Cont_` for `0602_Universal_Contaminants.fasta`; default `cRAP`) |
| `assign_metadata(df, run_meta)` | Add Batch / Condition / Batch_Condition columns; accepts dict or DataFrame |
| `build_pcadf(clean, min_runs, quan_col)` | Pivot long-form report → Run × Protein matrix |
| `filter_runs(fullprotdf, clean, min_proteins)` | Drop under-covered runs |
| `split_by_group(pcadf, clean, batches, conditions)` | Stratify matrices by batch / condition |
| `harmony_correct(pcadf, batch_key, n_comps)` | Harmony PCA-space batch correction |
| `feature_cut_smooth_min(pcadf, cutoff, plot)` | Smooth-min NaN-count feature filter |
| `run_id_counts(clean)` | Identified protein groups / peptides per run |
| `run_cut_smooth_min(values)` | Run cut at the KDE valley above the lowest mode |
| `run_cut_gmm(values)` | Run cut at the 2-component Gaussian-mixture crossover |
| `run_limpa_pipeline(report_path, output_dir, contrast_groups, rscript)` | limpa quantification (`dpc`/`dpcQuant`/`dpcImpute`) + DEA (`dpcDE`); contrast groups may carry a `block` Series and a `contrasts` matrix; used by `run_pipeline` |
| `detect_channels(df)` | Channel names in a report (`[]` when label-free) |
| `normalize_to_channel(df, channel, channel_qval)` | Normalise all channels of each run on one reference (spike-in) channel |
| `split_channels(df, channels, channel_qval)` | Per-channel-sample report (`Run` = `"{run}#{channel}"`, `MS.Run` kept) |
| `sum_channels_report(df, channels)` | Sum channels per (run, precursor) into a label-free-shaped total report |
| `fraction_new(quant, se, samples, new, old)` | new / (new + old) per MS run and protein, with SE |
| `fit_turnover(frac, frac_se, time, condition)` | Per-protein `1 - exp(-k t)` fits → `k`, `k_se`, half-life |
| `compare_turnover(fits, pairs)` | Between-condition z-test on `k`, BH-adjusted |
| `limma_covariate_correct(data, limma_df, covariate_series, coef_col)` | Subtract covariate × coefficient; used by `run_pipeline` for batch/missingness correction |
| `propagate_batch_correction_se(se_df, coef_se, covariate_series)` | Inflate per-cell SEs to reflect a correction coefficient's own uncertainty |
| `run_limpa_mds(quant, se, output_csv, top, rscript)` | SE-weighted MDS ("leading z-statistic") coordinates via `limpa::plotMDSUsingSEs`; used by `run_pipeline` |
| `read_limma(path, coef_renames, drop_rows)` | Load a limma/limpa DE TSV with column renaming |
| `go_enrichment(limma_df, …, organism)` | GO via g:Profiler (scanpy wrapper) |
| `go_enrichment_clusterprofiler(limma_df, …, orgdb, universe)` | GO via clusterProfiler R script |

**Deprecated** (no longer called by `run_pipeline`; kept for manual/direct use):
`maxlfq_normalize`, `median_normalize`, `apply_normalization`,
`iterative_impute`, `knn_impute`, `read_imputed`, `run_limma`,
`run_limma_with_cov`, `run_limma_multicond`, `run_limma_multicond_cov`,
`limma_batch_correct`.

### `plotting`

| Function | Description |
|---|---|
| `plot_pg_counts(fullprotdf)` | Bar chart of protein-group counts per run; returns counts DataFrame |
| `plot_pg_hist(counts)` | Histogram of PG counts per batch |
| `plot_quan_boxplots(df, quan_cols)` | Quantity distribution boxplots per run |
| `plot_pca_3d(pcadf, batches, conditions, clean_bybatch, …)` | Interactive 3D PCA scatter coloured by batch/condition (unweighted) |
| `plot_mds_se(coords, batches, conditions, colors, run_labels)` | SE-weighted MDS scatter from `run_limpa_mds` coordinates, same coloring conventions as `plot_pca_3d` |
| `plot_volcano(limma_df, coef_col, pval_col, highlight)` | Volcano plot with optional gene highlights |
| `plot_id_depth_by_condition(counts, kind)` | Per-condition box or violin plots of IDs per run |
| `plot_run_cut(values, method, cut)` | Run-cut histogram with fit and cutoff |
| `plot_std_vs_median(pca_bycondition, conditions, genes_interest)` | Per-gene std vs median, split by condition |
| `leiden_sweep(data, n_comps, n_neighbors)` | Leiden clustering quality sweep (silhouette score) |
| `plot_turnover_curves(frac, frac_se, time, condition, fits, proteins)` | Fraction-new vs time with fitted curves |
| `plot_turnover_k_scatter(comparison, focal, ref)` | Per-protein `k`, one condition vs another |

### `impute_plots`

| Function | Description |
|---|---|
| `plot_truth_vs_imputed(original, imputed)` | Scatter of original vs imputed values |
| `plot_runs_per_protein(pcadf)` | Histogram of how many runs each protein is detected in |
| `plot_missingness_vs_median(pcadf)` | 2D heatmap of missingness rate vs median expression |
| `plot_mask_missingness_vs_median(pcadf, truth_mask)` | Same but for a masked (held-out) subset |
| `plot_missingness_vs_difference(pca_bycondition, limma_df, cond_a, cond_b)` | Missingness ratio vs limma coefficient, coloured by p-value |

### `benchmark`

| Function | Description |
|---|---|
| `r_impute(pcadf, methods)` *(deprecated)* | R imputation methods via `imputes.r`: `mindet`, `rf`, `soft` |
| `iterative_impute_benchmark` *(deprecated)* | Alias for `iterative_impute` for benchmarking comparisons |
| `mask_by_missingness(pcadf, total_target, n_median_bins)` | Hold-out mask stratified by expression level |
| `drop_lowest(pcadf, frac)` | Drop the lowest-abundance fraction of observed values for evaluation |

### `process`

| Function | Description |
|---|---|
| `run_pipeline(report_path, output_dir, *, …)` | Full pipeline from report to GO enrichment (runs the stale stages) |
| `build_config(report_path, *, …)` | The analysis config for `run_pipeline`-style arguments |

### `stages` / `options`

| Function | Description |
|---|---|
| `stages.run(out, nodes=None, through=None, stages=None, force=False)` | Run the analysis in `out` (`pio.run_stages`) |
| `stages.load_results(out)` | `run_pipeline`'s result dict from finished nodes |
| `options.describe()` / `template(...)` / `resolve(config)` | Step catalog, default workflows, the checked tree |
| `options.fork(config, node)` / `remove(config, node)` | Branch a workflow / delete a branch |
| `options.status(out)` | State of every node (current / stale and why / missing / failed / blocked) |
| `options.gc(out)` / `migrate_v1(config)` | Delete unreferenced outputs / convert a version-1 config |

---

## Data structures

**`pcadf` (QC-stage)** — Run × Protein `DataFrame`, `PG.MaxLFQ`-based. Index
values are `RunID` strings of the form `{Run}-{Batch}|{Condition}`. Column
values are protein-group identifiers. Missing values are `NaN` (not zero).
Used only for QC plots, run filtering, and feature-cut protein selection —
not for quantification/DEA.

**`quant` / `pcadf` (limpa-quantified, `run_pipeline` output)** — Run ×
Protein `DataFrame` in natural log, RunID-indexed like the QC-stage `pcadf`
(remapped from limpa's raw-`Run`-indexed output). Complete — no `NaN`s, since
`dpcQuant` models missingness probabilistically rather than requiring
imputation. Paired with an identically-shaped `se` matrix of per-cell
standard errors.

**`fullprotdf`** — Long-form `DataFrame` with columns `Run`, `RunID`,
`Protein.Group`, `PG.MaxLFQ`, `Batch`, `Condition`, `Batch_Condition`. One row
per run × protein observation. Also used to build the raw-`Run` ↔ `RunID`
lookup needed to align limpa's output (`Run`-indexed) back onto the rest of
the pipeline (`RunID`-indexed).

**`clean`** — Long-form DIA-NN report after Q-value filtering, log-transform,
and metadata annotation. Same structure as `fullprotdf` plus precursor-level
columns. Un-logging `Precursor.Normalised` from this table (natural-scale,
QC/contam-filtered) produces the precursor-level parquet fed to limpa's
`readDIANN`.

**DE result** (`run_pipeline`'s `dea` dict values, and `run_limpa_pipeline`'s
raw per-group output) — `DataFrame` indexed by protein group. `run_pipeline`
output uses standardized columns `Coef.cond`, `P.value.cond`, `adj.P.Val.cond`,
`SE.cond`, plus one `Coef.*` / `P.value.*` pair per batch or covariate in the
model. Raw `run_limpa_pipeline` group output uses `Coef.{coefficient_name}` /
`P.value.{coefficient_name}` for every design-matrix column directly (no
pattern-based renaming needed, since design columns are already named after
their condition/batch/covariate).

---

## Typical notebook workflow

```python
import sys
sys.path.insert(0, '/path/to/packages')
import proteomeio as pio

# 1. Load
report = pio.fromreport('report.parquet', contamkw=['Buffer', 'Chromacare'])
clean  = pio.cleanreport(report)
clean  = pio.remove_contam_precursors(clean)

# 2. Annotate — simple substring matching
run_meta = {run: {'batch': 'BR1' if 'BR1' in run else 'BR2',
                  'condition': 'ctrl' if 'ctrl' in run else 'trt'}
            for run in clean['Run'].unique()}
clean = pio.assign_metadata(clean, run_meta)

# 2. Annotate — complex logic (pass run_metadata to run_pipeline instead)
def getcond(batch, run):
    if batch == 'ms25dec02a': return 'Old'
    if batch == 'ms25nov04b': return 'Old' if 'pl1' in run else 'Young'
    return 'Young'
run_meta = {r: {'batch': get_batch(r), 'condition': getcond(get_batch(r), r)}
            for r in clean['Run'].unique()}
# pass as: pio.run_pipeline(..., run_metadata=run_meta)

# 3. QC matrix + feature cut
fullprotdf, pcadf = pio.build_pcadf(clean, min_runs=0)
fullprotdf, clean, _ = pio.filter_runs(fullprotdf, clean, min_proteins=2000)
fullprotdf, pcadf = pio.build_pcadf(clean, min_runs=0)
pcadf.index.name = 'RunID'
proteins_to_keep = pio.feature_cut_smooth_min(pcadf)

# 4. Natural-scale precursor report for limpa (undo cleanreport's log-transform)
run_to_runid = fullprotdf.drop_duplicates('Run').set_index('Run')['RunID']
limpa_input = clean[['Run', 'Precursor.Id', 'Protein.Group', 'Protein.Names',
                      'Genes', 'Proteotypic', 'Precursor.Normalised',
                      'Q.Value', 'Lib.Q.Value', 'Lib.PG.Q.Value']].copy()
limpa_input['Precursor.Normalised'] = np.exp(limpa_input['Precursor.Normalised'])
limpa_input.to_parquet('limpa_input.parquet', index=False)

# 5. Design matrix (raw-Run indexed) + limpa quantification/DEA in one call
run_meta_df = clean.drop_duplicates('Run').set_index('Run')[['Batch', 'Condition']]
run_miss = (pcadf.isna() | (pcadf == 0)).mean(axis=1).rename('global_missingness')
run_miss_by_run = run_miss.rename(index=lambda rid: dict(zip(run_to_runid, run_to_runid.index)).get(rid, rid))

design = pd.DataFrame(index=sorted(run_meta_df.index))
design['global_missingness'] = run_miss_by_run.reindex(design.index).fillna(0.0)
design['BR1'] = (run_meta_df['Batch'].reindex(design.index) == 'BR1').astype(float)
design['trt'] = (run_meta_df['Condition'].reindex(design.index) == 'trt').astype(float)

result = pio.run_limpa_pipeline(
    'limpa_input.parquet', 'limpa_out',
    contrast_groups=[{'name': 'vs_ctrl', 'design': design, 'conditions': list(design.columns)}],
    rscript='/usr/local/bin/Rscript',
)
quant    = result['protein_quant'].rename(index=run_to_runid.to_dict())
quant_se = result['protein_se'].rename(index=run_to_runid.to_dict())
dea_full = result['dea']['vs_ctrl']
quant_fc, se_fc = quant[proteins_to_keep], quant_se[proteins_to_keep]

# 6. Correct residuals (batch + missingness), propagating SE
corrected = pio.limma_covariate_correct(
    quant, dea_full, run_miss, coef_col='Coef.global_missingness'
)
corrected_se = pio.propagate_batch_correction_se(
    quant_se, dea_full['SE.global_missingness'], run_miss
)
batch_vec = quant.index.to_series().str.contains('BR1').astype(float)
corrected = pio.limma_covariate_correct(corrected, dea_full, batch_vec, 'Coef.BR1')
corrected_se = pio.propagate_batch_correction_se(corrected_se, dea_full['SE.BR1'], batch_vec)

# 7. Visualize
dea_trt = dea_full.rename(columns={
    'Coef.trt': 'Coef.cond', 'P.value.trt': 'P.value.cond', 'SE.trt': 'SE.cond',
})
pio.plot_volcano(dea_trt, coef_col='Coef.cond', pval_col='P.value.cond')

# 8. GO enrichment
up, down = pio.go_enrichment_clusterprofiler(
    dea_trt, conditions_col='Coef.cond', pval_col='P.value.cond',
    universe=list(pcadf.columns), orgdb='org.Hs.eg.db',
)
```

`run_pipeline` does all of the above (steps 3–8) internally — this notebook
walkthrough is for when you need a custom design that doesn't fit `run_pipeline`'s
substring/pairwise/vs-mean conventions.

---

## R scripts

The following R scripts are bundled and called automatically by their Python
wrappers. They do not need to be invoked directly.

| Script | Called by | Description |
|---|---|---|
| `limpa_pipeline.r` | `run_limpa_pipeline` | **Current.** limpa quantification (`readDIANN`→`dpc`→`dpcQuant`→`dpcImpute`, once) + DEA (`dpcDE`→`eBayes` or `treat`, once per contrast group, optional `block` and `contrasts.fit`; a complete matrix CSV instead of a report is fitted with `lmFit`); used by `run_pipeline` |
| `limpa_mds.r` | `run_limpa_mds` | **Current.** SE-weighted MDS coordinates via `limpa::plotMDSUsingSEs(..., plot=FALSE)`; used by `run_pipeline` |
| `enrich.r` | the `enrich` step | **Current.** ORA (`enrichGO` / `enrichKEGG` / `enrichPathway`) or GSEA (`gseGO` / `gseKEGG` / `gsePathway`) with UniProt mapping through the OrgDb, optional `simplify` |
| `normalize_vsn.r` | `normalize_vsn` | **Current.** `vsn::justvsn` on a precursor intensity matrix |
| `clusterprofiler_go.r` | `go_enrichment_clusterprofiler` | enrichGO with optional universe |
| `limma.r` | `run_limma` *(deprecated)* | Pairwise limma with batch indicators |
| `limma_cov.r` | `run_limma_with_cov` *(deprecated)* | Limma with continuous covariates |
| `limma_multicond.r` | `run_limma_multicond` *(deprecated)* | Each-vs-mean multicondition limma (no covariates) |
| `limma_multicond_cov.r` | `run_limma_multicond_cov` *(deprecated)* | Multicondition + covariates, reference level — replaced by `limpa_pipeline.r` |
| `imputes.r` | `r_impute` *(deprecated)* | MinDet, random forest, and SoftImpute methods |

---

## References

**Cell-size ruler normalisation** (`normalize` step, method `size_rulers`) follows
the approach of Lanz et al. (2023): each single cell's size is estimated from
proteins whose concentration changes most with cell size (histones and others),
and the size effect is removed from every protein with a known slope. The protein
size slopes in `data/lanz2022_size_slopes.csv` are the mean protein slopes from
Lanz et al. (2022), Table S1 (primary lung fibroblasts, HLF, and hTERT RPE-1 cells).

- Lanz MC, Fuentes Valenzuela L, Elias JE, Skotheim JM. Cell size contributes to
  single-cell proteome variation. *J Proteome Res* 22(12):3773–3779 (2023).
  [doi:10.1021/acs.jproteome.3c00441](https://doi.org/10.1021/acs.jproteome.3c00441)
- Lanz MC, Zatulovskiy E, Swaffer MP, et al. Increasing cell size remodels the
  proteome and promotes senescence. *Mol Cell* 82(17):3255–3269.e8 (2022).
  [doi:10.1016/j.molcel.2022.07.017](https://doi.org/10.1016/j.molcel.2022.07.017)
