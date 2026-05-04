# proteomeio

A Python toolkit for end-to-end DIA-NN proteomics analysis: loading, QC,
normalization, imputation, differential abundance (limma), and GO enrichment.
Wraps R statistical tools (limma, clusterProfiler) via subprocess while keeping
the primary workflow in Python/pandas.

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

**R** (must be on `PATH`): limma (Bioconductor), clusterProfiler, org.*.eg.db
annotation packages for each organism you'll analyze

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
# results['limma_imputed'] is a dict keyed by comparison label:
#   {'AGX51_vs_DMSO': df, 'VITE_vs_DMSO': df, 'Combo_vs_DMSO': df,
#    'VITE_vs_AGX51': df, 'Combo_vs_AGX51': df, 'Combo_vs_VITE': df}

# Single reference (limit to comparisons against DMSO)
results = pio.run_pipeline(
    ...,
    condition_substrings={'DMSO': 'DMSO', 'AGX51': 'AGX51', 'VITE': 'VITE'},
    reference_condition='DMSO',
    go_organism='hsapiens',
)
# results['limma_imputed'] → {'AGX51_vs_DMSO': df, 'VITE_vs_DMSO': df}

# results keys:
# results['pcadf']          — normalized run × protein matrix
# results['imputed']        — imputed matrix
# results['corrected']      — batch + missingness corrected matrix
# results['limma_imputed']  — dict[comparison_key → limma DataFrame]
# results['go_results']     — dict[comparison_key → (up_df, down_df)]
```

Output files are written to `./analysis_out/plots/` and `./analysis_out/tables/`.

---

## Command-line interface

`process.py` is directly executable:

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

# Custom feature cut (drop proteins missing in >20 runs), KNN imputation
python process.py report.parquet ./out \
    --condition ctrl=ctrl --condition trt=trt \
    --feature-cut 20 \
    --impute-method knn \
    --no-missingness-covariate
```

### All CLI options

| Flag | Default | Description |
|---|---|---|
| `--metadata-csv PATH` | *(none)* | CSV with columns `run,batch,condition`; supersedes `--batch`/`--condition`. |
| `--batch SUBSTR=LABEL` | *(none)* | Batch substring mapping; repeat for each batch. Omit for single-batch mode. |
| `--condition SUBSTR=LABEL` | *(none)* | Condition substring mapping; repeat for each condition. |
| `--reference-condition` | *(none)* | Limit DEA to comparisons against this condition. Omit for all pairwise. |
| `--dea-vs-mean` | `False` | Compare each condition to mean of all others instead of pairwise. |
| `--contam-keywords KW …` | DIA-NN defaults | Run-name keywords to exclude as blanks/washes. |
| `--rna-path` | *(none)* | Path to genes×samples RNA CSV for protein–RNA correlation. |
| `--no-normalize` | normalize=True | Disable MaxLFQ normalization. |
| `--no-remove-contaminants` | remove=True | Disable cRAP contaminant removal. |
| `--no-impute` | impute=True | Skip imputation; use zero-filled matrix. |
| `--feature-cut true\|false\|N` | `true` | Feature filtering: smooth-min, none, or max-missing-runs threshold. |
| `--no-go-analysis` | go=True | Skip GO enrichment. |
| `--impute-method` | `iterative` | `iterative` or `knn`. |
| `--normalization-method` | `maxlfq` | `maxlfq` or `median`. |
| `--go-method` | `clusterprofiler-universe` | `clusterprofiler-universe` or `gseapy`. |
| `--organism` | `hsapiens` | `hsapiens`, `mmusculus`, `rnorvegicus`, `drerio`, `dmelanogaster`, `celegans`. |
| `--go-ontology` | `BP` | `BP`, `CC`, `MF`, or `ALL`. |
| `--no-missingness-covariate` | covariate=True | Remove global missingness term from limma model. |
| `--min-proteins-per-run` | `2000` | Minimum proteins per run; runs below this are dropped. |
| `--pval-thresh` | `0.01` | P-value cutoff for DEA significance and GO gene selection. |
| `--fc-min` / `--fc-max` | `1.0` / `6.0` | \|log2FC\| window for selecting DE proteins for GO input. |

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
groups that share precursor features with cRAP entries.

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

### 3. Matrix construction, QC, and normalization

```python
fullprotdf, pcadf = pio.build_pcadf(clean, min_runs=0)
fullprotdf, clean, counts = pio.filter_runs(fullprotdf, clean, min_proteins=2000)
correction, _ = pio.maxlfq_normalize(pcadf)       # or median_normalize
fullprotdf = pio.apply_normalization(fullprotdf, pcadf, correction)
```

`build_pcadf` pivots the long-form report into a **Run × Protein** matrix
(`pcadf`). `filter_runs` drops runs with fewer than `min_proteins` quantified
protein groups. `maxlfq_normalize` solves for additive per-run corrections via
least-squares minimization of pairwise median-of-differences; `median_normalize`
is a simpler global-median alignment.

### 4. Imputation

```python
imputed = pio.iterative_impute(pcadf)   # ExtraTreesRegressor, 5 rounds
imputed = pio.knn_impute(pcadf)         # KNNImputer with correlation distance
```

Both return a `DataFrame` of the same shape as `pcadf` with missing values
filled. Columns that are entirely missing are left as NaN. Previously imputed
data can be reloaded with `pio.read_imputed(path)`.

### 5. Feature selection

```python
proteins_to_keep = pio.feature_cut_smooth_min(pcadf)
```

Selects features whose NaN count is at or below the point where the smoothed
maximum-variance curve reaches its minimum — a natural separation between
well-detected and sporadically detected proteins.

A simpler count threshold can be used instead:

```python
missing_counts = (pcadf.isna() | (pcadf == 0)).sum(axis=0)
proteins_to_keep = missing_counts[missing_counts <= 20].index
```

### 6. Differential abundance — limma (one-step batch + missingness + DEA)

`run_pipeline` routes all DEA through `run_limma_multicond_cov`, which fits a
single model including condition indicators, batch binary covariates (if any),
and optionally a per-run global missingness fraction. All correction and DEA
happen in the same model fit.

**All pairwise (default, `reference_condition=None`):** one limma call per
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
# limma_imputed keys: 'trtA_vs_ctrl', 'trtB_vs_ctrl'
```

**Each vs mean (`dea_vs_mean=True`):**

```python
results = pio.run_pipeline(..., dea_vs_mean=True)
# limma_imputed keys: 'ctrl_vs_others', 'trtA_vs_others', 'trtB_vs_others'
```

Result keys follow the pattern `'{focal}_vs_{ref}'` (pairwise) or
`'{focal}_vs_others'` (vs-mean). Each value is a DataFrame indexed by protein
group with columns `Coef.cond`, `P.value.cond`, `adj.P.Val`, plus `Coef.*`
columns for each batch and covariate in the model.

Low-level DEA functions (used directly in notebooks):

```python
# Multicondition with covariates (what run_pipeline uses internally)
run_miss = (pcadf.isna() | (pcadf == 0)).mean(axis=1).rename('global_missingness')
limma_df = pio.run_limma_multicond_cov(
    imputed_fc, 'results/limma.tsv',
    conditions=['trtA', 'trtB'],
    reference_condition='ctrl',
    extra_covariates=run_miss.to_frame(),
    condition_patterns=['|trtA', '|trtB'],
)
# limma_df columns: Coef.trtA, P.value.trtA, Coef.trtB, P.value.trtB,
#                   adj.P.Val, Coef.global_missingness, ...

# Pairwise functions (for two-condition notebooks)
limma_df = pio.run_limma_with_cov(
    imputed_fc, 'limma.tsv',
    condition_pattern='trt',
    batches=['BR1', 'BR2'],
    extra_covariates=run_miss.to_frame(),
)
limma_df = pio.run_limma(imputed_fc, 'limma.tsv', 'trt', batches=['BR1', 'BR2'])
```

### 7. Batch and missingness correction (residuals)

Using the same limma result, extract corrected residuals by subtracting
`covariate × coefficient` element-wise for each term:

```python
corrected = pio.limma_covariate_correct(
    imputed_fc, limma_df,
    run_miss, coef_col='Coef.global_missingness'
)
# Repeat for each batch column:
batch_vec = imputed_fc.index.to_series().str.contains('BR1').astype(float)
corrected = pio.limma_covariate_correct(corrected, limma_df, batch_vec, 'Coef.BR1')
```

`limma_batch_correct` (legacy, pairwise path) subtracts per-batch offsets using
dedicated batch columns from `run_limma` / `run_limma_with_cov` output.

### 8. GO enrichment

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
  plots/
    qc_quantities.png              — per-run quantity boxplots
    qc_pg_counts.png               — protein group detection counts
    runs_per_protein.png           — detection completeness histogram
    imputation_qc.png              — truth-vs-imputed scatter (if impute=True)
    pca_precorrection.png          — 3D PCA before batch correction
    pca_postcorrection.png         — 3D PCA after correction
    volcano_{key}.png              — one per comparison (e.g. trtA_vs_ctrl)
    rna_protein_correlation.png    — z-score scatter (if rna_path provided)
  tables/
    pcadf_normalized.csv           — run × protein matrix after normalization
    pcadf_imputed.csv              — imputed matrix (if impute=True)
    limma_imputed_vs_{ref}.tsv     — full limma result per reference (pairwise mode)
    limma_noimpute_vs_{ref}.tsv
    limma_imputed_{cond}_vs_others.tsv   — per-condition result (dea_vs_mean mode)
    limma_noimpute_{cond}_vs_others.tsv
    go_{key}_up.tsv                — GO up-enriched terms per comparison
    go_{key}_down.tsv
```

---

## Module reference

### `processing`

| Function | Description |
|---|---|
| `fromreport(report, contamkw, dropcontam)` | Load DIA-NN `.parquet` or `.tsv`; exclude blank/wash runs |
| `cleanreport(df, lib_pg_qval, qval, quan_cols)` | Q-value filter + log-transform |
| `remove_contam_precursors(clean, contam_tag)` | Remove cRAP-overlapping protein groups |
| `assign_metadata(df, run_meta)` | Add Batch / Condition / Batch_Condition columns; accepts dict or DataFrame |
| `build_pcadf(clean, min_runs, quan_col)` | Pivot long-form report → Run × Protein matrix |
| `filter_runs(fullprotdf, clean, min_proteins)` | Drop under-covered runs |
| `maxlfq_normalize(pcadf)` | Pairwise-median least-squares normalization |
| `median_normalize(pcadf)` | Global-median alignment |
| `apply_normalization(fullprotdf, pcadf, correction)` | Apply additive per-run corrections |
| `split_by_group(pcadf, clean, batches, conditions)` | Stratify matrices by batch / condition |
| `harmony_correct(pcadf, batch_key, n_comps)` | Harmony PCA-space batch correction |
| `iterative_impute(pcadf, …)` | ExtraTreesRegressor IterativeImputer |
| `knn_impute(pcadf, n_neighbors, metric)` | KNNImputer with correlation distance |
| `feature_cut_smooth_min(pcadf, cutoff, plot)` | Smooth-min NaN-count feature filter |
| `read_imputed(path)` | Load cached imputed CSV |
| `run_limma(pcadf, output_tsv, condition_pattern, batches)` | Pairwise limma DEA |
| `run_limma_with_cov(pcadf, output_tsv, condition_pattern, batches, extra_covariates)` | Pairwise limma + continuous covariates |
| `run_limma_multicond(pcadf, output_dir, conditions, batches)` | Each-vs-mean multicondition limma (no covariates) |
| `run_limma_multicond_cov(pcadf, output_tsv, conditions, reference_condition, extra_covariates, condition_patterns)` | Multicondition limma + covariates; used by `run_pipeline` |
| `limma_batch_correct(imputed, limma_df)` | Subtract batch coefficient offsets (pairwise path) |
| `limma_covariate_correct(data, limma_df, covariate_series, coef_col)` | Subtract covariate × coefficient |
| `read_limma(path, coef_renames, drop_rows)` | Load limma TSV with column renaming |
| `go_enrichment(limma_df, …, organism)` | GO via g:Profiler (scanpy wrapper) |
| `go_enrichment_clusterprofiler(limma_df, …, orgdb, universe)` | GO via clusterProfiler R script |

### `plotting`

| Function | Description |
|---|---|
| `plot_pg_counts(fullprotdf)` | Bar chart of protein-group counts per run; returns counts DataFrame |
| `plot_pg_hist(counts)` | Histogram of PG counts per batch |
| `plot_quan_boxplots(df, quan_cols)` | Quantity distribution boxplots per run |
| `plot_pca_3d(pcadf, batches, conditions, clean_bybatch, …)` | Interactive 3D PCA scatter coloured by batch/condition |
| `plot_volcano(limma_df, coef_col, pval_col, highlight)` | Volcano plot with optional gene highlights |
| `plot_std_vs_median(pca_bycondition, conditions, genes_interest)` | Per-gene std vs median, split by condition |
| `leiden_sweep(data, n_comps, n_neighbors)` | Leiden clustering quality sweep (silhouette score) |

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
| `r_impute(pcadf, methods)` | R imputation methods via `imputes.r`: `mindet`, `rf`, `soft` |
| `iterative_impute_benchmark` | Alias for `iterative_impute` for benchmarking comparisons |
| `mask_by_missingness(pcadf, total_target, n_median_bins)` | Hold-out mask stratified by expression level |
| `drop_lowest(pcadf, frac)` | Drop the lowest-abundance fraction of observed values for evaluation |

### `process`

| Function | Description |
|---|---|
| `run_pipeline(report_path, output_dir, *, …)` | Full pipeline from report to GO enrichment |

---

## Data structures

**`pcadf`** — Run × Protein `DataFrame`. Index values are `RunID` strings of the
form `{Run}-{Batch}|{Condition}`. Column values are protein-group identifiers.
Missing values are `NaN` (not zero).

**`fullprotdf`** — Long-form `DataFrame` with columns `Run`, `RunID`,
`Protein.Group`, `PG.MaxLFQ`, `Batch`, `Condition`, `Batch_Condition`. One row
per run × protein observation.

**`clean`** — Long-form DIA-NN report after Q-value filtering, log-transform,
and metadata annotation. Same structure as `fullprotdf` plus precursor-level
columns.

**limma result** — `DataFrame` indexed by protein group with columns
`Coef.cond`, `P.value.cond`, `adj.P.Val`, plus one `Coef.*` / `P.value.*` pair
per batch or covariate in the model. `Coef.cond` and `P.value.cond` are
standardized column names in `run_pipeline` output; raw `run_limma_multicond_cov`
output uses `Coef.{condition_name}` / `P.value.{condition_name}`.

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

# 3. Build matrix
fullprotdf, pcadf = pio.build_pcadf(clean, min_runs=0)
fullprotdf, clean, _ = pio.filter_runs(fullprotdf, clean, min_proteins=2000)
fullprotdf, pcadf = pio.build_pcadf(clean, min_runs=0)

# 4. Normalize
correction, _ = pio.maxlfq_normalize(pcadf)
fullprotdf = pio.apply_normalization(fullprotdf, pcadf, correction)
pcadf = fullprotdf.pivot_table(
    index='RunID', columns='Protein.Group', values='PG.MaxLFQ'
).replace(0, float('nan'))

# 5. Impute
imputed = pio.iterative_impute(pcadf)

# 6. Feature cut
proteins_to_keep = pio.feature_cut_smooth_min(pcadf)
pcadf_fc   = pcadf[proteins_to_keep]
imputed_fc = imputed[proteins_to_keep]

# 7. DEA with batch + missingness correction in one limma call
run_miss = (pcadf.isna() | (pcadf == 0)).mean(axis=1).rename('global_missingness')

# Build batch binary covariates + missingness into one DataFrame
batch_vec = imputed_fc.index.to_series().str.contains('BR1').astype(float).rename('BR1')
extra_cov = pd.concat([run_miss.to_frame(), batch_vec.to_frame()], axis=1)

limma_df = pio.run_limma_multicond_cov(
    imputed_fc, 'limma_imputed.tsv',
    conditions=['trt'],
    reference_condition='ctrl',
    extra_covariates=extra_cov,
    condition_patterns=['|trt'],
)

# 8. Correct residuals
corrected = pio.limma_covariate_correct(
    imputed_fc, limma_df, run_miss, coef_col='Coef.global_missingness'
)
corrected = pio.limma_covariate_correct(
    corrected, limma_df, batch_vec, coef_col='Coef.BR1'
)

# 9. Visualize
pio.plot_volcano(limma_df, coef_col='Coef.trt', pval_col='P.value.trt')

# 10. GO enrichment
up, down = pio.go_enrichment_clusterprofiler(
    limma_df, universe=list(pcadf.columns), orgdb='org.Hs.eg.db'
)
```

---

## R scripts

The following R scripts are bundled and called automatically by their Python
wrappers. They do not need to be invoked directly.

| Script | Called by | Description |
|---|---|---|
| `limma.r` | `run_limma` | Pairwise limma with batch indicators |
| `limma_cov.r` | `run_limma_with_cov` | Limma with continuous covariates |
| `limma_multicond.r` | `run_limma_multicond` | Each-vs-mean multicondition limma (no covariates) |
| `limma_multicond_cov.r` | `run_limma_multicond_cov` | Multicondition + covariates, reference level; used by `run_pipeline` |
| `clusterprofiler_go.r` | `go_enrichment_clusterprofiler` | enrichGO with optional universe |
| `imputes.r` | `r_impute` | MinDet, random forest, and SoftImpute methods |
