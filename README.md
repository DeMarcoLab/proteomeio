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
| `--pval-thresh` | `0.01` | P-value cutoff for DEA significance and GO gene selection. |
| `--fc-min` / `--fc-max` | `1.0` / `6.0` | \|log2FC\| window for selecting DE proteins for GO input. |
| `--recompute` | `False` | Force recomputation of the cached QC matrix. |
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

**Per channel (`out/channels/`).** Each (MS run, channel) is a sample: `Run`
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

**Total protein (`out/total/`).** `sum_channels` adds the unlogged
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
are written to `out/channel_normalization_shifts.csv`. The reference channel
is still quantified but left out of DE contrasts.

**Turnover (`out/turnover/`).** With `turnover={'new': 'H', 'old': 'M'}` and a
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
  plots/
    qc_quantities.png              — per-run quantity boxplots
    qc_pg_counts_bar.png           — protein group detection counts
    runs_per_protein.png           — detection completeness histogram
    feature_cut_smoothed_variance.png — smooth-min feature-cut diagnostic
    quantification_qc.png          — QC-matrix vs limpa-quantified scatter
    pca_quantified_uncorrected.png — 3D PCA before batch correction
    pca_quantified_corrected.png   — 3D PCA after correction
    mds_quantified_uncorrected.png — SE-weighted MDS ("leading z-statistic") before correction
    mds_quantified_corrected.png   — SE-weighted MDS after correction
    volcano_{key}.png              — one per comparison (e.g. trtA_vs_ctrl)
    rna_protein_correlation.png    — z-score scatter (if rna_path provided)
  tables/
    pcadf_qc.csv                   — pre-quantification QC matrix (cache)
    limpa_input_report.parquet     — natural-scale precursor report fed to limpa
    limpa/protein_quant.csv        — limpa-quantified protein matrix (natural log)
    limpa/protein_se.csv           — matching per-cell standard errors
    limpa/protein_genes.csv        — per-protein NPeptides / PropObs
    limpa/precursor_impute.csv     — precursor-level quantities (dpcImpute)
    limpa/precursor_se.csv         — precursor-level standard errors
    limpa/dea/dea_{group}.tsv      — full DE result per contrast group
    mds_quantified_uncorrected.csv — SE-weighted MDS coordinates (dim1, dim2, var_explained)
    mds_quantified_corrected.csv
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
| `remove_contam_precursors(clean, contam_tag)` | Remove contaminant-overlapping protein groups. `contam_tag` must match the search database's accession prefix (`Cont_` for `0602_Universal_Contaminants.fasta`; default `cRAP`) |
| `assign_metadata(df, run_meta)` | Add Batch / Condition / Batch_Condition columns; accepts dict or DataFrame |
| `build_pcadf(clean, min_runs, quan_col)` | Pivot long-form report → Run × Protein matrix |
| `filter_runs(fullprotdf, clean, min_proteins)` | Drop under-covered runs |
| `split_by_group(pcadf, clean, batches, conditions)` | Stratify matrices by batch / condition |
| `harmony_correct(pcadf, batch_key, n_comps)` | Harmony PCA-space batch correction |
| `feature_cut_smooth_min(pcadf, cutoff, plot)` | Smooth-min NaN-count feature filter |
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
| `run_pipeline(report_path, output_dir, *, …)` | Full pipeline from report to GO enrichment |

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
| `limpa_pipeline.r` | `run_limpa_pipeline` | **Current.** limpa quantification (`readDIANN`→`dpc`→`dpcQuant`→`dpcImpute`, once) + DEA (`dpcDE`→`eBayes`, once per contrast group, optional `block` and `contrasts.fit`); used by `run_pipeline` |
| `limpa_mds.r` | `run_limpa_mds` | **Current.** SE-weighted MDS coordinates via `limpa::plotMDSUsingSEs(..., plot=FALSE)`; used by `run_pipeline` |
| `clusterprofiler_go.r` | `go_enrichment_clusterprofiler` | enrichGO with optional universe |
| `limma.r` | `run_limma` *(deprecated)* | Pairwise limma with batch indicators |
| `limma_cov.r` | `run_limma_with_cov` *(deprecated)* | Limma with continuous covariates |
| `limma_multicond.r` | `run_limma_multicond` *(deprecated)* | Each-vs-mean multicondition limma (no covariates) |
| `limma_multicond_cov.r` | `run_limma_multicond_cov` *(deprecated)* | Multicondition + covariates, reference level — replaced by `limpa_pipeline.r` |
| `imputes.r` | `r_impute` *(deprecated)* | MinDet, random forest, and SoftImpute methods |
