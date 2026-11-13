"""
proteomeio.process
==================
End-to-end proteomics pipeline: DIA-NN report → QC → limpa quantification
(dpc/dpcQuant, complete matrix with propagated standard errors) → limpa DEA
(dpcDE, batch + missingness in one model, precision-weighted by quantification
SEs) → GO enrichment.

The pipeline runs as a tree of steps (:mod:`proteomeio.stages`, catalog and
tree in :mod:`proteomeio.options`) whose outputs are kept in ``OUT/nodes/``;
:func:`run_pipeline` builds the default workflow from its arguments, runs the
nodes that are not current, and returns the results as Python objects.

Command line::

    process.py REPORT OUT [options]          configure from flags and run
    process.py run OUT [--nodes a,b] [--through X] [--stages step,...] [--force]
                                             run the analysis in OUT/analysis.json
    process.py status OUT | check OUT | migrate OUT | gc OUT | describe
"""
from __future__ import annotations

import os
import sys
import argparse
from typing import Union

import pandas as pd

try:
    from . import options as opt
    from . import stages
    from .stages import (  # noqa: F401  (re-exported for existing imports)
        _match_substrings, _resolve_contam_tag, _save_fig, _map_uniprot_to_symbols,
        _rna_protein_correlation, _channel_contrast_groups, _run_turnover, _ORGDB_MAP,
        load_results,
    )
except ImportError:
    # Running as a standalone script (python process.py ...)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from proteomeio import options as opt  # type: ignore[no-redef]
    from proteomeio import stages  # type: ignore[no-redef]
    from proteomeio.stages import (  # type: ignore[no-redef]  # noqa: F401
        _match_substrings, _resolve_contam_tag, _save_fig, _map_uniprot_to_symbols,
        _rna_protein_correlation, _channel_contrast_groups, _run_turnover, _ORGDB_MAP,
        load_results,
    )

RUN_CUT_METHODS = ('smooth-min', 'gmm', 'manual')


def _samples_from_metadata(run_metadata) -> list:
    """run_metadata (DataFrame or {run: {...}} dict) as the qc samples table.

    Runs left out of the metadata are dropped by run QC, as before."""
    if isinstance(run_metadata, pd.DataFrame):
        md = run_metadata.copy()
        md.columns = [str(c).lower() for c in md.columns]
        rows = md.to_dict('records')
    else:
        rows = [dict({str(k).lower(): v for k, v in meta.items()}, run=run)
                for run, meta in run_metadata.items()]
    out = []
    for r in rows:
        t, b, c = r.get('time'), r.get('batch'), r.get('condition')
        out.append({'run': str(r['run']), 'include': True,
                    'batch': 'all' if b is None or pd.isna(b) else str(b),
                    'condition': 'unknown' if c is None or pd.isna(c) else str(c),
                    'time': None if t is None or pd.isna(t) else float(t)})
    return out


def _covariates_mapping(extra):
    if extra is None:
        return None
    if isinstance(extra, dict):
        df = pd.DataFrame.from_dict(extra, orient='index')
    else:
        df = extra.copy()
        run_col = next((c for c in df.columns if str(c).lower() == 'run'), None)
        if run_col is not None:
            df = df.set_index(run_col)
    return {str(r): {str(c): float(v) for c, v in row.items()} for r, row in df.iterrows()}


_V1_STAGES = ('load', 'qc', 'features', 'quant', 'dea', 'explore', 'go', 'rna', 'turnover')


def _report_multiplexed(report_path):
    """Whether a report has two or more channels (reads the Channel column only)."""
    try:
        if str(report_path).endswith('.parquet'):
            import pyarrow.parquet as pq
            f = pq.ParquetFile(report_path)
            if 'Channel' not in f.schema_arrow.names:
                return False
            ch = f.read(columns=['Channel']).column('Channel').to_pandas()
        else:
            head = pd.read_csv(report_path, sep='\t', nrows=0)
            if 'Channel' not in head.columns:
                return False
            ch = pd.read_csv(report_path, sep='\t', usecols=['Channel'])['Channel']
        return len([c for c in ch.dropna().astype(str).unique() if c.strip()]) >= 2
    except (OSError, ValueError):
        return None


def build_config(
    report_path, *, run_metadata=None, batch_substrings=None, condition_substrings=None,
    reference_condition=None, contam_keywords=None, rna_path=None,
    remove_contaminants=True, contam_tag='auto', feature_cut=True, go_analysis=True,
    go_method='clusterprofiler-universe', go_organism='hsapiens', go_ontology='BP',
    missingness_covariate=True, extra_covariates=None, dea_vs_mean=False,
    min_proteins_per_run=2000, run_cut=None, pval_thresh=0.01, fc_range=(1.0, 6.0),
    channels=None, sum_channels=None, normalize_channel=None, channel_qval=0.01,
    channel_contrasts=('within', 'interaction', 'between'), turnover=None,
    overrides=None, multiplexed=None,
) -> dict:
    """The analysis config (``analysis.json``, the default workflow) for
    :func:`run_pipeline`'s arguments.

    *overrides*: ``{step: {param: value}}`` applied last to every node of a
    step (see ``process.py describe``; e.g. ``{'run_cut': {'run_cut_by':
    'condition'}}``). Version-1 stage names (``qc``, ``dea``, ...) are also
    accepted and mapped. *multiplexed*: None reads the report's Channel column.
    """
    overrides = dict(overrides or {})
    v1 = {sid: overrides.pop(sid) for sid in list(overrides) if sid in _V1_STAGES}
    st = {
        'load': dict(report=str(report_path),
                     contam_keywords=(list(opt.DEFAULT_CONTAM_KEYWORDS) if contam_keywords is None
                                      else list(contam_keywords)),
                     remove_contaminants=remove_contaminants, contam_tag=contam_tag,
                     channels=list(channels or []), sum_channels=list(sum_channels or []),
                     normalize_channel=normalize_channel or '', channel_qval=channel_qval),
        'qc': dict(samples=_samples_from_metadata(run_metadata) if run_metadata is not None
                   else None,
                   batch_substrings=None if run_metadata is not None else batch_substrings,
                   condition_substrings=None if run_metadata is not None else condition_substrings,
                   min_proteins_per_run=min_proteins_per_run, run_cut=run_cut or 'none'),
        'features': {},
        'dea': dict(dea_scheme='vs-mean' if dea_vs_mean else 'reference' if reference_condition
                    else 'pairwise', reference_condition=reference_condition or '',
                    missingness_covariate=missingness_covariate,
                    extra_covariates=_covariates_mapping(extra_covariates),
                    channel_contrasts=list(channel_contrasts)),
        'go': dict(go_method='gseapy' if go_method == 'gseapy' else 'clusterprofiler-universe',
                   go_organism=go_organism, go_ontology=go_ontology, pval_thresh=pval_thresh,
                   fc_min=fc_range[0], fc_max=fc_range[1]),
        'rna': {'rna_path': rna_path or ''},
        'turnover': {},
    }
    if run_metadata is not None and (batch_substrings or condition_substrings):
        print('  Warning: run_metadata provided; batch_substrings/condition_substrings ignored.')
    if feature_cut is True:
        st['features']['feature_cut_mode'] = 'smooth-min'
    elif feature_cut is False or feature_cut is None:
        st['features']['feature_cut_mode'] = 'none'
    else:
        st['features'].update(feature_cut_mode='max-missing', feature_cut_n=int(feature_cut))
    enabled = {'go': bool(go_analysis), 'rna': bool(rna_path), 'turnover': bool(turnover)}
    if turnover:
        as_list = lambda v: [v] if isinstance(v, str) else list(v)  # noqa: E731
        growth = turnover.get('doubling_time')
        if turnover.get('growth_rate') is not None:
            raise ValueError("turnover: pass 'doubling_time' (growth_rate is no longer "
                             "accepted; doubling_time = ln 2 / growth_rate)")
        if isinstance(growth, dict):
            raise ValueError('turnover: a per-condition doubling_time dict is not supported '
                             "here; use 'estimate_by_condition'")
        st['turnover'].update(
            turnover_new=as_list(turnover['new']), turnover_old=as_list(turnover['old']),
            turnover_use_imputed=bool(turnover.get('use_imputed', False)),
            doubling_time='' if growth is None else str(growth),
            pval_thresh=pval_thresh,
            min_points=turnover.get('min_points', 3), min_times=turnover.get('min_times', 1))
    for sid, params in v1.items():
        if sid == 'enabled':
            enabled.update(params)
        else:
            st.setdefault(sid, {}).update(params)
    if 'enabled' in overrides:
        enabled.update(overrides.pop('enabled'))
    if multiplexed is None:
        multiplexed = _report_multiplexed(report_path)
    cfg = opt.migrate_v1({'version': 1, 'stages': st, 'enabled': enabled},
                         multiplexed=multiplexed)
    for sid, params in overrides.items():
        s = opt.step(sid)
        hits = [n for n in cfg['nodes'].values() if n['step'] == s['id']]
        if not hits:
            raise ValueError(f'override {sid}: the workflow has no {s["title"]} step')
        for n in hits:
            if 'skip' in params:
                n['skip'] = bool(params['skip'])
            n['params'].update({k: v for k, v in params.items() if k != 'skip'})
    opt.resolve(cfg, multiplexed=multiplexed)
    return cfg


def run_pipeline(
    report_path: str,
    output_dir: str,
    *,
    # Explicit per-run metadata (overrides substring matching when provided)
    run_metadata: Union[dict, pd.DataFrame, None] = None,
    # Metadata via index substrings — dicts of {run_name_substring: label}.
    # Longer substrings matched first to handle overlapping names.
    # batch_substrings=None → single 'all' batch, no batch term in limma.
    batch_substrings: dict | None = None,
    condition_substrings: dict | None = None,
    reference_condition: str | None = None,
    contam_keywords: list | None = None,
    rna_path: str | None = None,
    # Step toggles
    remove_contaminants: bool = True,
    contam_tag: str = 'auto',
    feature_cut: Union[bool, int] = True,
    go_analysis: bool = True,
    # Method choices
    go_method: str = 'clusterprofiler-universe', # 'clusterprofiler-universe' | 'gseapy'
    go_organism: str = 'hsapiens',
    go_ontology: str = 'BP',
    # DEA (limpa dpcDE)
    missingness_covariate: bool = True,
    extra_covariates: Union[dict, pd.DataFrame, None] = None,
    dea_vs_mean: bool = False,
    # Caching
    recompute: bool = False,
    # QC
    min_proteins_per_run: int = 2000,
    run_cut: str | None = None,
    # DE / GO thresholds
    pval_thresh: float = 0.01,
    fc_range: tuple = (1.0, 6.0),
    rscript: str = 'Rscript',
    # Multiplexed (SILAC / plexDIA) reports — ignored for label-free reports
    channels: list | None = None,
    sum_channels: list | None = None,
    normalize_channel: str | None = None,
    channel_qval: float = 0.01,
    channel_contrasts: tuple = ('within', 'interaction', 'between'),
    turnover: dict | None = None,
    # Any stage parameter, {stage: {param: value}} (see proteomeio.options)
    overrides: dict | None = None,
) -> dict:
    """Run the standard proteomics pipeline on a DIA-NN report.

    The arguments become the analysis config (``output_dir/analysis.json``,
    see :func:`build_config`), and the pipeline's stages run in
    ``output_dir/stages/`` (:mod:`proteomeio.stages`): stages whose outputs
    are current for these arguments are reused, so changing e.g. ``run_cut``
    reruns run QC and the stages after it only.

    Parameters
    ----------
    report_path : str
        Path to DIA-NN report (.parquet or .tsv).
    output_dir : str
        Root output directory; plots/ and tables/ subdirs are created.
    run_metadata : dict or DataFrame or None
        Explicit per-run metadata, bypassing substring matching.
        Dict form: ``{run_name: {'batch': ..., 'condition': ...}}``.
        DataFrame form: columns ``run``, ``batch``, ``condition`` (case-insensitive headers).
        Either form may add a numeric ``time`` (pulse duration) per run, used
        by ``turnover`` for multiplexed reports.
        When provided, ``batch_substrings`` and ``condition_substrings`` are ignored.
    batch_substrings : dict or None
        ``{run_name_substring: batch_label}``. Longer substrings matched first.
        ``None`` → single batch 'all', no batch correction term. With 2+
        distinct batches, the alphabetically-first batch is the implicit
        reference (absorbed into the intercept); the DEA design gets one
        indicator column per *other* batch (n-1 columns for n batches),
        not one per batch — including all n would be collinear with the
        intercept.
        Ignored when ``run_metadata`` is provided.
    condition_substrings : dict or None
        ``{run_name_substring: condition_label}``. Required for DEA unless ``run_metadata`` is provided.
        Ignored when ``run_metadata`` is provided.
    reference_condition : str or None
        Reference condition for DEA. Required for DEA.

    With fewer than two distinct (non-``'unknown'``) conditions — no
    ``condition_substrings``/``run_metadata`` condition given, or exactly one
    condition label across all runs — DEA, batch/missingness correction,
    volcano plots, and GO enrichment are all skipped automatically (``dea``
    and ``go_results`` come back empty). Quantification, QC, feature
    selection, and PCA still run and are returned normally, so you always
    get a usable quantified matrix even for a single-condition dataset.
    contam_keywords : list or None
        Run-name substrings excluded as blanks/washes (default DIA-NN set).
    rna_path : str or None
        Path to genes×samples RNA CSV for protein–RNA correlation.
    remove_contaminants : bool
        Remove contaminant-overlapping protein groups.
    contam_tag : str
        Substring identifying contaminant ``Protein.Group`` entries.
        ``'auto'`` (default) detects the prefix present in the report, trying
        ``'Cont_'`` (0602_Universal_Contaminants.fasta) then ``'cRAP'`` (older
        camprotR database).  Pass an explicit tag to force one.  When the tag
        matches nothing the step is skipped with a warning rather than running
        as a silent no-op.
    feature_cut : bool or int
        ``True``  → smooth-min NaN threshold (``feature_cut_smooth_min``), computed
        on the pre-quantification QC matrix.
        ``int n`` → drop proteins missing in more than n runs (same QC matrix).
        ``False`` → keep all detected proteins.
        Quantification itself (limpa's ``dpc``/``dpcQuant``) always runs on every
        QC-passed protein regardless of this setting; ``feature_cut`` only
        controls which proteins survive into the returned/plotted matrices.
    go_analysis : bool
        Run GO enrichment.
    go_method : str
        ``'clusterprofiler-universe'`` (default) or ``'gseapy'``.
    go_organism : str
        Organism code: ``'hsapiens'``, ``'mmusculus'``, etc.
    go_ontology : str
        GO ontology for clusterProfiler: ``'BP'``, ``'CC'``, ``'MF'``, ``'ALL'``.
    missingness_covariate : bool
        Add per-run global missingness as a continuous covariate in the DEA design.
    extra_covariates : dict or DataFrame or None
        Additional continuous per-run covariates to add to the DEA design (and to
        the returned ``corrected``/``corrected_se``, same mechanism as
        ``missingness_covariate``/batch). Dict form: ``{run_name: {col: value, ...}}``.
        DataFrame form: indexed by raw ``Run`` name (or with a ``run`` column),
        one column per covariate; column names become ``Coef.<name>`` in the DEA
        output directly, so name them accordingly (e.g. ``g2m_minus_s_score``).
    dea_vs_mean : bool
        ``False`` (default): all unique pairwise comparisons; keys ``'{cond}_vs_{ref}'``.
        When ``reference_condition`` is also given, only comparisons against that
        reference are computed (backwards-compatible single-reference mode).
        ``True``: each condition vs mean of all others; keys ``'{cond}_vs_others'``.
    recompute : bool
        ``False`` (default): reuse every stage whose outputs are current (same
        parameters, same upstream outputs, same report file). ``True``: rerun
        every stage.
    min_proteins_per_run : int
        Minimum protein groups per run; runs below threshold are removed.
    run_cut : str or None
        Data-driven cut on identified peptides per run, applied after
        ``min_proteins_per_run``. ``'smooth-min'``: drop runs below the
        density valley between the lowest (low-identification) mode and the
        next mode up (Gaussian KDE). ``'gmm'``: fit a two-component Gaussian mixture and
        drop runs below the point where the lower-identification component
        stops predominating (only when BIC prefers two components).
        ``'manual'``: a fixed threshold (``overrides={'qc': {'run_cut_threshold': N}}``).
        ``None`` (default): no cut. The metric (peptides or protein groups) and
        grouping (all runs, per condition, per batch) are qc parameters
        ``run_cut_metric`` / ``run_cut_by``. Diagnostics in
        ``stages/qc/run_cut_<method>.png`` and ``stages/qc/runs.csv``.
    pval_thresh : float
        P-value cutoff for DEA significance and GO gene selection.
    fc_range : tuple
        ``(min_abs_fc, max_abs_fc)`` window for selecting DE proteins.
    rscript : str
        Path to the ``Rscript`` executable used for limpa and GO enrichment.
        Defaults to ``'Rscript'`` (resolved via PATH). Pass an absolute path
        (e.g. ``'/usr/local/bin/Rscript'``) if the conda-env R lacks packages
        that are installed in a system R.

    channels : list or None
        Multiplexed reports only: channels to analyse (default: all found in
        ``Channel``). Their order sets the direction of channel contrasts
        (later over earlier, e.g. L, M, H gives ``H_vs_M``).
    sum_channels : list or None
        Channels to add together (unlogged, per precursor) into a
        total-protein report, analysed exactly like a label-free report under
        ``output_dir/total/`` — e.g. ``['M', 'H']`` for pulsed SILAC. A
        channel missing for a precursor counts as 0 and ``Channel.Q.Value``
        is not applied to the sum. ``None``: no total.
    normalize_channel : str or None
        Spike-in / reference channel. When set, precursor quantities are
        rebuilt from un-normalised ``Precursor.Quantity`` and every channel
        of a run is shifted by that run's offset in this channel only
        (:func:`proteomeio.processing.normalize_to_channel`). The channel is
        still quantified but left out of DE contrasts. ``None``: DIA-NN's
        ``Precursor.Normalised`` (its ``--channel-run-norm`` /
        ``--channel-spec-norm``) is used as-is.
    channel_qval : float
        ``Channel.Q.Value`` cutoff for the per-channel analysis.
    overrides : dict or None
        ``{stage: {param: value}}`` for any stage parameter listed by
        ``python process.py describe`` (e.g. ``{'qc': {'drop_duplicates': False}}``,
        ``{'explore': {'plots': ['pca', 'volcano']}}``).
    channel_contrasts : tuple
        Per-channel DE contrasts, any of ``'within'`` (conditions within a
        channel), ``'interaction'`` (change in a channel ratio between
        conditions) and ``'between'`` (channels within a condition). All are
        estimated from one joint limpa fit with the MS run as a blocking
        factor; channels act as an extra condition axis
        (``Condition = '{condition}_{channel}'``).
    turnover : dict or None
        ``{'new': 'H', 'old': 'M'}`` (either side may be a list of channels):
        compute fraction new = new / (new + old) per MS run and protein and
        fit ``1 - exp(-k t)`` per protein and condition. Requires a numeric
        ``time`` per run in ``run_metadata`` (one pulse time is enough);
        results go to ``output_dir/turnover/``. Only measured values are
        used: a run's fraction for a protein needs the protein observed in
        both the new and old channels of that run (``Channel.Q.Value``-passing,
        i.e. not limpa-imputed). Optional keys: ``'use_imputed': True`` to
        use limpa's complete (imputed) matrix instead; ``'min_points'``
        (default 3) runs with a measured fraction per protein/condition;
        ``'min_times'`` (default 1) distinct pulse times;
        ``'doubling_time'`` or ``'growth_rate'`` (float, or dict per
        condition; time units as ``time``; or ``'estimate'`` /
        ``'estimate_by_condition'`` to infer it from the lower edge of the
        turnover-rate distribution with
        :func:`proteomeio.processing.estimate_growth_rate`) to also derive steady-state
        degradation ``k_deg = k - ln2/doubling_time`` and synthesis
        ``k_syn = k * abundance(new + old)``
        (:func:`proteomeio.processing.turnover_rates`), compared between
        conditions with :func:`proteomeio.processing.compare_rates`.

    Returns
    -------
    dict
        **Multiplexed reports** (two or more channels in ``Channel``) return
        ``{'channels': <per-channel results, keys below plus 'samples'>,
        'total': <keys below> or None, 'turnover': dict or None,
        'channel_info': dict}``. Label-free reports return:

        ``pcadf_qc`` : pre-quantification QC matrix (``PG.MaxLFQ``-based, real
        NaNs) — diagnostic only, not used for DEA.
        ``pcadf`` : limpa-quantified protein matrix (natural log), uncorrected,
        feature-cut. Complete (no NaNs).
        ``se`` : per-cell standard errors matching ``pcadf``.
        ``corrected`` / ``corrected_se`` : batch/missingness-corrected versions
        of ``pcadf``/``se`` (uncertainty from the correction coefficients is
        propagated into ``corrected_se`` via :func:`propagate_batch_correction_se`).
        ``dea`` : ``dict[comparison_key, DataFrame]`` with standardised
        ``Coef.cond`` / ``P.value.cond`` / ``adj.P.Val.cond`` / ``SE.cond`` columns.
        ``go_results`` : ``dict[comparison_key, (up, down)]``.
        ``id_counts`` : identified protein groups / peptides per analysed run
        (with ``Batch``/``Condition``), as plotted in ``id_depth_box.png`` /
        ``id_depth_violin.png``.
        ``mds`` : ``dict['quantified_uncorrected' | 'quantified_corrected', DataFrame]``
        — SE-weighted MDS ("leading z-statistic") coordinates from
        :func:`proteomeio.processing.run_limpa_mds`, one per PCA panel.
        Empty if there are fewer than 3 runs.
        ``protein_genes`` : per-protein annotation/QC (``NPeptides``, ``PropObs``)
        from limpa's ``dpcQuant``.
        ``peptide_quant`` / ``peptide_se`` : precursor-level quantities/SEs from
        limpa's ``dpcImpute`` — not used elsewhere in this pipeline, provided for
        manual/ad-hoc per-precursor inspection.
    """
    config = build_config(
        report_path, run_metadata=run_metadata, batch_substrings=batch_substrings,
        condition_substrings=condition_substrings, reference_condition=reference_condition,
        contam_keywords=contam_keywords, rna_path=rna_path,
        remove_contaminants=remove_contaminants, contam_tag=contam_tag,
        feature_cut=feature_cut, go_analysis=go_analysis, go_method=go_method,
        go_organism=go_organism, go_ontology=go_ontology,
        missingness_covariate=missingness_covariate, extra_covariates=extra_covariates,
        dea_vs_mean=dea_vs_mean, min_proteins_per_run=min_proteins_per_run, run_cut=run_cut,
        pval_thresh=pval_thresh, fc_range=fc_range, channels=channels,
        sum_channels=sum_channels, normalize_channel=normalize_channel,
        channel_qval=channel_qval, channel_contrasts=channel_contrasts, turnover=turnover,
        overrides=overrides,
    )
    os.makedirs(output_dir, exist_ok=True)
    state = stages.run(output_dir, config=config, force=recompute, rscript=rscript)
    if state['state'] != 'done':
        bad = {k: v.get('error') for k, v in state['nodes'].items()
               if v.get('state') in ('failed', 'invalid', 'blocked')}
        raise stages.StageError(f'steps failed: {bad}')
    return load_results(output_dir)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_kv(pairs: list[str], name: str) -> dict:
    """Parse ['KEY=VALUE', ...] into a dict, raising on malformed entries."""
    result = {}
    for item in (pairs or []):
        if '=' not in item:
            raise argparse.ArgumentTypeError(
                f'--{name} entries must be KEY=VALUE, got: {item!r}'
            )
        k, v = item.split('=', 1)
        result[k] = v
    return result or None


def _parse_feature_cut(value: str) -> Union[bool, int]:
    lower = value.lower()
    if lower == 'true':
        return True
    if lower == 'false':
        return False
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f'--feature-cut must be true, false, or an integer; got: {value!r}'
        )


def _parse_growth(value: str):
    if value in ('estimate', 'estimate_by_condition'):
        return value
    return float(value)


def _parse_list(value: str) -> list:
    return [v.strip() for v in value.split(',') if v.strip()]


def _default(step_id, key):
    return next(f['default'] for f in opt.step(step_id)['fields'] if f['key'] == key)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Run the proteomeio pipeline on a DIA-NN report. '
                    '(Also: process.py run|status|check OUT, process.py describe.)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('report_path', help='Path to DIA-NN report (.parquet or .tsv)')
    p.add_argument('output_dir',  help='Output directory (stages/, analysis.json)')

    # Metadata
    p.add_argument('--metadata-csv', default=None, metavar='PATH',
                   help='CSV with columns run,batch,condition (one row per run), '
                        'plus optional numeric time (SILAC pulse duration). '
                        'Supersedes --batch/--condition substring flags.')
    p.add_argument('--batch', dest='batch', metavar='SUBSTR=LABEL',
                   action='append',
                   help='Batch substring mapping, e.g. --batch ms25dec31b=B1. '
                        'Repeat for multiple batches. Omit for single-batch mode.')
    p.add_argument('--condition', dest='condition', metavar='SUBSTR=LABEL',
                   action='append',
                   help='Condition substring mapping, e.g. --condition DMSO=DMSO. '
                        'Repeat for each condition.')
    p.add_argument('--reference-condition', default=None,
                   help='Reference condition for DEA (e.g. DMSO, Young).')
    p.add_argument('--contam-keywords', nargs='*', default=None, metavar='KW',
                   help='Run-name keywords to exclude as blanks/washes '
                        f'(default {" ".join(opt.DEFAULT_CONTAM_KEYWORDS)}).')
    p.add_argument('--contam-tag', default='auto', metavar='TAG',
                   help="Protein.Group substring identifying contaminants: auto, Cont_ "
                        "(0602_Universal_Contaminants.fasta) or cRAP (older camprotR "
                        "database).")
    p.add_argument('--rscript', default='Rscript', metavar='PATH',
                   help='Path to Rscript executable (default: resolve via PATH). '
                        'Use an absolute path if the active R lacks clusterProfiler.')
    p.add_argument('--rna-path', default=None,
                   help='Path to genes×samples RNA CSV for protein–RNA correlation.')

    # Toggles (--no-X disables step X)
    p.add_argument('--no-remove-contaminants',dest='remove_contaminants',action='store_false')
    p.add_argument('--no-go-analysis',       dest='go_analysis',        action='store_false')
    p.set_defaults(remove_contaminants=True, go_analysis=True)

    # Feature cut
    p.add_argument('--feature-cut', type=_parse_feature_cut, default=True,
                   metavar='true|false|N',
                   help='Feature cut: true=smooth-min, false=none, N=max missing runs.')

    # Method choices
    p.add_argument('--go-method', choices=['clusterprofiler-universe', 'gseapy'],
                   default='clusterprofiler-universe')
    p.add_argument('--organism', dest='go_organism', default=_default('enrich', 'go_organism'),
                   choices=opt.ORGANISMS, help='Organism for GO enrichment.')
    p.add_argument('--go-ontology', default=_default('enrich', 'go_ontology'),
                   choices=['BP', 'CC', 'MF', 'ALL'])

    # DEA / QC / GO thresholds
    p.add_argument('--no-missingness-covariate', dest='missingness_covariate',
                   action='store_false')
    p.add_argument('--dea-vs-mean', dest='dea_vs_mean', action='store_true', default=False,
                   help='Compare each condition to mean of all others (default: all pairwise).')
    p.add_argument('--recompute', dest='recompute', action='store_true', default=False,
                   help='Rerun every stage even if its outputs are current.')
    p.set_defaults(missingness_covariate=True)
    p.add_argument('--min-proteins-per-run', type=int,
                   default=_default('run_filter', 'min_proteins_per_run'))
    p.add_argument('--run-cut', choices=['none', *RUN_CUT_METHODS], default='none',
                   help='Cut low-identification runs: smooth-min (density valley), gmm '
                        '(2-component mixture crossover) or manual (--set '
                        'qc.run_cut_threshold=N).')
    p.add_argument('--pval-thresh', type=float, default=_default('enrich', 'pval_thresh'))
    p.add_argument('--fc-min', type=float, default=_default('enrich', 'fc_min'),
                   help='Minimum |log2FC| for DE gene selection.')
    p.add_argument('--fc-max', type=float, default=_default('enrich', 'fc_max'),
                   help='Maximum |log2FC| for DE gene selection.')
    p.add_argument('--set', dest='overrides', action='append', default=[],
                   metavar='STAGE.KEY=VALUE',
                   help='Any step parameter (see "process.py describe"), e.g. '
                        '--set run_cut.run_cut_by=condition, or STEP.skip=true. Lists are '
                        'space-separated.')

    # Multiplexed (SILAC / plexDIA) reports; ignored for label-free reports
    mx = p.add_argument_group('multiplexed reports (SILAC / plexDIA)')
    mx.add_argument('--channels', type=_parse_list, default=None, metavar='L,M,H',
                    help='Channels to analyse, in contrast order (default: all).')
    mx.add_argument('--sum-channels', type=_parse_list, default=None, metavar='M,H',
                    help='Channels added together into a total-protein analysis.')
    mx.add_argument('--normalize-channel', default=None, metavar='CH',
                    help='Spike-in channel used (alone) for run normalisation.')
    mx.add_argument('--channel-qvalue', dest='channel_qval', type=float,
                    default=_default('channel_split', 'channel_qval'),
                    help='Channel.Q.Value cutoff for the per-channel analysis.')
    mx.add_argument('--channel-contrasts', type=_parse_list,
                    default=_default('de_fit', 'channel_contrasts'),
                    metavar='within,interaction,between',
                    help='Per-channel DE contrast kinds.')
    mx.add_argument('--turnover-new', default=None, metavar='CH[,CH]',
                    help='New-protein channel(s) for turnover (needs a time column '
                         'in --metadata-csv).')
    mx.add_argument('--turnover-old', default=None, metavar='CH[,CH]',
                    help='Pre-existing-protein channel(s) for turnover.')
    mx.add_argument('--doubling-time', type=_parse_growth, default=None,
                    metavar='T|estimate|estimate_by_condition',
                    help='Cell doubling time (same units as time) for steady-state '
                         'synthesis/degradation rates from the turnover fits; '
                         '"estimate" infers it from the turnover-rate distribution.')
    mx.add_argument('--turnover-use-imputed', action='store_true', default=False,
                    help='Compute fraction new from limpa-imputed values too '
                         '(default: measured values only).')
    return p


def _parse_overrides(items):
    out = {}
    for item in items:
        key, sep, value = item.partition('=')
        sid, dot, param = key.partition('.')
        if not (sep and dot):
            raise argparse.ArgumentTypeError(f'--set expects STAGE.KEY=VALUE, got {item!r}')
        if sid == 'enabled' or sid in _V1_STAGES:
            out.setdefault(sid, {})[param] = value
            continue
        if param != 'skip' and not any(f['key'] == param for f in opt.step(sid)['fields']):
            raise argparse.ArgumentTypeError(f'--set: {sid} has no parameter {param!r}')
        out.setdefault(sid, {})[param] = (value.lower() in ('1', 'true', 'yes')
                                          if param == 'skip' else value)
    return out


def _legacy_main(argv):
    parser = _build_parser()
    args = parser.parse_args(argv)
    if bool(args.turnover_new) != bool(args.turnover_old):
        parser.error('--turnover-new and --turnover-old must be given together')
    turnover = ({'new': _parse_list(args.turnover_new), 'old': _parse_list(args.turnover_old),
                 'use_imputed': args.turnover_use_imputed,
                 'doubling_time': args.doubling_time}
                if args.turnover_new else None)
    run_metadata = None
    if args.metadata_csv:
        run_metadata = pd.read_csv(args.metadata_csv)
        run_metadata.columns = [c.lower() for c in run_metadata.columns]
    try:
        overrides = _parse_overrides(args.overrides)
    except (argparse.ArgumentTypeError, ValueError) as e:
        parser.error(str(e))
    results = run_pipeline(
        args.report_path, args.output_dir,
        run_metadata=run_metadata,
        batch_substrings=_parse_kv(args.batch, 'batch'),
        condition_substrings=_parse_kv(args.condition, 'condition'),
        reference_condition=args.reference_condition,
        contam_keywords=args.contam_keywords, rna_path=args.rna_path,
        remove_contaminants=args.remove_contaminants, contam_tag=args.contam_tag,
        feature_cut=args.feature_cut, go_analysis=args.go_analysis, go_method=args.go_method,
        go_organism=args.go_organism, go_ontology=args.go_ontology,
        missingness_covariate=args.missingness_covariate, dea_vs_mean=args.dea_vs_mean,
        recompute=args.recompute, min_proteins_per_run=args.min_proteins_per_run,
        run_cut=None if args.run_cut == 'none' else args.run_cut,
        pval_thresh=args.pval_thresh, fc_range=(args.fc_min, args.fc_max),
        rscript=args.rscript, channels=args.channels, sum_channels=args.sum_channels,
        normalize_channel=args.normalize_channel, channel_qval=args.channel_qval,
        channel_contrasts=tuple(args.channel_contrasts), turnover=turnover,
        overrides=overrides,
    )

    def _summary(res, label=''):
        print(f'\n--- Results summary{label} ---')
        print(f'Proteins (pcadf):   {res["pcadf"].shape[1]}')
        print(f'Runs:               {res["pcadf"].shape[0]}')
        for cond, ldf in res['dea'].items():
            print(f'DEA ({cond}): {len(ldf)} proteins tested')
        for cond, (up, down) in res['go_results'].items():
            print(f'GO ({cond}): {len(up)} up, {len(down)} down terms')

    if 'channel_info' in results:
        _summary(results['channels'], ' (per channel)')
        if results['total'] is not None:
            _summary(results['total'], ' (total)')
        if results['turnover'] is not None:
            fits = results['turnover']['fits']
            print(f'\nTurnover: k fitted for {fits["k"].notna().sum()} protein x condition')
    else:
        _summary(results)
    return 0


def _run_main(argv):
    p = argparse.ArgumentParser(prog='process.py run',
                                description='Run the stages of the analysis in OUT '
                                            '(OUT/analysis.json).')
    p.add_argument('out')
    p.add_argument('--nodes', type=_parse_list, default=None, metavar='A,B',
                   help='Run these nodes (and their plots) even if current; what they read '
                        'that is not current runs first.')
    p.add_argument('--stages', type=_parse_list, default=None, metavar='STEP,...',
                   help='As --nodes, for every node of these steps.')
    p.add_argument('--through', default=None, metavar='NODE',
                   help='Run what is not current up to and including NODE.')
    p.add_argument('--force', action='store_true', help='Rerun every node in the plan.')
    p.add_argument('--adapt', action='store_true',
                   help='Switch to the multiplexed workflow if the report turns out to be '
                        'multiplexed.')
    p.add_argument('--rscript', default='Rscript', metavar='PATH')
    a = p.parse_args(argv)
    try:
        state = stages.run(a.out, nodes=a.nodes, stages=a.stages, through=a.through,
                           force=a.force, rscript=a.rscript, adapt=a.adapt)
    except (stages.StageError, ValueError) as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 1
    return 0 if state['state'] == 'done' else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'run':
        return _run_main(argv[1:])
    if argv and argv[0] in ('status', 'check', 'describe', 'migrate', 'gc', 'template'):
        return opt.main(argv)
    return _legacy_main(argv)


if __name__ == '__main__':
    sys.exit(main())
