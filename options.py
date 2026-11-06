"""
proteomeio.options
==================
The analysis as a sequence of stages: their parameters (one place for the
pipeline, the command line and the autodiann UI form), the analysis config
that holds them, and stage keys / status.

Standard library only, so it runs anywhere (the UI runs it on a cluster login
node): ``python options.py describe`` prints the spec as JSON, ``python
options.py status OUT`` the state of every stage of the analysis in OUT,
``python options.py check OUT`` validates OUT/analysis.json.

A stage's outputs depend only on its own parameters and the outputs of the
stages it reads (``deps``). Its *key* hashes exactly those (plus the size and
mtime of any input file a parameter names), so a stage whose key matches the
one recorded with its outputs is current, and changing a parameter makes that
stage and everything downstream of it stale — nothing else.

Config (``OUT/analysis.json``)::

    {"version": 1,
     "stages":  {"load": {"report": "/x/report.parquet", ...}, "qc": {...}, ...},
     "enabled": {"go": true, "rna": false, "turnover": false}}

Missing parameters take their defaults; ``enabled`` only applies to optional
stages.
"""
import hashlib
import json
import os
import sys

CONFIG_FILE = 'analysis.json'
STAGES_DIR = 'stages'
RUN_FILE = 'run.json'          # stages/run.json: the current / last run
RECORD_FILE = 'stage.json'     # stages/<id>/stage.json: one finished stage
CONFIG_VERSION = 1

DEFAULT_CONTAM_KEYWORDS = ['Buffer', 'Chromacare', 'HeLa']
ORGANISMS = ['hsapiens', 'mmusculus', 'rnorvegicus', 'drerio', 'dmelanogaster', 'celegans']

# Field types: bool, int, float, text, list (of words), enum, multi (subset of
# choices), path (an input file: its size/mtime enter the stage key),
# condition (a condition label), samples (the per-run table), mapping (dict;
# API only). "optional": blank allowed (None). "when": {key: value or [values]}
# shows the field only then (it is still a parameter). "advanced": folded away
# in the UI. "multiplex": only meaningful for multiplexed reports. "hidden":
# not shown in the UI (Python API / command line only).
#
# "code" is a per-stage version: bump it when a stage's computation changes so
# outputs written by older code are recognised as stale.
STAGES = [
    {'id': 'load', 'title': 'Load and clean', 'deps': [], 'code': 1,
     'desc': 'Read the DIA-NN report, drop runs by name, apply the precursor and library '
             'q-value filters and remove contaminants. Counts identifications per run and '
             'flags duplicate runs (identical report content).',
     'fields': [
         {'key': 'report', 'label': 'DIA-NN report', 'type': 'path', 'default': '',
          'help': 'report.parquet (or .tsv).'},
         {'key': 'contam_keywords', 'label': 'Exclude runs whose names contain',
          'type': 'list', 'default': DEFAULT_CONTAM_KEYWORDS,
          'help': 'Blanks and washes. Clear it to keep every run.'},
         {'key': 'remove_contaminants', 'label': 'Remove contaminant protein groups',
          'type': 'bool', 'default': True,
          'help': 'Also removes protein groups sharing precursors with contaminants.'},
         {'key': 'contam_tag', 'label': 'Contaminant tag', 'type': 'enum', 'default': 'auto',
          'choices': ['auto', 'Cont_', 'cRAP'], 'when': {'remove_contaminants': True},
          'help': 'auto detects Cont_ (0602_Universal_Contaminants) or cRAP; must match '
                  'the search FASTA.'},
         {'key': 'qval', 'label': 'Precursor Q.Value cutoff', 'type': 'float',
          'default': 0.05, 'advanced': True,
          'help': 'Rows kept in the cleaned report (limpa applies its own 0.01 when '
                  'quantifying).'},
         {'key': 'lib_pg_qval', 'label': 'Lib.PG.Q.Value cutoff', 'type': 'float',
          'default': 0.01, 'advanced': True},
         {'key': 'id_qval', 'label': 'Q-value cutoff for identification counts',
          'type': 'float', 'default': 0.01, 'advanced': True,
          'help': 'Q.Value and PG.Q.Value cutoff when counting peptides and protein '
                  'groups per run (run QC, ID depth plots).'},
         {'key': 'channels', 'label': 'Channels to analyse, in contrast order', 'type': 'list',
          'default': [], 'multiplex': True, 'placeholder': 'all',
          'help': 'Blank: every channel in the report.'},
         {'key': 'sum_channels', 'label': 'Sum into a total-protein analysis', 'type': 'list',
          'default': [], 'multiplex': True, 'placeholder': 'e.g. M H'},
         {'key': 'normalize_channel', 'label': 'Normalise on spike-in channel', 'type': 'text',
          'default': '', 'multiplex': True},
         {'key': 'channel_qval', 'label': 'Channel.Q.Value cutoff', 'type': 'float',
          'default': 0.01, 'multiplex': True},
     ]},
    {'id': 'qc', 'title': 'Run QC', 'deps': ['load'], 'code': 1,
     'desc': 'Sample metadata and which runs go forward: excluded samples, duplicate runs, '
             'the minimum protein count and an optional data-driven cut on identifications '
             'per run. Per-run overrides take precedence over every filter.',
     'fields': [
         {'key': 'samples', 'label': 'Samples', 'type': 'samples', 'default': None,
          'optional': True,
          'help': 'One row per run: include, condition, batch (and pulse time for '
                  'turnover). Blank: every run, one batch, no conditions.'},
         {'key': 'batch_substrings', 'type': 'mapping', 'default': None, 'optional': True,
          'hidden': True},
         {'key': 'condition_substrings', 'type': 'mapping', 'default': None, 'optional': True,
          'hidden': True},
         {'key': 'drop_duplicates', 'label': 'Drop duplicate runs', 'type': 'bool',
          'default': True,
          'help': 'Runs whose precursors and quantities are identical to another run '
                  '(the same acquisition under two names); the first name is kept.'},
         {'key': 'min_proteins_per_run', 'label': 'Minimum proteins per run', 'type': 'int',
          'default': 2000,
          'help': 'Quantified protein groups (PG.MaxLFQ); multiplexed runs pass on their '
                  'best channel.'},
         {'key': 'run_cut', 'label': 'Cut low-identification runs', 'type': 'enum',
          'default': 'none', 'choices': ['none', 'smooth-min', 'gmm', 'manual'],
          'labels': {'none': 'No', 'smooth-min': 'Smooth-min (density valley)',
                     'gmm': 'Gaussian mixture (2 components)',
                     'manual': 'Manual threshold'},
          'help': 'Smooth-min cuts at the density valley above the lowest mode; the mixture '
                  'where the lower-identification component stops predominating (only when '
                  'BIC prefers two components).'},
         {'key': 'run_cut_metric', 'label': 'Run cut metric', 'type': 'enum',
          'default': 'n_peptides', 'choices': ['n_peptides', 'n_protein_groups'],
          'labels': {'n_peptides': 'Peptides per run', 'n_protein_groups': 'Protein groups per run'},
          'when': {'run_cut': ['smooth-min', 'gmm', 'manual']}},
         {'key': 'run_cut_by', 'label': 'Run cut computed', 'type': 'enum', 'default': 'all',
          'choices': ['all', 'condition', 'batch'],
          'labels': {'all': 'Over all runs', 'condition': 'Within each condition',
                     'batch': 'Within each batch'},
          'when': {'run_cut': ['smooth-min', 'gmm', 'manual']},
          'help': 'Within groups when conditions or batches differ in depth by design.'},
         {'key': 'run_cut_threshold', 'label': 'Drop runs below', 'type': 'float',
          'default': None, 'optional': True, 'when': {'run_cut': 'manual'}},
         {'key': 'run_cut_bw', 'label': 'Smooth-min KDE bandwidth', 'type': 'float',
          'default': None, 'optional': True, 'advanced': True,
          'when': {'run_cut': 'smooth-min'},
          'help': "scipy gaussian_kde bw_method factor; blank uses Scott's rule."},
         {'key': 'force_keep', 'label': 'Always keep runs', 'type': 'list', 'default': [],
          'advanced': True, 'help': 'Overrides every filter, including an unticked sample.'},
         {'key': 'force_drop', 'label': 'Always drop runs', 'type': 'list', 'default': [],
          'advanced': True},
     ]},
    {'id': 'features', 'title': 'Feature cut', 'deps': ['qc'], 'code': 1,
     'desc': 'Which proteins are reported. Quantification and DE always use every '
             'QC-passed protein; this only filters what later stages show and test for GO.',
     'fields': [
         {'key': 'feature_cut_mode', 'label': 'Method', 'type': 'enum', 'default': 'smooth-min',
          'choices': ['smooth-min', 'max-missing', 'none'],
          'labels': {'smooth-min': 'Smooth-min (variance vs missingness)',
                     'max-missing': 'Maximum missing runs', 'none': 'Keep every protein'}},
         {'key': 'feature_cut_n', 'label': 'Drop proteins missing in more than N runs',
          'type': 'int', 'default': 20, 'when': {'feature_cut_mode': 'max-missing'}},
         {'key': 'smooth_sigma', 'label': 'Smoothing sigma', 'type': 'float', 'default': 10.0,
          'advanced': True, 'when': {'feature_cut_mode': 'smooth-min'},
          'help': 'Gaussian smoothing of the max-variance curve, in missing-run units.'},
     ]},
    {'id': 'quant', 'title': 'Quantification (limpa)', 'deps': ['qc'], 'code': 1,
     'desc': 'limpa dpc / dpcQuant on every QC-passed run and protein: a complete protein '
             'matrix with standard errors, no separate imputation.',
     'fields': []},
    {'id': 'dea', 'title': 'Differential abundance (limpa dpcDE)', 'deps': ['qc', 'quant'],
     'code': 1,
     'desc': 'Needs at least two conditions. Batch, missingness and extra covariates are in '
             'the same fit, and are regressed out of the corrected matrix.',
     'fields': [
         {'key': 'dea_scheme', 'label': 'Comparisons', 'type': 'enum', 'default': 'pairwise',
          'choices': ['pairwise', 'reference', 'vs-mean'],
          'labels': {'pairwise': 'All pairs', 'reference': 'Each vs a reference',
                     'vs-mean': 'Each vs mean of the others'}},
         {'key': 'reference_condition', 'label': 'Reference condition', 'type': 'condition',
          'default': '', 'when': {'dea_scheme': 'reference'}},
         {'key': 'missingness_covariate', 'label': 'Global missingness covariate',
          'type': 'bool', 'default': True},
         {'key': 'covariates_csv', 'label': 'Extra covariates (CSV)', 'type': 'path',
          'default': '', 'optional': True, 'advanced': True,
          'help': 'Column run plus one numeric column per covariate (e.g. a cell-cycle '
                  'score); each becomes a design term.'},
         {'key': 'extra_covariates', 'type': 'mapping', 'default': None, 'optional': True,
          'hidden': True},
         {'key': 'channel_contrasts', 'label': 'Channel contrasts', 'type': 'multi',
          'default': ['within', 'interaction', 'between'],
          'choices': ['within', 'interaction', 'between'], 'multiplex': True},
     ]},
    {'id': 'explore', 'title': 'PCA, MDS, ID depth and volcano plots',
     'deps': ['load', 'qc', 'features', 'quant', 'dea'], 'code': 1,
     'desc': 'PCA and SE-weighted MDS before and after correction, identified protein groups '
             'and peptides per run by condition, and a volcano plot per comparison.',
     'fields': [
         {'key': 'plots', 'label': 'Plots', 'type': 'multi',
          'default': ['pca', 'mds', 'id_depth', 'volcano'],
          'choices': ['pca', 'mds', 'id_depth', 'volcano'],
          'labels': {'pca': 'PCA', 'mds': 'SE-weighted MDS', 'id_depth': 'ID depth',
                     'volcano': 'Volcano'}},
         {'key': 'mds_top', 'label': 'MDS: top proteins per pair', 'type': 'int',
          'default': 500, 'advanced': True},
         {'key': 'volcano_xlim', 'label': 'Volcano |log FC| axis limit', 'type': 'float',
          'default': 4.0, 'advanced': True},
         {'key': 'volcano_ylim', 'label': 'Volcano -log10 p axis limit', 'type': 'float',
          'default': 25.0, 'advanced': True},
     ]},
    {'id': 'go', 'title': 'GO enrichment', 'deps': ['qc', 'features', 'dea'], 'code': 1,
     'optional': True, 'default_on': True,
     'fields': [
         {'key': 'go_method', 'label': 'Method', 'type': 'enum',
          'default': 'clusterprofiler-universe', 'choices': ['clusterprofiler-universe', 'gseapy']},
         {'key': 'go_organism', 'label': 'Organism', 'type': 'enum', 'default': 'hsapiens',
          'choices': ORGANISMS},
         {'key': 'go_ontology', 'label': 'Ontology', 'type': 'enum', 'default': 'BP',
          'choices': ['BP', 'CC', 'MF', 'ALL']},
         {'key': 'pval_thresh', 'label': 'P-value threshold', 'type': 'float', 'default': 0.01},
         {'key': 'fc_min', 'label': 'Min |log2 FC| for GO input', 'type': 'float', 'default': 1.0},
         {'key': 'fc_max', 'label': 'Max |log2 FC| for GO input', 'type': 'float', 'default': 6.0},
     ]},
    {'id': 'rna', 'title': 'RNA-protein correlation', 'deps': ['features', 'dea'], 'code': 1,
     'optional': True, 'default_on': False,
     'fields': [
         {'key': 'rna_path', 'label': 'RNA table (genes x samples CSV)', 'type': 'path',
          'default': ''},
     ]},
    {'id': 'turnover', 'title': 'Turnover (pulsed SILAC)',
     'deps': ['qc', 'features', 'quant', 'dea'], 'code': 1,
     'optional': True, 'default_on': False, 'multiplex': True,
     'desc': 'Fraction new and turnover rates from the per-channel analysis; needs a pulse '
             'time for every run (samples table).',
     'fields': [
         {'key': 'turnover_new', 'label': 'New-protein channel(s)', 'type': 'list',
          'default': ['H']},
         {'key': 'turnover_old', 'label': 'Pre-existing channel(s)', 'type': 'list',
          'default': ['M']},
         {'key': 'doubling_time', 'label': 'Doubling time', 'type': 'text', 'default': '',
          'placeholder': 'number, estimate or estimate_by_condition',
          'help': 'Same units as time. Enables synthesis/degradation rates.'},
         {'key': 'turnover_use_imputed', 'label': 'Use limpa-imputed values', 'type': 'bool',
          'default': False},
         {'key': 'pval_thresh', 'label': 'P-value threshold', 'type': 'float', 'default': 0.01},
         {'key': 'min_points', 'label': 'Min runs per protein and condition', 'type': 'int',
          'default': 3, 'advanced': True},
         {'key': 'min_times', 'label': 'Min distinct pulse times', 'type': 'int',
          'default': 1, 'advanced': True},
     ]},
]

STAGE_IDS = [s['id'] for s in STAGES]
_BY_ID = {s['id']: s for s in STAGES}


def stage(stage_id):
    try:
        return _BY_ID[stage_id]
    except KeyError:
        raise ValueError(f'unknown stage {stage_id!r} (stages: {", ".join(STAGE_IDS)})')


def describe():
    """The spec as JSON-able data (for the UI form)."""
    return {'version': CONFIG_VERSION, 'stages': STAGES, 'defaults': defaults()}


def defaults():
    return {'version': CONFIG_VERSION,
            'stages': {s['id']: {f['key']: f['default'] for f in s['fields']} for s in STAGES},
            'enabled': {s['id']: s.get('default_on', True) for s in STAGES if s.get('optional')}}


# ---------------------------------------------------------------------------
# Resolving a config: defaults filled in, values coerced and checked
# ---------------------------------------------------------------------------

def _words(v):
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [str(x).strip() for x in v if str(x).strip()]
    return str(v).replace(',', ' ').split()


def _coerce(f, v, where):
    t = f['type']
    blank = v is None or (isinstance(v, str) and not v.strip())
    if blank and t not in ('list', 'multi', 'bool', 'text', 'condition', 'path'):
        if f.get('optional'):
            return None
        raise ValueError(f'{where}: a value is required')
    if t == 'bool':
        if isinstance(v, bool):
            return v
        if str(v).strip().lower() in ('true', '1', 'yes', 'on'):
            return True
        if str(v).strip().lower() in ('false', '0', 'no', 'off', '', 'none'):
            return False
        raise ValueError(f'{where}: expected true/false, got {v!r}')
    if t in ('int', 'float'):
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise ValueError(f'{where}: must be a number (got {v!r})')
        if t == 'int':
            if x != int(x):
                raise ValueError(f'{where}: must be a whole number (got {v!r})')
            return int(x)
        return x
    if t in ('text', 'condition', 'path'):
        return '' if v is None else str(v).strip()
    if t == 'enum':
        v = str(v).strip()
        if v not in f['choices']:
            raise ValueError(f'{where}: {v!r} is not one of {", ".join(f["choices"])}')
        return v
    if t == 'list':
        return _words(v)
    if t == 'multi':
        got = _words(v)
        bad = [x for x in got if x not in f['choices']]
        if bad:
            raise ValueError(f'{where}: {", ".join(bad)} not among {", ".join(f["choices"])}')
        return [c for c in f['choices'] if c in got]
    if t == 'mapping':
        if not isinstance(v, dict):
            raise ValueError(f'{where}: expected a mapping')
        return {str(k): v[k] for k in sorted(v)}
    if t == 'samples':
        return _coerce_samples(v, where)
    raise ValueError(f'{where}: unknown field type {t!r}')


def _coerce_samples(rows, where):
    if not isinstance(rows, list):
        raise ValueError(f'{where}: expected a list of runs')
    out, seen = [], set()
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or not str(r.get('run') or '').strip():
            raise ValueError(f'{where}: row {i + 1} has no run name')
        run = str(r['run']).strip()
        if run in seen:
            raise ValueError(f'{where}: run {run!r} is listed twice')
        seen.add(run)
        t = r.get('time')
        if t is not None and str(t).strip() != '':
            try:
                t = float(t)
            except (TypeError, ValueError):
                raise ValueError(f'{where}: time for {run!r} must be a number (got {t!r})')
        else:
            t = None
        out.append({'run': run,
                    'include': _coerce({'type': 'bool'}, r.get('include', True), where),
                    'batch': str(r.get('batch') or 'all').strip() or 'all',
                    'condition': str(r.get('condition') or 'unknown').strip() or 'unknown',
                    'time': t})
    return out


def resolve(config):
    """Full parameters per stage and the enabled set, checked.

    Returns ``{'stages': {id: params}, 'enabled': {id: bool}}``. Raises
    ValueError naming the stage and parameter on any problem.
    """
    config = config or {}
    if config.get('version', CONFIG_VERSION) != CONFIG_VERSION:
        raise ValueError(f'config version {config.get("version")} is not supported '
                         f'(this proteomeio reads version {CONFIG_VERSION})')
    given = config.get('stages') or {}
    unknown = sorted(set(given) - set(STAGE_IDS))
    if unknown:
        raise ValueError(f'unknown stage(s) in config: {", ".join(unknown)}')
    out = {}
    for s in STAGES:
        g = given.get(s['id']) or {}
        keys = {f['key'] for f in s['fields']}
        extra = sorted(set(g) - keys)
        if extra:
            raise ValueError(f'{s["id"]}: unknown parameter(s) {", ".join(extra)}')
        out[s['id']] = {f['key']: _coerce(f, g.get(f['key'], f['default']),
                                         f'{s["id"]}.{f["key"]}')
                        for f in s['fields']}
    enabled = {s['id']: s.get('default_on', True) for s in STAGES if s.get('optional')}
    for k, v in (config.get('enabled') or {}).items():
        if k not in enabled:
            raise ValueError(f'enabled: {k!r} is not an optional stage')
        enabled[k] = bool(v)
    _check(out, enabled)
    return {'stages': out, 'enabled': enabled}


def _check(p, enabled):
    if not p['load']['report']:
        raise ValueError('load.report: choose the DIA-NN report')
    qc = p['qc']
    if qc['run_cut'] == 'manual' and qc['run_cut_threshold'] is None:
        raise ValueError('qc.run_cut_threshold: give the threshold for a manual run cut')
    if qc['samples'] is not None and (qc['batch_substrings'] or qc['condition_substrings']):
        raise ValueError('qc: give samples or substring mappings, not both')
    if qc['samples'] is not None and not any(r['include'] for r in qc['samples']) \
            and not qc['force_keep']:
        raise ValueError('qc.samples: no runs are included')
    d = p['dea']
    if d['dea_scheme'] == 'reference' and not d['reference_condition']:
        raise ValueError('dea.reference_condition: choose a reference condition, or '
                         'another comparison scheme')
    if d['covariates_csv'] and d['extra_covariates']:
        raise ValueError('dea: give a covariates CSV or extra_covariates, not both')
    if enabled.get('rna') and not p['rna']['rna_path']:
        raise ValueError('rna.rna_path: RNA correlation is on but no RNA table is set')
    t = p['turnover']
    if enabled.get('turnover'):
        if not (t['turnover_new'] and t['turnover_old']):
            raise ValueError('turnover: give both new and pre-existing channels')
        dt = t['doubling_time']
        if dt and dt not in ('estimate', 'estimate_by_condition'):
            try:
                float(dt)
            except ValueError:
                raise ValueError(f'turnover.doubling_time: {dt!r} is not a number, '
                                 '"estimate" or "estimate_by_condition"')
        if qc['samples'] is not None:
            missing = [r['run'] for r in qc['samples'] if r['include'] and r['time'] is None]
            if missing:
                raise ValueError(f'qc.samples: turnover needs a pulse time for every run '
                                 f'({missing[0]}{" and others" if len(missing) > 1 else ""})')


# ---------------------------------------------------------------------------
# Stage keys and status
# ---------------------------------------------------------------------------

def _file_stamp(path):
    try:
        st = os.stat(path)
        return [st.st_size, int(st.st_mtime)]
    except OSError:
        return None


def stage_key(stage_id, params, dep_keys):
    """Hash of everything a stage's outputs depend on."""
    s = stage(stage_id)
    files = {f['key']: _file_stamp(params[f['key']])
             for f in s['fields'] if f['type'] == 'path' and params.get(f['key'])}
    blob = json.dumps({'stage': stage_id, 'code': s['code'], 'params': params,
                       'files': files, 'deps': {d: dep_keys[d] for d in s['deps']}},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def stage_dir(out, stage_id):
    return os.path.join(out, STAGES_DIR, stage_id)


def read_json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def write_json(path, obj):
    tmp = f'{path}.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=str)
        fh.write('\n')
    os.replace(tmp, path)


def record(out, stage_id):
    """The record written with a stage's outputs, or None."""
    return read_json(os.path.join(stage_dir(out, stage_id), RECORD_FILE))


def applicable(stage_id, enabled, multiplexed):
    """(applies, reason). multiplexed: True/False, None while unknown."""
    s = stage(stage_id)
    if s.get('optional') and not enabled.get(stage_id):
        return False, 'off'
    if s.get('multiplex') and multiplexed is False:
        return False, 'label-free report'
    return True, ''


def keys(resolved, out=None):
    """Current key of every stage, in order."""
    k = {}
    for s in STAGES:
        k[s['id']] = stage_key(s['id'], resolved['stages'][s['id']], k)
    return k


def _diff(old, new):
    return sorted(k for k in set(old or {}) | set(new or {})
                  if (old or {}).get(k) != (new or {}).get(k))


def status(out, config=None):
    """State of every stage for the analysis in *out*.

    Per stage: ``state`` is ``current`` (outputs match the config), ``stale``
    (outputs from other parameters or upstream outputs; ``changed`` and
    ``upstream`` say which), ``missing`` (never run), ``off`` / ``n/a`` (not
    applicable), or ``running`` / ``failed`` from the last run. ``record`` is
    the finished stage's record (summary, manifest), even when stale.
    """
    if config is None:
        config = read_json(os.path.join(out, CONFIG_FILE))
    if config is None:
        return {'config': None, 'error': f'no {CONFIG_FILE} in {out}', 'stages': [],
                'run': read_json(os.path.join(out, STAGES_DIR, RUN_FILE))}
    try:
        resolved = resolve(config)
    except ValueError as e:
        return {'config': config, 'error': str(e), 'stages': [],
                'run': read_json(os.path.join(out, STAGES_DIR, RUN_FILE))}
    k = keys(resolved)
    run = read_json(os.path.join(out, STAGES_DIR, RUN_FILE)) or {}
    load_rec = record(out, 'load')
    mx = (load_rec or {}).get('summary', {}).get('multiplexed') if load_rec else None
    rows, state_of = [], {}
    for s in STAGES:
        sid = s['id']
        rec = record(out, sid)
        ok, why = applicable(sid, resolved['enabled'], mx)
        params = resolved['stages'][sid]
        if not ok:
            state = why if why == 'off' else 'n/a'
        elif rec is None:
            state = 'missing'
        elif rec.get('key') == k[sid]:
            state = 'current'
        else:
            state = 'stale'
        changed = _diff(rec.get('params'), params) if rec else []
        upstream = [d for d in s['deps']
                    if rec and (rec.get('deps') or {}).get(d) != k[d]]
        attempt = (run.get('stages') or {}).get(sid) or {}
        if ok and attempt.get('key') == k[sid] and attempt.get('state') in ('running', 'failed'):
            state = attempt['state']
        state_of[sid] = state
        rows.append({'id': sid, 'state': state, 'key': k[sid], 'changed': changed,
                     'upstream': upstream, 'record': rec, 'attempt': attempt})
    return {'config': config, 'error': '', 'stages': rows, 'run': run, 'multiplexed': mx}


def upstream_closure(stage_ids):
    """stage_ids plus every stage they (transitively) read, in pipeline order."""
    need = set(stage_ids)
    for s in reversed(STAGES):
        if s['id'] in need:
            need.update(s['deps'])
    return [sid for sid in STAGE_IDS if sid in need]


def main(argv):
    import argparse
    p = argparse.ArgumentParser(description='proteomeio analysis spec and status.')
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('describe', help='print the stage spec as JSON')
    for name in ('status', 'check'):
        sp = sub.add_parser(name)
        sp.add_argument('out', help='analysis folder (holds analysis.json)')
    a = p.parse_args(argv)
    if a.cmd == 'describe':
        print(json.dumps(describe()))
        return 0
    if a.cmd == 'status':
        print(json.dumps(status(a.out), default=str))
        return 0
    cfg = read_json(os.path.join(a.out, CONFIG_FILE))
    if cfg is None:
        print(f'no readable {CONFIG_FILE} in {a.out}', file=sys.stderr)
        return 1
    try:
        resolve(cfg)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 1
    print('ok')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
