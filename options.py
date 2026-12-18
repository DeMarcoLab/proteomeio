"""
proteomeio.options
==================
The analysis as a tree of steps: the step catalog (parameters, what each
step reads and provides; one place for the pipeline, the command line and the
autodiann UI), the analysis config that holds the tree, and node keys /
status.

Standard library only, so it runs anywhere (the UI runs it on a cluster login
node)::

    python options.py describe          the step catalog and templates as JSON
    python options.py status OUT        the state of every node in OUT
    python options.py check OUT         validate OUT/analysis.json
    python options.py migrate OUT       a version-1 config of OUT as version 2
    python options.py gc OUT [--legacy] delete outputs no node refers to

The tree
--------
A *node* is one step with its parameters. A node's children continue the
analysis from it; two children are two *branches* (e.g. the same data with
two run cuts). *Plot* nodes hang off a data node, have no children and never
branch the analysis.

Steps exchange *artifacts* (``clean``: the filtered precursor report,
``runs``: run decisions, ``quant``: the protein matrix, ...). A node reads
each artifact it needs from its nearest ancestor (a plot node: from its data
node or above) that provides it. Skipped nodes, and multiplex-only steps on a
label-free report, provide nothing, so the data passes through them.

A node's *key* hashes its step, the step's code version, its parameters (and
the size / mtime of any file a parameter names) and the keys of the nodes it
reads. Its outputs live in ``OUT/nodes/<step>/<key>/``, so a node is current
when that folder exists, two branches with identical upstream nodes share
those outputs, and editing a node makes it and everything reading from it
stale — nothing else.

Config (``OUT/analysis.json``)::

    {"version": 2,
     "nodes": {"n1": {"step": "read", "parent": null,
                      "params": {"report": "/x/report.parquet"}},
               "n2": {"step": "precursor_filter", "parent": "n1", "params": {}},
               "p1": {"step": "plot_pca", "parent": "n9", "params": {}, "skip": false},
               ...},
     "order": ["n1", "n2", ...],      sibling order (optional)
     "ui": {"hidden": [], ...}}       the UI's own state (not part of any key)

Missing parameters take their defaults. Version-1 configs (one parameter set
per stage) are converted with :func:`migrate_v1`.
"""
import hashlib
import json
import os
import re
import shutil
import sys

CONFIG_FILE = 'analysis.json'
NODES_DIR = 'nodes'
RUN_FILE = 'run.json'          # nodes/run.json: the current / last run
INDEX_FILE = 'index.json'      # nodes/index.json: last finished key of every node
RECORD_FILE = 'stage.json'     # nodes/<step>/<key>/stage.json: one finished node
LEGACY_DIR = 'stages'          # version-1 outputs (stages/<id>/stage.json)
CONFIG_VERSION = 2

DEFAULT_CONTAM_KEYWORDS = ['Buffer', 'Chromacare', 'HeLa']
ORGANISMS = ['hsapiens', 'mmusculus', 'rnorvegicus', 'drerio', 'dmelanogaster', 'celegans']
TAXIDS = {'hsapiens': 9606, 'mmusculus': 10090, 'rnorvegicus': 10116, 'drerio': 7955,
          'dmelanogaster': 7227, 'celegans': 6239}
NODE_ID = re.compile(r'[a-z0-9_]{1,32}')

# Field types: bool, int, float, text, list (of words), lines (one entry per
# line), enum, multi (subset of choices), path (an input file: its size/mtime
# enter the node key), condition (a condition label), samples (the per-run
# table), rna_samples (the RNA table's per-sample table), mapping (dict; API
# only). "optional": blank allowed (None). "when":
# {key: value or [values]} shows the field only then (it is still a
# parameter). "advanced": folded away in the UI. "hidden": not shown in the UI.
# "key_default": left out of the node key while at its default (for fields
# added to an existing step, so earlier nodes don't all turn stale).
#
# Steps: "kind" data or plot. "needs": artifacts read from ancestors;
# "optional" ones may be absent. "provides": artifacts this step makes.
# "skip": "required" (can't be skipped), "identity" (skipping passes the data
# through unchanged), "off" (skipping just leaves its results out). "multiplex":
# applies to multiplexed (SILAC / plexDIA) reports only. "stream": channels:
# only on the per-channel stream. "follow": steps the UI chains below this one
# (with their default plots) when it is added. "short": the one-line node description
# ({key} = the parameter's value). "code": bump when the computation changes
# so outputs written by older code are recognised as stale. Plot steps:
# "icon" (a few characters) and "attach" (default parent steps in templates).

_RUN_CUT_LABELS = {'smooth-min': 'Smooth-min (density valley)',
                   'gmm': 'Gaussian mixture (2 components)', 'manual': 'Manual threshold'}

STEPS = [
    # -- report ---------------------------------------------------------------------
    {'id': 'read', 'title': 'Read report', 'kind': 'data', 'code': 1,
     'needs': [], 'provides': ['report', 'runinfo'], 'skip': 'required',
     'short': '{report}',
     'desc': 'Read the DIA-NN report and drop runs by name (blanks, washes). Detects '
             'channels (multiplexed reports) and runs with identical content.',
     'fields': [
         {'key': 'report', 'label': 'DIA-NN report', 'type': 'path', 'default': '',
          'help': 'report.parquet (or .tsv).'},
         {'key': 'contam_keywords', 'label': 'Exclude runs whose names contain',
          'type': 'list', 'default': DEFAULT_CONTAM_KEYWORDS,
          'help': 'Blanks and washes. Clear it to keep every run.'},
         {'key': 'more_reports', 'label': 'Further reports', 'type': 'lines', 'default': [],
          'key_default': True,
          'placeholder': 'human = /path/to/human/final/report.parquet',
          'help': 'Other DIA-NN reports to analyse together with this one, one per line: '
                  'a path, or "label = path". Every precursor row keeps the label of its '
                  'report (Source). Labels default to the report\'s folder name.'},
         {'key': 'combine', 'label': 'Combine the reports', 'type': 'enum', 'default': 'merge',
          'key_default': True, 'choices': ['merge', 'distinct'],
          'labels': {'merge': 'Same runs: match runs by name, pool their identifications',
                     'distinct': 'Different runs: keep every run, named label/run'},
          'help': 'Merge: the same raw files searched separately (e.g. one FASTA per '
                  'organism). Protein groups found by more than one search get a "label:" '
                  'prefix; a precursor found by more than one search in a run is kept once '
                  'per search and flagged (Shared.Sources). Each search was normalised by '
                  'DIA-NN on its own, so use the Normalisation step. Distinct: different '
                  'runs, e.g. other dates; the source is a column of the samples table.'},
         {'key': 'report_label', 'label': 'Label of this report', 'type': 'text',
          'default': '', 'key_default': True, 'placeholder': 'its folder name',
          'advanced': True, 'help': 'Only used with further reports.'},
     ]},
    {'id': 'channel_norm', 'title': 'Spike-in normalisation', 'kind': 'data', 'code': 1,
     'needs': ['report'], 'provides': ['report'], 'skip': 'identity', 'multiplex': True,
     'short': 'on channel {normalize_channel}',
     'desc': 'Rebuild precursor quantities from un-normalised Precursor.Quantity and shift '
             'every channel of a run by that run\'s offset in the spike-in channel. '
             'Skipped: DIA-NN\'s own channel normalisation is used.',
     'fields': [
         {'key': 'normalize_channel', 'label': 'Spike-in channel', 'type': 'text',
          'default': ''},
         {'key': 'channel_qval', 'label': 'Channel.Q.Value cutoff', 'type': 'float',
          'default': 0.01},
     ]},
    {'id': 'channel_split', 'title': 'Channel split', 'kind': 'data', 'code': 1,
     'needs': ['report'], 'provides': ['report', 'stream'], 'skip': 'required',
     'multiplex': True, 'short': '{stream}',
     'desc': 'Per channel: each channel of each MS run becomes a sample. Total protein: '
             'channels added together (unlogged, per precursor) and analysed like a '
             'label-free report. Fork this step to analyse both.',
     'fields': [
         {'key': 'stream', 'label': 'Analyse', 'type': 'enum', 'default': 'channels',
          'choices': ['channels', 'total'],
          'labels': {'channels': 'Per channel', 'total': 'Total protein (summed channels)'}},
         {'key': 'channels', 'label': 'Channels, in contrast order', 'type': 'list',
          'default': [], 'placeholder': 'all', 'when': {'stream': 'channels'},
          'help': 'Blank: every channel in the report. Later over earlier (L M H gives '
                  'H_vs_M).'},
         {'key': 'sum_channels', 'label': 'Channels to sum', 'type': 'list', 'default': [],
          'placeholder': 'e.g. M H', 'when': {'stream': 'total'}},
         {'key': 'channel_qval', 'label': 'Channel.Q.Value cutoff', 'type': 'float',
          'default': 0.01, 'when': {'stream': 'channels'}},
     ]},
    {'id': 'precursor_filter', 'title': 'Precursor filter', 'kind': 'data', 'code': 1,
     'needs': ['report'], 'provides': ['clean'], 'skip': 'required',
     'short': 'Q ≤ {qval}, Lib.PG.Q ≤ {lib_pg_qval}',
     'desc': 'Keep precursors passing the q-value filters; quantities are log-transformed.',
     'fields': [
         {'key': 'qval', 'label': 'Precursor Q.Value cutoff', 'type': 'float', 'default': 0.05,
          'help': 'limpa applies its own 0.01 when quantifying.'},
         {'key': 'lib_pg_qval', 'label': 'Lib.PG.Q.Value cutoff', 'type': 'float',
          'default': 0.01},
     ]},
    {'id': 'peptide_filter', 'title': 'Peptide filter', 'kind': 'data', 'code': 1,
     'needs': ['clean'], 'provides': ['clean'], 'skip': 'identity',
     'short': '≥ {min_peptides} peptides/protein, proteotypic: {proteotypic_only}',
     'desc': 'Peptide-level filters before run QC and quantification. (limpa itself keeps '
             'proteotypic peptides of proteins with two or more peptides.)',
     'fields': [
         {'key': 'proteotypic_only', 'label': 'Proteotypic peptides only', 'type': 'bool',
          'default': True},
         {'key': 'min_peptides', 'label': 'Minimum peptides per protein group', 'type': 'int',
          'default': 1, 'help': 'Distinct stripped sequences across the whole report.'},
         {'key': 'exclude_modified', 'label': 'Exclude modified peptides', 'type': 'bool',
          'default': False, 'help': 'Any modification except carbamidomethyl C.'},
         {'key': 'charges', 'label': 'Precursor charges kept', 'type': 'list', 'default': [],
          'placeholder': 'all', 'advanced': True},
     ]},
    {'id': 'contaminants', 'title': 'Remove contaminants', 'kind': 'data', 'code': 1,
     'needs': ['clean'], 'provides': ['clean'], 'skip': 'identity', 'short': 'tag {contam_tag}',
     'desc': 'Remove contaminant protein groups and groups sharing precursors with them.',
     'fields': [
         {'key': 'contam_tag', 'label': 'Contaminant tag', 'type': 'enum', 'default': 'auto',
          'choices': ['auto', 'Cont_', 'cRAP'],
          'help': 'auto detects Cont_ (0602_Universal_Contaminants) or cRAP; must match '
                  'the search FASTA.'},
     ]},
    {'id': 'protein_sets', 'title': 'Protein sets', 'kind': 'data', 'code': 1,
     'needs': ['clean'], 'provides': ['psets'], 'skip': 'off',
     'short': '{sets}',
     'desc': 'Name sets of protein groups (by organism, source report, name, peptide count, '
             '...) without removing anything. Later steps use them: Manual protein removal and '
             'the feature cut keep or drop whole sets (e.g. one organism per branch). The '
             'table lists every protein group with its organism, source, peptide and '
             'precursor counts, contaminant flag and the sets it is in.',
     'fields': [
         {'key': 'sets', 'label': 'Sets, one per line: name = rule', 'type': 'lines',
          'default': [],
          'placeholder': 'dros = organism:DROME\nsingle = set:dros & peptides<=1\n'
                         'ribo = contains:ribosomal & not contaminant',
          'help': 'Rules: organism:HUMAN (UniProt name suffix, e.g. ALBU_HUMAN; a group with '
                  'several organisms has them joined by +), source:label (the Read step\'s '
                  'reports), contains:text (in the group, names or genes; any case; quote '
                  'text with spaces), regex:pattern, ids:A,B (whole groups or accessions), '
                  'contaminant, shared (a precursor also found by another search), '
                  'peptides / precursors / runs with <=, >=, <, >, = and a number, '
                  'set:name (an earlier set). Combine with &, |, not and brackets.'},
         {'key': 'auto_sets', 'label': 'Also one set per organism and per source report',
          'type': 'bool', 'default': True,
          'help': 'Named by the organism code (HUMAN, DROME, ...) and the report label; a set '
                  'of the same name above takes precedence.'},
         {'key': 'compare', 'label': 'Shared precursors, one comparison per line: set vs set',
          'type': 'lines', 'default': [], 'placeholder': 'dros vs human',
          'help': 'Each protein group of the first set is classified by how many of its '
                  'precursors match a precursor of a group of the second set: clean (none), '
                  'mixed (some), degen (all); contaminant groups are "contaminant". Gives the '
                  'sets first.clean, first.mixed, first.degen (first.vs.second.clean ... when '
                  'a set is compared more than once), which later rules can use, and the '
                  'group of the second set sharing most precursors (partner).'},
         {'key': 'auto_compare', 'label': 'With no comparison given, compare the organisms',
          'type': 'bool', 'default': True,
          'help': 'When the comparisons above are empty and the data has two or more organisms '
                  '(each with at least 10 protein groups that are not contaminants): two '
                  'organisms are compared both ways (A vs B, B vs A); with more, each one '
                  'against all the others (set not_A). Gives A.clean, A.mixed, A.degen.'},
         {'key': 'match', 'label': 'Precursors match by', 'type': 'enum', 'default': 'mz_rt',
          'choices': ['mz_rt', 'precursor'],
          'labels': {'mz_rt': 'm/z and retention-time window (co-eluting interference)',
                     'precursor': 'Same precursor (sequence, modifications, charge)'},
          'help': 'm/z and RT: within the ppm tolerance, RT.Start and RT.Stop each within the '
                  'RT tolerance, as for contaminant removal. Same precursor: only for separate '
                  'searches (one search gives each precursor one protein group).'},
         {'key': 'ppm', 'label': 'm/z tolerance (ppm)', 'type': 'float', 'default': 12.0,
          'when': {'match': 'mz_rt'}},
         {'key': 'rt_tol', 'label': 'RT tolerance (min)', 'type': 'float', 'default': 0.5,
          'when': {'match': 'mz_rt'}},
         {'key': 'within', 'label': 'Match precursors', 'type': 'enum', 'default': 'run',
          'choices': ['run', 'all'],
          'labels': {'run': 'Within the same run', 'all': 'Across all runs'},
          'help': 'Across all runs: for reports of different runs (distinct sources). A '
                  'precursor counts as matched if it matches in any run.'},
         {'key': 'contam_tag', 'label': 'Contaminant tag', 'type': 'enum', 'default': 'auto',
          'choices': ['auto', 'Cont_', 'cRAP'], 'advanced': True},
         {'key': 'id_qval', 'label': 'Count identifications at Q.Value and PG.Q.Value <=',
          'type': 'float', 'default': 0.01, 'advanced': True,
          'help': 'For the peptide, precursor and run counts.'},
     ]},
    {'id': 'protein_select', 'title': 'Manual protein removal', 'kind': 'data', 'code': 1,
     'needs': ['clean', 'psets?'], 'new_needs': ['psets'], 'provides': ['clean'], 'skip': 'identity',
     'short': 'remove {drop_proteins}, keep only {only_proteins}',
     'desc': 'Remove protein groups by hand from the data itself, before runs are counted '
             'and proteins normalised or quantified: contaminants the search FASTA does not '
             'tag, carry-over, proteins that should not be there at all. Unlike the feature '
             'cut (which only hides proteins from the results), they are gone from every '
             'later step, including quantification and the DE fit. Proteins selected in a '
             'plot or table can be sent here.',
     'fields': [
         {'key': 'drop_proteins', 'label': 'Remove protein groups', 'type': 'list',
          'default': [], 'placeholder': 'none',
          'help': 'Protein.Group ids (or accessions, see Match).'},
         {'key': 'only_proteins', 'label': 'Keep only these protein groups', 'type': 'list',
          'default': [], 'placeholder': 'all',
          'help': 'Blank: every protein group (minus the removed ones).'},
         {'key': 'keep_sets', 'label': 'Keep only the protein sets', 'type': 'list',
          'default': [], 'key_default': True, 'placeholder': 'all',
          'help': 'Names from the Protein sets step above (e.g. DROME): every other group is '
                  'removed.'},
         {'key': 'drop_sets', 'label': 'Remove the protein sets', 'type': 'list',
          'default': [], 'key_default': True, 'placeholder': 'none'},
         {'key': 'match', 'label': 'Match', 'type': 'enum', 'default': 'group',
          'choices': ['group', 'member'],
          'labels': {'group': 'Whole protein group ids (as in the plots and tables)',
                     'member': 'Any accession in the group (e.g. P02768 removes every '
                               'group containing albumin)'}},
     ]},
    # -- runs ----------------------------------------------------------------------------
    {'id': 'samples', 'title': 'Samples', 'kind': 'data', 'code': 1,
     'needs': ['clean', 'runinfo'], 'provides': ['runs', 'ids'], 'skip': 'required',
     'short': '{samples}',
     'desc': 'Sample metadata and which runs go forward. Counts identifications per run. '
             'Always keep / always drop take precedence over every later run filter.',
     'fields': [
         {'key': 'samples', 'label': 'Samples', 'type': 'samples', 'default': None,
          'optional': True,
          'help': 'One row per run: include, condition, batch, subject and covariates (and '
                  'pulse time for turnover). Blank: every run, one batch, no conditions.'},
         {'key': 'batch_substrings', 'type': 'mapping', 'default': None, 'optional': True,
          'hidden': True},
         {'key': 'condition_substrings', 'type': 'mapping', 'default': None, 'optional': True,
          'hidden': True},
         {'key': 'id_qval', 'label': 'Q-value cutoff for identification counts',
          'type': 'float', 'default': 0.01, 'advanced': True,
          'help': 'Q.Value and PG.Q.Value cutoff when counting peptides and protein groups.'},
         {'key': 'force_keep', 'label': 'Always keep runs', 'type': 'list', 'default': [],
          'advanced': True, 'help': 'Overrides every filter, including an unticked sample.'},
         {'key': 'force_drop', 'label': 'Always drop runs', 'type': 'list', 'default': [],
          'advanced': True},
     ]},
    {'id': 'run_filter', 'title': 'Run filters', 'kind': 'data', 'code': 1,
     'needs': ['runs'], 'provides': ['runs'], 'skip': 'identity',
     'short': '≥ {min_proteins_per_run} proteins, drop duplicates: {drop_duplicates}',
     'desc': 'Drop duplicate runs (identical content under two names) and runs with too '
             'few quantified protein groups (multiplexed: best channel).',
     'fields': [
         {'key': 'drop_duplicates', 'label': 'Drop duplicate runs', 'type': 'bool',
          'default': True},
         {'key': 'min_proteins_per_run', 'label': 'Minimum proteins per run', 'type': 'int',
          'default': 2000},
     ]},
    {'id': 'run_cut', 'title': 'Run cut', 'kind': 'data', 'code': 1,
     'needs': ['runs'], 'provides': ['runs'], 'skip': 'identity',
     'short': '{run_cut} on {run_cut_metric}, {run_cut_by}',
     'desc': 'Data-driven cut on identifications per run: smooth-min cuts at the density '
             'valley above the lowest mode, the mixture where the lower component stops '
             'predominating (only when BIC prefers two components).',
     'fields': [
         {'key': 'run_cut', 'label': 'Method', 'type': 'enum', 'default': 'smooth-min',
          'choices': ['smooth-min', 'gmm', 'manual'], 'labels': _RUN_CUT_LABELS},
         {'key': 'run_cut_metric', 'label': 'Metric', 'type': 'enum', 'default': 'n_peptides',
          'choices': ['n_peptides', 'n_protein_groups'],
          'labels': {'n_peptides': 'Peptides per run',
                     'n_protein_groups': 'Protein groups per run'}},
         {'key': 'run_cut_by', 'label': 'Computed', 'type': 'enum', 'default': 'all',
          'choices': ['all', 'condition', 'batch'],
          'labels': {'all': 'Over all runs', 'condition': 'Within each condition',
                     'batch': 'Within each batch'},
          'help': 'Within groups when conditions or batches differ in depth by design.'},
         {'key': 'run_cut_threshold', 'label': 'Drop runs below', 'type': 'float',
          'default': None, 'optional': True, 'when': {'run_cut': 'manual'}},
         {'key': 'run_cut_bw', 'label': 'Smooth-min KDE bandwidth', 'type': 'float',
          'default': None, 'optional': True, 'advanced': True,
          'when': {'run_cut': 'smooth-min'},
          'help': "scipy gaussian_kde bw_method factor; blank uses Scott's rule."},
     ]},
    {'id': 'qc_matrix', 'title': 'QC matrix', 'kind': 'data', 'code': 1,
     'needs': ['clean', 'runs', 'stream?'], 'provides': ['qcmat'], 'skip': 'required',
     'short': 'kept runs × protein groups',
     'desc': 'The samples × protein groups matrix of PG.MaxLFQ (missing values kept) for '
             'the runs that passed; used for QC, missingness and the feature cut.',
     'fields': []},
    {'id': 'outlier_qc', 'title': 'Outlier samples', 'kind': 'data', 'code': 1,
     'needs': ['qcmat', 'runs'], 'provides': ['qcmat', 'runs'], 'skip': 'identity',
     'short': '{method}, {mad} MAD',
     'desc': 'Drop samples far from the rest of their condition: low median correlation '
             'with the other samples and/or a large robust distance in PCA space. '
             'Always-keep runs stay.',
     'fields': [
         {'key': 'method', 'label': 'Criterion', 'type': 'enum', 'default': 'both',
          'choices': ['correlation', 'pca', 'both'],
          'labels': {'correlation': 'Median correlation', 'pca': 'PCA distance',
                     'both': 'Either'}},
         {'key': 'mad', 'label': 'Cut at N robust SDs (MAD)', 'type': 'float', 'default': 4.0},
         {'key': 'within', 'label': 'Compared', 'type': 'enum', 'default': 'condition',
          'choices': ['condition', 'all'],
          'labels': {'condition': 'Within each condition', 'all': 'Against all samples'},
          'help': 'Within each condition, so that a strong treatment effect is not taken for '
                  'outliers. Conditions with fewer than 3 samples (4 for PCA) are not tested.'},
     ]},
    # -- proteins ------------------------------------------------------------------------
    {'id': 'feature_cut', 'title': 'Feature cut', 'kind': 'data', 'code': 1,
     'needs': ['qcmat', 'psets?'], 'new_needs': ['psets'], 'provides': ['features'],
     'skip': 'identity',
     'short': '{feature_cut_mode}',
     'desc': 'Which proteins are reported. Quantification and DE use every QC-passed '
             'protein; this filters what later steps show and test for enrichment. '
             'Protein groups can also be dropped, or a set chosen, by hand (or by '
             'selecting them in a plot or table); to take proteins out of the data '
             'itself, use Manual protein removal instead. Skipped: every protein.',
     'fields': [
         {'key': 'feature_cut_mode', 'label': 'Method', 'type': 'enum', 'default': 'smooth-min',
          'choices': ['smooth-min', 'max-missing', 'none'],
          'labels': {'smooth-min': 'Smooth-min (variance vs missingness)',
                     'max-missing': 'Maximum missing runs',
                     'none': 'No automatic cut (the lists below only)'}},
         {'key': 'feature_cut_n', 'label': 'Drop proteins missing in more than N runs',
          'type': 'int', 'default': 20, 'when': {'feature_cut_mode': 'max-missing'}},
         {'key': 'smooth_sigma', 'label': 'Smoothing sigma', 'type': 'float', 'default': 10.0,
          'advanced': True, 'when': {'feature_cut_mode': 'smooth-min'},
          'help': 'Gaussian smoothing of the max-variance curve, in missing-run units.'},
         {'key': 'drop_proteins', 'label': 'Always drop protein groups', 'type': 'list',
          'default': [], 'key_default': True, 'placeholder': 'none',
          'help': 'Protein.Group ids, left out whatever the method says.'},
         {'key': 'only_proteins', 'label': 'Only these protein groups', 'type': 'list',
          'default': [], 'key_default': True, 'placeholder': 'all',
          'help': 'A hand-picked set replaces the automatic cut (Always drop still '
                  'applies).'},
         {'key': 'keep_sets', 'label': 'Only the protein sets', 'type': 'list', 'default': [],
          'key_default': True, 'placeholder': 'all',
          'help': 'Names from the Protein sets step above; applied after the cut.'},
         {'key': 'drop_sets', 'label': 'Always drop the protein sets', 'type': 'list',
          'default': [], 'key_default': True, 'placeholder': 'none'},
     ]},
    {'id': 'normalize', 'title': 'Normalisation', 'kind': 'data', 'code': 1,
     'needs': ['clean', 'qcmat'], 'provides': ['clean'], 'skip': 'identity',
     'short': '{method}',
     'desc': 'Between-sample normalisation of precursor intensities before quantification. '
             'Skipped: DIA-NN\'s normalisation (Precursor.Normalised) is used as is. Fork '
             'here to compare methods.',
     'fields': [
         {'key': 'method', 'label': 'Method', 'type': 'enum', 'default': 'median',
          'choices': ['median', 'quantile', 'vsn', 'size_rulers'],
          'labels': {'median': 'Median centring', 'quantile': 'Quantile',
                     'vsn': 'VSN (variance stabilising; R vsn)',
                     'size_rulers': 'Cell-size rulers (single cells; Lanz et al. 2023)'},
          'help': 'Cell-size rulers: median centring, then each sample\'s cell size is '
                  'estimated from proteins whose concentration changes most with size '
                  '(histones and others, slopes from Lanz et al. 2022) and its effect '
                  'removed from every protein with a known slope. For single-cell data '
                  'of one cell type; a confounded condition (e.g. one that enlarges '
                  'cells) loses that part of its effect. Histone rulers track DNA per '
                  'volume, so S/G2 cells read as smaller than they are.'},
         {'key': 'reference', 'label': 'Medians from', 'type': 'enum', 'default': 'shared',
          'choices': ['shared', 'all'], 'when': {'method': ['median', 'size_rulers']},
          'labels': {'shared': 'Precursors seen in every sample', 'all': 'All precursors'}},
         {'key': 'ruler_ref', 'label': 'Size slopes from', 'type': 'enum', 'default': 'rpe',
          'choices': ['rpe', 'hlf'], 'when': {'method': 'size_rulers'}, 'key_default': True,
          'labels': {'rpe': 'hTERT RPE-1 cells (4,386 proteins)',
                     'hlf': 'Primary lung fibroblasts (2,798 proteins)'},
          'help': 'Lanz et al. 2022 bulk measurements. Proteins match by UniProt '
                  'accession or gene symbol (so mouse genes match too).'},
         {'key': 'n_rulers', 'label': 'Ruler proteins', 'type': 'int', 'default': 5,
          'when': {'method': 'size_rulers'}, 'advanced': True, 'key_default': True,
          'help': 'Chosen from the 20 steepest well-measured proteins, as the ones whose '
                  'size estimates agree best. Lanz et al. found no gain beyond 5.'},
     ]},
    {'id': 'quant', 'title': 'Quantification', 'kind': 'data', 'code': 1,
     'needs': ['clean', 'qcmat'], 'provides': ['quant'], 'skip': 'required',
     'short': '{method}',
     'desc': 'limpa dpc / dpcQuant: a complete protein matrix with standard errors, no '
             'separate imputation. The imputation methods (PG.MaxLFQ + KNN or iterative '
             'imputation, tested with limma) are for sensitivity checks against limpa.',
     'fields': [
         {'key': 'method', 'label': 'Method', 'type': 'enum', 'default': 'limpa',
          'choices': ['limpa', 'knn', 'iterative'],
          'labels': {'limpa': 'limpa (dpcQuant)', 'knn': 'PG.MaxLFQ + KNN imputation',
                     'iterative': 'PG.MaxLFQ + iterative imputation'}},
         {'key': 'knn_k', 'label': 'Neighbours', 'type': 'int', 'default': 5,
          'when': {'method': 'knn'}},
     ]},
    # -- differential abundance -----------------------------------------------------------
    {'id': 'de_fit', 'title': 'Differential abundance', 'kind': 'data', 'code': 1,
     'needs': ['qcmat', 'quant', 'runs', 'stream?'], 'provides': ['de'], 'skip': 'off',
     'short': '{dea_scheme}',
     'desc': 'limpa dpcDE (limma for imputed matrices). Needs at least two conditions. '
             'Batch, missingness, sample covariates and extra covariates are terms of the '
             'same fit.',
     'fields': [
         {'key': 'dea_scheme', 'label': 'Comparisons', 'type': 'enum', 'default': 'pairwise',
          'choices': ['pairwise', 'reference', 'vs-mean', 'custom'],
          'labels': {'pairwise': 'All pairs', 'reference': 'Each vs a reference',
                     'vs-mean': 'Each vs mean of the others', 'custom': 'Custom contrasts'}},
         {'key': 'reference_condition', 'label': 'Reference condition', 'type': 'condition',
          'default': '', 'when': {'dea_scheme': 'reference'}},
         {'key': 'contrasts', 'label': 'Contrasts, one per line', 'type': 'lines',
          'default': [], 'when': {'dea_scheme': 'custom'},
          'placeholder': 'treated - control\nlate = (d7 + d14)/2 - d0',
          'help': 'Linear combinations of condition means; "name = expression" names one.'},
         {'key': 'missingness_covariate', 'label': 'Global missingness covariate',
          'type': 'bool', 'default': True},
         {'key': 'sample_covariates', 'label': 'Covariates from the samples table',
          'type': 'bool', 'default': True,
          'help': 'Every numeric covariate column of the samples table becomes a term.'},
         {'key': 'block_subject', 'label': 'Block on subject', 'type': 'bool', 'default': False,
          'help': 'Paired / repeated-measures designs: samples of one subject (samples '
                  'table) are correlated (duplicateCorrelation-style blocking).'},
         {'key': 'covariates_csv', 'label': 'Extra covariates (CSV)', 'type': 'path',
          'default': '', 'optional': True, 'advanced': True,
          'help': 'Column run plus one numeric column per covariate.'},
         {'key': 'extra_covariates', 'type': 'mapping', 'default': None, 'optional': True,
          'hidden': True},
         {'key': 'treat_lfc', 'label': 'Test against |log2 FC| above', 'type': 'float',
          'default': 0.0, 'advanced': True,
          'help': 'limma treat: p-values for a fold change beyond this threshold. 0: '
                  'ordinary test against zero.'},
         {'key': 'p_adjust', 'label': 'Multiple-testing correction', 'type': 'enum',
          'default': 'BH', 'choices': ['BH', 'BY', 'holm', 'bonferroni'], 'advanced': True},
         {'key': 'min_obs', 'label': 'Min. observed samples per compared condition',
          'type': 'int', 'default': 0, 'advanced': True,
          'help': 'Proteins measured (QC matrix) in fewer samples of either side are left '
                  'out of that comparison\'s table. 0: keep all.'},
         {'key': 'channel_contrasts', 'label': 'Channel contrasts', 'type': 'multi',
          'default': ['within', 'interaction', 'between'],
          'choices': ['within', 'interaction', 'between'], 'multiplex': True},
     ]},
    {'id': 'correct', 'title': 'Covariate correction', 'kind': 'data', 'code': 1,
     'needs': ['quant', 'qcmat', 'de?'], 'provides': ['matrix'], 'skip': 'identity',
     'short': '{method}',
     'desc': 'Remove batch, missingness and covariate effects from the protein matrix '
             '(standard errors inflated by the coefficients\' uncertainty). Skipped: later '
             'steps use the uncorrected matrix.',
     'fields': [
         {'key': 'method', 'label': 'Coefficients from', 'type': 'enum', 'default': 'de_fit',
          'choices': ['de_fit', 'regress'],
          'labels': {'de_fit': 'The differential-abundance fit',
                     'regress': 'Own regression (limma removeBatchEffect)'}},
         {'key': 'terms', 'label': 'Remove', 'type': 'multi',
          'default': ['batch', 'missingness', 'covariates'],
          'choices': ['batch', 'missingness', 'covariates'], 'when': {'method': 'regress'}},
     ]},
    {'id': 'enrich', 'title': 'Enrichment', 'kind': 'data', 'code': 1,
     'needs': ['de?', 'qcmat', 'features?', 'psets?', 'runs?'], 'provides': ['enrich'],
     'skip': 'off',
     # An optional need that the parameters make required.
     'needs_when': {'de': {'analysis': ['ora', 'gsea']}},
     # Inputs read only with these parameters: left out of the node key otherwise.
     'quiet_needs': {'psets': {'analysis': 'sets'}, 'runs': {'analysis': 'sets'}},
     'short': '{analysis} {database} ({go_organism})',
     'desc': 'Over-representation of up / down proteins against the measured background, '
             'GSEA on all proteins ranked by the test statistic, the detected proteins '
             'against the whole proteome, or protein sets (e.g. the clean proteins of one '
             'organism) against a background; the last two need no comparison.',
     'fields': [
         {'key': 'analysis', 'label': 'Analysis', 'type': 'enum', 'default': 'ora',
          'choices': ['ora', 'gsea', 'detected', 'sets'],
          'labels': {'ora': 'Over-representation (up / down lists)',
                     'gsea': 'GSEA (ranked list)',
                     'detected': 'Detected proteins vs the whole proteome',
                     'sets': 'Protein sets vs a background'},
          'help': 'Detected: every protein group of the QC matrix (kept by the feature cut, '
                  'if any) against all annotated genes of the organism. Protein sets: the '
                  'sets named below (Protein sets step above), optionally one list per group '
                  'of runs. Up / down lists and GSEA need a differential-abundance step above.'},
         {'key': 'set_lists', 'label': 'Protein sets to test', 'type': 'list', 'default': [],
          'key_default': True, 'when': {'analysis': 'sets'}, 'placeholder': 'e.g. dros.clean',
          'help': 'Names from the Protein sets step above.'},
         {'key': 'set_background', 'label': 'Background', 'type': 'enum',
          'default': 'identified', 'key_default': True, 'when': {'analysis': 'sets'},
          'choices': ['identified', 'set', 'proteome'],
          'labels': {'identified': 'Identified protein groups of the list\'s organism',
                     'set': 'A protein set', 'proteome': 'Whole proteome of the organism'}},
         {'key': 'set_universe', 'label': 'Background set', 'type': 'text', 'default': '',
          'key_default': True, 'when': {'analysis': 'sets', 'set_background': 'set'},
          'help': 'A set name: terms are tested against it (it should contain the lists).'},
         {'key': 'set_per', 'label': 'One list per', 'type': 'enum', 'default': 'none',
          'key_default': True, 'when': {'analysis': 'sets'},
          'choices': ['none', 'run', 'condition', 'batch', 'source'],
          'labels': {'none': 'Set (whole data)', 'run': 'Run', 'condition': 'Condition',
                     'batch': 'Batch', 'source': 'Source report'},
          'help': 'The set\'s groups identified in any run of the group (kept runs only).'},
         {'key': 'database', 'label': 'Gene sets', 'type': 'enum', 'default': 'GO',
          'choices': ['GO', 'KEGG', 'Reactome'],
          'help': 'KEGG is downloaded at run time (needs internet on the node); Reactome '
                  'needs the ReactomePA R package.'},
         {'key': 'go_method', 'label': 'Engine', 'type': 'enum', 'default': 'clusterprofiler',
          'choices': ['clusterprofiler', 'gprofiler'], 'when': {'analysis': ['ora', 'detected']},
          'labels': {'clusterprofiler': 'clusterProfiler (R)',
                     'gprofiler': 'g:Profiler (web, gseapy/scanpy)'}},
         {'key': 'go_organism', 'label': 'Organism', 'type': 'enum', 'default': 'hsapiens',
          'choices': ORGANISMS + ['auto'],
          'help': 'auto (protein sets only): each list\'s organism from the UniProt species '
                  'code of most of its groups (HUMAN, MOUSE, RAT, DANRE, DROME, CAEEL).'},
         {'key': 'go_ontology', 'label': 'Ontology', 'type': 'enum', 'default': 'BP',
          'choices': ['BP', 'CC', 'MF', 'ALL'], 'when': {'database': 'GO'}},
         {'key': 'simplify', 'label': 'Merge redundant GO terms', 'type': 'bool',
          'default': True, 'when': {'database': 'GO'}, 'advanced': True},
         {'key': 'pval_thresh', 'label': 'P-value threshold', 'type': 'float', 'default': 0.01,
          'when': {'analysis': 'ora'}},
         {'key': 'fc_min', 'label': 'Min |log2 FC| for the lists', 'type': 'float',
          'default': 1.0, 'when': {'analysis': 'ora'}},
         {'key': 'fc_max', 'label': 'Max |log2 FC| for the lists', 'type': 'float',
          'default': 6.0, 'when': {'analysis': 'ora'}},
         {'key': 'rank_by', 'label': 'Rank by', 'type': 'enum', 'default': 't',
          'choices': ['t', 'signed_p'], 'when': {'analysis': 'gsea'},
          'labels': {'t': 'Moderated t', 'signed_p': 'sign(FC) × −log10 p'}},
         {'key': 'qval_cutoff', 'label': 'Report terms with adjusted p below',
          'type': 'float', 'default': 0.05, 'advanced': True},
     ]},
    # Retired: the Enrichment step's protein-sets analysis does this. Kept so
    # analyses that have one still run; not offered for new steps.
    {'id': 'set_enrich', 'title': 'Set enrichment (old)', 'kind': 'data', 'code': 1,
     'retired': True,
     'needs': ['psets', 'runs?'], 'provides': ['set_enrich'], 'skip': 'off',
     'short': '{lists} vs {background} {universe} ({database})',
     'desc': 'Over-representation of GO / KEGG / Reactome terms in protein sets (no '
             'differential abundance needed): e.g. the clean proteins of one organism, or '
             'single- against multi-peptide groups. Optionally one list per group of runs (the '
             'set\'s groups identified in that sample, condition, batch or source; below the '
             'Samples step).',
     'fields': [
         {'key': 'lists', 'label': 'Protein sets to test', 'type': 'list', 'default': [],
          'placeholder': 'e.g. dros.clean',
          'help': 'Names from the Protein sets step above.'},
         {'key': 'background', 'label': 'Background', 'type': 'enum', 'default': 'identified',
          'key_default': True,
          'choices': ['identified', 'proteome'],
          'labels': {'identified': 'Identified protein groups (or the set below)',
                     'proteome': 'Whole proteome of the organism'},
          'help': 'Whole proteome: every gene the organism\'s annotation knows, so the '
                  'test asks what is special about the list among all proteins rather than '
                  'among those measured.'},
         {'key': 'universe', 'label': 'Background set', 'type': 'text', 'default': '',
          'placeholder': 'every protein group identified', 'when': {'background': 'identified'},
          'help': 'A set name: terms are tested against it (it should contain the lists).'},
         {'key': 'per', 'label': 'One list per', 'type': 'enum', 'default': 'none',
          'choices': ['none', 'run', 'condition', 'batch', 'source'],
          'labels': {'none': 'Set (whole data)', 'run': 'Run', 'condition': 'Condition',
                     'batch': 'Batch', 'source': 'Source report'},
          'help': 'The set\'s groups identified in any run of the group (below the Samples '
                  'step; kept runs only).'},
         {'key': 'database', 'label': 'Gene sets', 'type': 'enum', 'default': 'GO',
          'choices': ['GO', 'KEGG', 'Reactome']},
         {'key': 'go_organism', 'label': 'Organism', 'type': 'enum', 'default': 'auto',
          'choices': ['auto'] + ORGANISMS,
          'help': 'auto: from the UniProt species code of most of the list\'s groups '
                  '(HUMAN, MOUSE, RAT, DANRE, DROME, CAEEL).'},
         {'key': 'go_ontology', 'label': 'Ontology', 'type': 'enum', 'default': 'BP',
          'choices': ['BP', 'CC', 'MF', 'ALL'], 'when': {'database': 'GO'}},
         {'key': 'simplify', 'label': 'Merge redundant GO terms', 'type': 'bool',
          'default': True, 'when': {'database': 'GO'}, 'advanced': True},
         {'key': 'qval_cutoff', 'label': 'Report terms with adjusted p below',
          'type': 'float', 'default': 0.05, 'advanced': True},
     ]},
    {'id': 'annotate', 'title': 'Localization & complexes', 'kind': 'data', 'code': 1,
     'needs': ['de?', 'qcmat', 'features?', 'quant?', 'psets?'], 'provides': ['annot'],
     'needs_when': {'de': {'proteins': 'de'}},
     'quiet_needs': {'psets': {'proteins': 'subset'}}, 'skip': 'off',
     'short': '{proteins}, {go_organism}, {evidence} evidence',
     'desc': 'Where the proteins are (GO cellular component, rolled up to main compartments) '
             'and which protein complexes they belong to (Complex Portal): compartments and '
             'complexes over-represented among them, and each complex\'s subunits. The '
             'proteins: the up / down lists of each comparison, all detected proteins (against '
             'the whole proteome), or chosen protein sets / proteins.',
     'fields': [
         {'key': 'go_organism', 'label': 'Organism', 'type': 'enum', 'default': 'hsapiens',
          'choices': ORGANISMS},
         {'key': 'proteins', 'label': 'Proteins', 'type': 'enum', 'default': 'de', 'key_default': True,
          'choices': ['de', 'detected', 'subset'],
          'labels': {'de': 'Up / down lists of each comparison',
                     'detected': 'All detected proteins',
                     'subset': 'Chosen protein sets or proteins'},
          'help': 'Detected: every protein group of the QC matrix (kept by the feature cut, if '
                  'any). Chosen: one list per protein set named below (Protein sets step '
                  'above), and one list of the protein groups, accessions or genes given. '
                  'Only the up / down lists need a differential-abundance step above.'},
         {'key': 'subset', 'label': 'Protein sets or proteins', 'type': 'list', 'default': [],
          'key_default': True,
          'when': {'proteins': 'subset'}, 'placeholder': 'e.g. dros.clean, P12345, ACTB',
          'help': 'Set names (one list each) and protein groups / accessions / genes (one '
                  'list, "selected").'},
         {'key': 'fc_from', 'label': 'Colour by the fold change of', 'type': 'text',
          'default': '', 'key_default': True, 'placeholder': 'none', 'when': {'proteins': ['detected', 'subset']},
          'help': 'A comparison of the differential-abundance step above (e.g. trt_vs_ctrl), '
                  'to colour the proteins by; blank: no colour.'},
         {'key': 'background', 'label': 'Compartments against', 'type': 'enum',
          'default': 'measured', 'key_default': True, 'choices': ['measured', 'proteome'],
          'when': {'proteins': 'subset'},
          'labels': {'measured': 'The detected proteins', 'proteome': 'The whole proteome'},
          'help': 'All detected proteins are always compared with the whole proteome.'},
         {'key': 'pval_thresh', 'label': 'P-value threshold', 'type': 'float', 'default': 0.01,
          'when': {'proteins': 'de'}, 'help': 'The up / down lists, as in the Enrichment step.'},
         {'key': 'fc_min', 'label': 'Min |log2 FC| for the lists', 'type': 'float',
          'default': 1.0, 'when': {'proteins': 'de'}},
         {'key': 'evidence', 'label': 'Compartment annotations', 'type': 'enum',
          'default': 'all', 'choices': ['all', 'experimental'],
          'labels': {'all': 'Every evidence code',
                     'experimental': 'Experimental evidence only'},
          'help': 'GO cellular component annotations of the organism\'s OrgDb (R). '
                  'Experimental: EXP, IDA, IPI, IMP, IGI, IEP and high-throughput codes.'},
         {'key': 'complexes', 'label': 'Protein complexes', 'type': 'bool', 'default': True,
          'help': 'Complex Portal (EBI), downloaded at run time into ~/.cache/proteomeio '
                  '(needs internet on the node once; then reused for 90 days).'},
         {'key': 'complex_file', 'label': 'Complex Portal file', 'type': 'path', 'default': '',
          'when': {'complexes': True}, 'advanced': True,
          'help': 'A Complex Portal complextab file (<taxid>.tsv, from '
                  'ftp.ebi.ac.uk/pub/databases/intact/complex/current/complextab/) to use '
                  'instead of the download, for nodes without internet.'},
         {'key': 'min_measured', 'label': 'Complexes with at least this many subunits '
                                          'measured', 'type': 'int', 'default': 2,
          'when': {'complexes': True}},
     ]},
    {'id': 'string_network', 'title': 'STRING network', 'kind': 'data', 'code': 1,
     'needs': ['de?', 'qcmat', 'features?', 'quant?', 'psets?'], 'provides': ['string'],
     'needs_when': {'de': {'proteins': 'de'}},
     'quiet_needs': {'psets': {'proteins': 'subset'}}, 'skip': 'off',
     'short': '{proteins}, {network_type}, score ≥ {required_score}',
     'desc': 'Known and predicted interactions among the up / down proteins of each '
             'comparison, all detected proteins, or chosen protein sets / proteins, from the '
             'STRING web API (string-db.org). Sends the proteins\' accessions to '
             'string-db.org; needs internet on the node.',
     'fields': [
         {'key': 'go_organism', 'label': 'Organism', 'type': 'enum', 'default': 'hsapiens',
          'choices': ORGANISMS},
         {'key': 'proteins', 'label': 'Proteins', 'type': 'enum', 'default': 'de', 'key_default': True,
          'choices': ['de', 'detected', 'subset'],
          'labels': {'de': 'Up / down lists of each comparison',
                     'detected': 'All detected proteins',
                     'subset': 'Chosen protein sets or proteins'},
          'help': 'Detected: every protein group of the QC matrix (kept by the feature cut, if '
                  'any). Chosen: one list per protein set named below (Protein sets step '
                  'above), and one list of the protein groups, accessions or genes given. '
                  'Only the up / down lists need a differential-abundance step above.'},
         {'key': 'subset', 'label': 'Protein sets or proteins', 'type': 'list', 'default': [],
          'key_default': True,
          'when': {'proteins': 'subset'}, 'placeholder': 'e.g. dros.clean, P12345, ACTB',
          'help': 'Set names (one list each) and protein groups / accessions / genes (one '
                  'list, "selected").'},
         {'key': 'fc_from', 'label': 'Colour by the fold change of', 'type': 'text',
          'default': '', 'key_default': True, 'placeholder': 'none', 'when': {'proteins': ['detected', 'subset']},
          'help': 'A comparison of the differential-abundance step above (e.g. trt_vs_ctrl), '
                  'to colour the proteins by; blank: no colour.'},
         {'key': 'pval_thresh', 'label': 'P-value threshold', 'type': 'float', 'default': 0.01,
          'when': {'proteins': 'de'}, 'help': 'The up / down lists, as in the Enrichment step.'},
         {'key': 'fc_min', 'label': 'Min |log2 FC| for the lists', 'type': 'float',
          'default': 1.0, 'when': {'proteins': 'de'}},
         {'key': 'max_proteins', 'label': 'At most this many proteins per list',
          'type': 'int', 'default': 300,
          'help': 'Up / down lists: the most significant first; otherwise the most abundant '
                  'first (STRING draws a few hundred proteins at most usefully).'},
         {'key': 'required_score', 'label': 'Minimum interaction score', 'type': 'int',
          'default': 700,
          'help': 'STRING combined score, 0-1000: 400 medium, 700 high, 900 highest '
                  'confidence.'},
         {'key': 'network_type', 'label': 'Network', 'type': 'enum', 'default': 'functional',
          'choices': ['functional', 'physical'],
          'labels': {'functional': 'Functional associations',
                     'physical': 'Physical interactions (same complex)'}},
     ]},
    {'id': 'cluster_profiles', 'title': 'Profile clusters', 'kind': 'data', 'code': 1,
     'needs': ['de', 'quant', 'qcmat', 'matrix?', 'features?'], 'provides': ['clusters'],
     'skip': 'off', 'short': '{method}, k = {k}',
     'desc': 'Cluster DE proteins by their condition-mean profiles (z-scored), e.g. for '
             'time courses or dose series.',
     'fields': [
         {'key': 'method', 'label': 'Method', 'type': 'enum', 'default': 'kmeans',
          'choices': ['kmeans', 'hierarchical'],
          'labels': {'kmeans': 'k-means', 'hierarchical': 'Hierarchical (Ward)'}},
         {'key': 'k', 'label': 'Clusters', 'type': 'int', 'default': 6},
         {'key': 'adj_p', 'label': 'Proteins with adj. p below (any comparison)',
          'type': 'float', 'default': 0.05},
         {'key': 'conditions', 'label': 'Condition order', 'type': 'list', 'default': [],
          'placeholder': 'alphabetical', 'advanced': True},
     ]},
    # -- RNA ---------------------------------------------------------------------------------
    {'id': 'rna_load', 'title': 'RNA table', 'kind': 'data', 'code': 1,
     'needs': ['quant', 'qcmat'], 'provides': ['rna'], 'skip': 'off',
     'short': '{rna_path}: {rna_samples}', 'follow': ['rna_corr', 'rna_de'],
     'desc': 'An RNA-seq table (genes x samples) to compare with the proteins. Its samples '
             'table says which samples are used, their conditions (RNA differential '
             'expression and condition-level comparisons) and, where RNA and protein were '
             'measured on the same sample, the protein run (sample-level comparisons). Add '
             'it at the end of a branch (below Enrichment) so that the RNA steps can use the '
             'protein DE and enrichment.',
     'fields': [
         {'key': 'rna_path', 'label': 'RNA table (genes x samples, CSV / TSV)', 'type': 'path',
          'default': '',
          'help': 'One row per gene. Rows are named by a gene-symbol column (gene_name, '
                  'symbol, ...) or the first column; every other numeric column is a sample.'},
         {'key': 'rna_values', 'label': 'Values', 'type': 'enum', 'default': 'counts',
          'choices': ['counts', 'linear', 'log'],
          'labels': {'counts': 'Read counts (voom, log2 CPM)',
                     'linear': 'TPM / FPKM (log2(x + 1), limma-trend)',
                     'log': 'Already log-scale (limma-trend)'}},
         {'key': 'min_counts', 'label': 'Keep genes with at least N counts', 'type': 'int',
          'default': 10, 'when': {'rna_values': 'counts'}},
         {'key': 'min_samples', 'label': '... in at least this many samples', 'type': 'int',
          'default': 3, 'when': {'rna_values': 'counts'}},
         {'key': 'gene_column', 'label': 'Gene-symbol column', 'type': 'text', 'default': '',
          'advanced': True, 'placeholder': 'auto',
          'help': 'Blank: gene_name, gene_symbol, symbol, ... if present, else the first '
                  'column. Symbols are matched to the proteins\' genes ignoring case.'},
         {'key': 'rna_samples', 'label': 'RNA samples', 'type': 'rna_samples', 'default': None,
          'optional': True, 'placeholder': 'every sample column, matched to runs by name',
          'help': 'One row per sample column: include, condition, matched protein run.'},
     ]},
    {'id': 'rna_corr', 'title': 'RNA-protein comparison', 'kind': 'data', 'code': 2,
     'needs': ['rna', 'quant', 'qcmat', 'matrix?', 'features?'], 'provides': [],
     'skip': 'off', 'short': '{method}, {n_pcs} PCs',
     'desc': 'Gene by gene, on genes in both tables (per gene the most abundant protein '
             'group): mean abundance across all samples; each shared condition\'s fold '
             'change against the mean of the other shared conditions; how the leading '
             'principal components of each line up, by their gene loadings; and, for '
             'samples matched to a protein run, per-gene correlation across samples and '
             'whether each RNA sample is most like its own protein sample.',
     'fields': [
         {'key': 'method', 'label': 'Correlation', 'type': 'enum', 'default': 'spearman',
          'choices': ['spearman', 'pearson'],
          'labels': {'spearman': 'Spearman (ranks)', 'pearson': 'Pearson'}},
         {'key': 'n_pcs', 'label': 'Principal components compared', 'type': 'int',
          'default': 5},
         {'key': 'pca_genes', 'label': 'Genes for PCs and sample matching', 'type': 'int',
          'default': 2000, 'advanced': True,
          'help': 'The most variable in both (mean variance rank). 0: every shared gene.'},
         {'key': 'rna_path', 'type': 'path', 'default': '', 'optional': True, 'hidden': True},
     ]},
    {'id': 'rna_de', 'title': 'RNA differential expression', 'kind': 'data', 'code': 1,
     'needs': ['rna', 'de?', 'enrich?'], 'provides': ['rna_de'], 'skip': 'off',
     'short': '{de_method}, {dea_scheme}',
     'desc': 'DESeq2 (or limma-voom) on the RNA counts of each condition, with the comparisons '
             'of the protein differential abundance above, so the two can be compared; '
             'limma-trend for log or TPM-like values. With an Enrichment step above, the same '
             'enrichment (database, thresholds) on the RNA genes against the tested RNA genes.',
     'fields': [
         {'key': 'de_method', 'label': 'Method (counts)', 'type': 'enum', 'default': 'deseq2',
          'choices': ['deseq2', 'voom'],
          'labels': {'deseq2': 'DESeq2 (PyDESeq2)', 'voom': 'limma-voom (TMM)'},
          'help': 'DESeq2: median-of-ratios size factors, negative-binomial GLM, as the bulk '
                  'RNA notebook (needs pydeseq2). limma-voom: TMM normalisation, precision '
                  'weights, robust empirical Bayes. Log or TPM-like values always use '
                  'limma-trend.'},
         {'key': 'dea_scheme', 'label': 'Comparisons', 'type': 'enum', 'default': 'protein',
          'choices': ['protein', 'pairwise', 'reference', 'vs-mean'],
          'labels': {'protein': 'As the protein differential abundance',
                     'pairwise': 'All pairs', 'reference': 'Each vs a reference',
                     'vs-mean': 'Each vs mean of the others'},
          'help': 'Protein comparisons using a condition the RNA lacks are left out.'},
         {'key': 'reference_condition', 'label': 'Reference condition (RNA)', 'type': 'text',
          'default': '', 'when': {'dea_scheme': 'reference'}},
         {'key': 'enrich', 'label': 'Enrichment as the Enrichment step above', 'type': 'bool',
          'default': True},
         {'key': 'p_adjust', 'label': 'Multiple-testing correction', 'type': 'enum',
          'default': 'BH', 'choices': ['BH', 'BY', 'holm', 'bonferroni'], 'advanced': True},
     ]},
    # -- turnover (pulsed SILAC) ---------------------------------------------------------------
    {'id': 'turnover_fit', 'title': 'Turnover fits', 'kind': 'data', 'code': 1,
     'needs': ['quant', 'qcmat', 'runs', 'stream', 'features?', 'de?'],
     'provides': ['turnover'], 'skip': 'off', 'multiplex': True, 'stream': 'channels',
     'short': 'new {turnover_new} / old {turnover_old}',
     'desc': 'Fraction new per run and protein, fitted to 1 - exp(-k t) per protein and '
             'condition, and compared between conditions. Needs a pulse time per run.',
     'fields': [
         {'key': 'turnover_new', 'label': 'New-protein channel(s)', 'type': 'list',
          'default': ['H']},
         {'key': 'turnover_old', 'label': 'Pre-existing channel(s)', 'type': 'list',
          'default': ['M']},
         {'key': 'turnover_use_imputed', 'label': 'Use limpa-imputed values', 'type': 'bool',
          'default': False},
         {'key': 'pval_thresh', 'label': 'P-value threshold', 'type': 'float', 'default': 0.01},
         {'key': 'min_points', 'label': 'Min runs per protein and condition', 'type': 'int',
          'default': 3, 'advanced': True},
         {'key': 'min_times', 'label': 'Min distinct pulse times', 'type': 'int',
          'default': 1, 'advanced': True},
     ]},
    {'id': 'growth_rate', 'title': 'Growth rate estimate', 'kind': 'data', 'code': 1,
     'needs': ['turnover'], 'provides': ['growth'], 'skip': 'identity', 'multiplex': True,
     'stream': 'channels', 'short': 'by condition: {by_condition}',
     'desc': 'Cell growth rate from the lower edge of the turnover-rate distribution '
             '(stable proteins turn over by dilution only).',
     'fields': [
         {'key': 'by_condition', 'label': 'Separately per condition', 'type': 'bool',
          'default': False},
     ]},
    {'id': 'turnover_rates', 'title': 'Synthesis and degradation', 'kind': 'data', 'code': 1,
     'needs': ['turnover', 'quant', 'qcmat', 'growth?'], 'provides': [], 'skip': 'off',
     'multiplex': True, 'stream': 'channels', 'short': 'doubling time {doubling_time}',
     'desc': 'Steady-state k_deg = k - ln2 / doubling time and k_syn = k x abundance, '
             'compared between conditions.',
     'fields': [
         {'key': 'doubling_time', 'label': 'Doubling time', 'type': 'float', 'default': None,
          'optional': True, 'placeholder': 'from the growth-rate estimate',
          'help': 'Same units as the pulse times. Blank: use the growth-rate estimate above.'},
     ]},
]

# Plots: drawn from their data node's (or an ancestor's) outputs.
PLOTS = [
    {'id': 'plot_ids', 'code': 2, 'title': 'Identifications per run', 'icon': 'ID',
     'needs': ['runs'], 'attach': ['samples'], 'fields': []},
    {'id': 'plot_quantities', 'code': 2, 'title': 'Intensity distributions', 'icon': 'Box',
     'needs': ['qcmat', 'features?'], 'attach': ['qc_matrix'],
     'fields': [{'key': 'kept_only', 'label': 'Kept proteins only (feature cut)',
                 'type': 'bool', 'default': False}]},
    {'id': 'plot_pg_counts', 'code': 2, 'title': 'Protein groups per sample', 'icon': 'PG',
     'needs': ['qcmat'], 'attach': ['qc_matrix'], 'fields': []},
    {'id': 'plot_pg_hist', 'title': 'Protein group count distribution', 'icon': 'Hst',
     'needs': ['qcmat'], 'attach': [], 'fields': []},
    {'id': 'plot_id_depth', 'code': 2, 'title': 'ID depth by condition', 'icon': 'Dep',
     'needs': ['ids', 'qcmat'], 'attach': ['qc_matrix'],
     'fields': [{'key': 'kind', 'label': 'Style', 'type': 'enum', 'default': 'box',
                 'choices': ['box', 'violin']}]},
    {'id': 'plot_missingness', 'code': 2, 'title': 'Missingness heatmap', 'icon': 'NA',
     'needs': ['qcmat'], 'attach': ['qc_matrix'], 'fields': []},
    {'id': 'plot_missing_vs_intensity', 'code': 2, 'title': 'Missingness vs intensity', 'icon': 'MvI',
     'needs': ['qcmat'], 'attach': ['qc_matrix'], 'fields': []},
    {'id': 'plot_cv', 'title': 'CV per condition', 'icon': 'CV',
     'needs': ['qcmat'], 'attach': ['qc_matrix'], 'fields': []},
    {'id': 'plot_rank_abundance', 'code': 2, 'title': 'Rank abundance', 'icon': 'Rnk',
     'needs': ['qcmat'], 'attach': [], 'fields': []},
    {'id': 'plot_sample_corr', 'code': 2, 'title': 'Sample correlation', 'icon': 'Cor',
     'needs': ['qcmat', 'quant?', 'matrix?', 'features?'], 'attach': ['qc_matrix'],
     'desc': 'Uses the most processed matrix at its node (corrected, quantified, or the QC '
             'matrix).', 'fields': []},
    {'id': 'plot_id_overlap', 'code': 2, 'title': 'Shared identifications', 'icon': 'Ovl',
     'needs': ['clean', 'runs', 'features?', 'psets?'], 'new_needs': ['psets'],
     'attach': ['feature_cut'],
     'desc': 'Heatmaps of the protein groups and precursors shared between runs and between '
             'conditions (or batches, sources, subjects), before and after the QC cuts '
             '(dropped runs, the feature cut); optionally only the groups of some protein sets.',
     'fields': [{'key': 'id_qval', 'label': 'Identified at Q.Value and PG.Q.Value <=',
                 'type': 'float', 'default': 0.01},
                {'key': 'group_by', 'label': 'Groups of runs', 'type': 'enum',
                 'default': 'condition', 'key_default': True,
                 'choices': ['condition', 'batch', 'source', 'subject']},
                {'key': 'only_sets', 'label': 'Only protein groups in the sets', 'type': 'list',
                 'default': [], 'key_default': True, 'placeholder': 'all',
                 'help': 'Names from a Protein sets step above (e.g. dros.clean).'},
                {'key': 'match', 'label': 'Protein groups match', 'type': 'enum',
                 'default': 'group', 'key_default': True, 'choices': ['group', 'accession'],
                 'labels': {'group': 'By whole group id',
                            'accession': 'By accession (groups sharing an accession match)'}}]},
    {'id': 'plot_set_counts', 'title': 'Protein sets per run', 'icon': 'Set',
     'needs': ['psets', 'runs?'], 'attach': ['protein_sets'],
     'desc': 'Protein groups (or peptides) identified in each run, stacked by their category '
             'in a shared-precursor comparison (clean / mixed / degen / contaminant) or by '
             'protein set; single-peptide groups in that run hatched. Runs in blocks by '
             'batch, condition or source when attached below the Samples step. Uses the '
             'Protein sets step\'s counts (before contaminant removal).',
     'fields': [
         {'key': 'stack', 'label': 'Stack by', 'type': 'text', 'default': '',
          'placeholder': 'the first comparison, else the organisms',
          'help': 'A comparison of the Protein sets step ("dros vs human"), or set names '
                  '(a group counts in the first of them it is in; the rest are "other").'},
         {'key': 'unit', 'label': 'Count', 'type': 'enum', 'default': 'protein_groups',
          'choices': ['protein_groups', 'peptides'],
          'labels': {'protein_groups': 'Protein groups',
                     'peptides': 'Peptides (each counted with its protein group)'}},
         {'key': 'only', 'label': 'Only protein groups in the sets', 'type': 'list',
          'default': [], 'placeholder': 'all'},
         {'key': 'single', 'label': 'Hatch single-peptide groups', 'type': 'bool',
          'default': True},
         {'key': 'group_by', 'label': 'Blocks of runs by', 'type': 'enum', 'default': 'batch',
          'choices': ['batch', 'condition', 'source', 'none']},
         {'key': 'kept_only', 'label': 'Kept runs only', 'type': 'bool', 'default': True},
     ]},
    {'id': 'plot_set_heatmap', 'title': 'Protein set quantities', 'icon': 'SHm',
     'needs': ['psets', 'runs?'], 'attach': [],
     'desc': 'PG.MaxLFQ of the protein groups of some sets across runs (or groups of runs: '
             'mean over the runs identifying the group), with a wide table: per column its '
             'log2 PG.MaxLFQ and number of precursors, and the groups\' organism, sets and '
             'shared-precursor categories (with the partner).',
     'fields': [
         {'key': 'sets', 'label': 'Protein sets', 'type': 'list', 'default': [],
          'placeholder': 'e.g. dros.clean'},
         {'key': 'per', 'label': 'Columns', 'type': 'enum', 'default': 'run',
          'choices': ['run', 'condition', 'batch', 'source']},
         {'key': 'order', 'label': 'Rows ordered by', 'type': 'enum', 'default': 'abundance',
          'choices': ['abundance', 'presence', 'name'],
          'labels': {'abundance': 'Mean abundance', 'presence': 'Columns identified, then '
                     'abundance', 'name': 'Name'}},
         {'key': 'top_n', 'label': 'Rows shown (0: all)', 'type': 'int', 'default': 100},
         {'key': 'label', 'label': 'Row labels', 'type': 'enum', 'default': 'genes',
          'choices': ['genes', 'names', 'group']},
         {'key': 'kept_only', 'label': 'Kept runs only', 'type': 'bool', 'default': True},
     ]},
    {'id': 'plot_set_summary', 'title': 'Precursors per protein group', 'icon': 'PpG',
     'needs': ['psets', 'runs?'], 'attach': ['protein_sets'],
     'desc': 'Geometric mean of the precursors identified per protein group, by shared-precursor '
             'category and group of runs; with the distribution per category.',
     'fields': [
         {'key': 'compare', 'label': 'Comparison', 'type': 'text', 'default': '',
          'placeholder': 'the first', 'help': 'As in the Protein sets step, e.g. "dros vs human".'},
         {'key': 'per', 'label': 'Rows', 'type': 'enum', 'default': 'condition',
          'choices': ['all', 'run', 'condition', 'batch', 'source']},
         {'key': 'kept_only', 'label': 'Kept runs only', 'type': 'bool', 'default': True},
     ]},
    {'id': 'plot_set_enrich', 'title': 'Set enrichment overlap', 'icon': 'SEo',
     'needs': ['set_enrich?', 'enrich?'], 'new_needs': ['enrich'],
     'attach': ['set_enrich'],
     'desc': 'Significant terms of each list and the fraction of one list\'s terms found in '
             'another\'s, with the top terms per list (below an Enrichment step on protein '
             'sets).',
     'fields': [{'key': 'top_n', 'label': 'Terms per list', 'type': 'int', 'default': 10}]},
    {'id': 'plot_runs_per_protein', 'title': 'Runs per protein', 'icon': 'RpP',
     'needs': ['qcmat'], 'attach': ['feature_cut'], 'fields': []},
    {'id': 'plot_quant_qc', 'title': 'QC matrix vs quantification', 'icon': 'QvQ',
     'needs': ['quant', 'qcmat'], 'attach': ['quant'], 'fields': []},
    {'id': 'plot_pca', 'code': 2, 'title': 'PCA', 'icon': 'PCA',
     'needs': ['quant', 'qcmat', 'matrix?', 'features?'], 'attach': ['quant', 'correct'],
     'desc': 'Corrected matrix when attached below the covariate correction.', 'fields': []},
    {'id': 'plot_mds', 'code': 2, 'title': 'SE-weighted MDS', 'icon': 'MDS',
     'needs': ['quant', 'qcmat', 'matrix?', 'features?'], 'attach': ['quant', 'correct'],
     'fields': [{'key': 'mds_top', 'label': 'Top proteins per pair', 'type': 'int',
                 'default': 500}]},
    {'id': 'plot_volcano', 'code': 2, 'title': 'Volcano', 'icon': 'Vol',
     'needs': ['de', 'features?'], 'attach': ['de_fit'],
     'fields': [{'key': 'volcano_xlim', 'label': '|log FC| axis limit', 'type': 'float',
                 'default': 4.0},
                {'key': 'volcano_ylim', 'label': '-log10 p axis limit', 'type': 'float',
                 'default': 25.0}]},
    {'id': 'plot_pval_hist', 'title': 'P-value histograms', 'icon': 'p',
     'needs': ['de'], 'attach': ['de_fit'],
     'desc': 'Flat with a peak near 0 when the test is calibrated.', 'fields': []},
    {'id': 'plot_ma', 'code': 2, 'title': 'MA plots', 'icon': 'MA',
     'needs': ['de', 'quant', 'features?'], 'attach': ['de_fit'],
     'fields': [{'key': 'adj_p', 'label': 'Highlight adj. p below', 'type': 'float',
                 'default': 0.05}]},
    {'id': 'plot_se_trend', 'code': 2, 'title': 'SE vs abundance', 'icon': 'SA',
     'needs': ['de', 'quant'], 'attach': [],
     'desc': 'Standard error of each comparison against mean abundance (mean-variance '
             'trend).', 'fields': []},
    {'id': 'plot_de_overlap', 'title': 'DE overlap', 'icon': 'Ups',
     'needs': ['de', 'features?'], 'attach': ['de_fit'],
     'fields': [{'key': 'adj_p', 'label': 'Significant at adj. p below', 'type': 'float',
                 'default': 0.05}]},
    {'id': 'plot_de_heatmap', 'code': 2, 'title': 'Top DE heatmap', 'icon': 'Map',
     'needs': ['de', 'quant', 'qcmat', 'matrix?', 'features?'], 'attach': ['correct'],
     'fields': [{'key': 'top_n', 'label': 'Proteins', 'type': 'int', 'default': 50},
                {'key': 'adj_p', 'label': 'adj. p below', 'type': 'float', 'default': 0.05}]},
    {'id': 'plot_enrich_dot', 'title': 'Enrichment dot plot', 'icon': 'Dot',
     'needs': ['enrich'], 'attach': ['enrich'],
     'fields': [{'key': 'top_n', 'label': 'Terms per list', 'type': 'int', 'default': 15}]},
    {'id': 'plot_compartments', 'title': 'Compartments', 'icon': 'Loc',
     'needs': ['annot'], 'attach': ['annotate'],
     'desc': 'Per comparison: how much more (or less) common each compartment is among the '
             'up / down proteins than among all measured proteins.', 'fields': []},
    {'id': 'plot_complexes', 'title': 'Complex subunits', 'icon': 'Cpx',
     'needs': ['annot'], 'attach': ['annotate'],
     'desc': 'Per comparison: the complexes most changed, one dot per subunit coloured by '
             'its fold change (hollow: not measured).',
     'fields': [{'key': 'top_n', 'label': 'Complexes per comparison', 'type': 'int',
                 'default': 25}]},
    {'id': 'plot_string', 'title': 'STRING network', 'icon': 'Net',
     'needs': ['string'], 'attach': ['string_network'],
     'desc': 'Per comparison: the proteins with interactions, coloured by fold change.',
     'fields': [{'key': 'label_max', 'label': 'Label at most this many proteins',
                 'type': 'int', 'default': 80}]},
    {'id': 'plot_rna_de_overlap', 'title': 'DE: protein vs RNA', 'icon': 'PvR',
     'needs': ['rna_de', 'rna', 'de', 'features?'], 'attach': ['rna_de'],
     'desc': 'Per comparison, on genes measured in both: DE genes shared (up / down) with '
             'Fisher\'s test of the overlap, fold changes against each other, and the '
             'concordance of the top-k lists.',
     'fields': [
         {'key': 'criterion', 'label': 'DE genes', 'type': 'enum', 'default': 'adj_p',
          'choices': ['adj_p', 'top_n'],
          'labels': {'adj_p': 'Adjusted p below a cutoff', 'top_n': 'Top N by p-value'}},
         {'key': 'adj_p', 'label': 'adj. p below', 'type': 'float', 'default': 0.05,
          'when': {'criterion': 'adj_p'}},
         {'key': 'fc_min', 'label': 'and |log2 FC| at least', 'type': 'float', 'default': 0.0,
          'when': {'criterion': 'adj_p'}},
         {'key': 'top_n', 'label': 'Top N', 'type': 'int', 'default': 200,
          'when': {'criterion': 'top_n'}},
         {'key': 'method', 'label': 'Fold-change correlation', 'type': 'enum',
          'default': 'spearman', 'choices': ['spearman', 'pearson']},
     ]},
    {'id': 'plot_rna_go_overlap', 'title': 'Enrichment: protein vs RNA', 'icon': 'GvR',
     'needs': ['rna_de', 'enrich'], 'attach': ['rna_de'],
     'desc': 'Per comparison and direction: significant terms found for proteins, RNA or '
             'both, and the terms shared.',
     'fields': [{'key': 'top_n', 'label': 'Shared terms shown', 'type': 'int', 'default': 25}]},
]
for _p in PLOTS:
    _p.update(kind='plot', code=_p.get('code', 1), provides=[], skip='off')
    _p.setdefault('desc', '')
for _s in STEPS:
    _s.setdefault('desc', '')

ALL_STEPS = STEPS + PLOTS
STEP_IDS = [s['id'] for s in ALL_STEPS]
_BY_ID = {s['id']: s for s in ALL_STEPS}


def step(step_id):
    try:
        return _BY_ID[step_id]
    except KeyError:
        raise ValueError(f'unknown step {step_id!r}')


def needs(s):
    """[(artifact, optional)] of a step."""
    return [(n.rstrip('?'), n.endswith('?')) for n in s['needs']]


# ---------------------------------------------------------------------------
# Templates: the default workflow
# ---------------------------------------------------------------------------

_CHAIN = ['precursor_filter', 'peptide_filter', 'protein_sets', 'contaminants', 'protein_select',
          'samples',
          'run_filter',
          'run_cut', 'qc_matrix', 'outlier_qc', 'feature_cut', 'normalize', 'quant',
          'de_fit', 'correct', 'enrich', 'annotate', 'cluster_profiles']
_SKIPPED = {'peptide_filter', 'protein_sets', 'protein_select', 'run_cut', 'outlier_qc', 'normalize', 'cluster_profiles',
            'channel_norm', 'growth_rate', 'turnover_rates', 'turnover_fit'}
_DEFAULT_PLOTS = {
    'samples': ['plot_ids'],
    'qc_matrix': ['plot_quantities', 'plot_pg_counts', 'plot_id_depth', 'plot_missingness',
                  'plot_missing_vs_intensity', 'plot_cv', 'plot_sample_corr'],
    'feature_cut': ['plot_runs_per_protein', 'plot_id_overlap'],
    'quant': ['plot_quant_qc', 'plot_pca', 'plot_mds'],
    'de_fit': ['plot_volcano', 'plot_pval_hist', 'plot_ma', 'plot_de_overlap'],
    'correct': ['plot_pca', 'plot_mds', 'plot_de_heatmap', 'plot_sample_corr'],
    'enrich': ['plot_enrich_dot'],
    'annotate': ['plot_compartments', 'plot_complexes'],
    'protein_sets': ['plot_set_counts', 'plot_set_summary'],
}


class _Ids:
    def __init__(self, taken=()):
        self.taken = set(taken)

    def new(self, prefix='n'):
        i = 1
        while f'{prefix}{i}' in self.taken:
            i += 1
        self.taken.add(f'{prefix}{i}')
        return f'{prefix}{i}'


def _add(cfg, ids, step_id, parent, params=None, skip=None, label=''):
    nid = ids.new('p' if step(step_id)['kind'] == 'plot' else 'n')
    cfg['nodes'][nid] = {'step': step_id, 'parent': parent, 'params': dict(params or {}),
                         'skip': step_id in _SKIPPED if skip is None else bool(skip)}
    if label:
        cfg['nodes'][nid]['label'] = label
    cfg['order'].append(nid)
    return nid


def _chain(cfg, ids, parent, steps, params=None, skip=None):
    """Append steps (with their default plots) below parent; {step: node id}."""
    out = {}
    for sid in steps:
        parent = _add(cfg, ids, sid, parent, (params or {}).get(sid),
                      (skip or {}).get(sid))
        out[sid] = parent
        for pid in _DEFAULT_PLOTS.get(sid, []):
            _add(cfg, ids, pid, parent, (params or {}).get(pid))
    return out


def template(multiplexed=False, total=False, turnover=False, report='', params=None,
             skip=None):
    """The default workflow as a config: a linear chain for a label-free
    report; for a multiplexed one, a per-channel branch (with the turnover
    steps, skipped unless *turnover*) and, with *total*, a total-protein
    branch. *params* / *skip*: {step: ...} applied to every node of a step
    (the stream of channel_split is set per branch)."""
    params = {k: dict(v) for k, v in (params or {}).items()}
    params.setdefault('read', {})['report'] = report or params.get('read', {}).get('report', '')
    skip = dict(skip or {})
    cfg = {'version': CONFIG_VERSION, 'nodes': {}, 'order': [], 'ui': {'hidden': []}}
    ids = _Ids()
    root = _add(cfg, ids, 'read', None, params.get('read'))
    if not multiplexed:
        _chain(cfg, ids, root, _CHAIN, params, skip)
        return cfg
    norm = _add(cfg, ids, 'channel_norm', root, params.get('channel_norm'),
                skip.get('channel_norm'))
    streams = [('channels', 'Per channel')] + ([('total', 'Total protein')] if total else [])
    for stream, label in streams:
        sp = dict(params.get('channel_split') or {}, stream=stream)
        split = _add(cfg, ids, 'channel_split', norm, sp, False, label=label)
        nodes = _chain(cfg, ids, split, _CHAIN, params, skip)
        if stream == 'channels':
            tsk = {'turnover_fit': not turnover}
            _chain(cfg, ids, nodes['de_fit'], ['turnover_fit', 'growth_rate', 'turnover_rates'],
                   params, dict(skip, **tsk))
    return cfg


# ---------------------------------------------------------------------------
# Coercing parameter values
# ---------------------------------------------------------------------------

def _words(v):
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [str(x).strip() for x in v if str(x).strip()]
    return str(v).replace(',', ' ').split()


def _lines(v):
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [str(x).strip() for x in v if str(x).strip()]
    return [x.strip() for x in str(v).splitlines() if x.strip()]


def _coerce(f, v, where):
    t = f['type']
    blank = v is None or (isinstance(v, str) and not v.strip())
    if blank and t not in ('list', 'lines', 'multi', 'bool', 'text', 'condition', 'path'):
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
    if t == 'lines':
        return _lines(v)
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
    if t == 'rna_samples':
        return _coerce_rna_samples(v, where)
    raise ValueError(f'{where}: unknown field type {t!r}')


def _coerce_rna_samples(rows, where):
    """RNA samples table: [{sample, include, condition, run}]; run is the
    matched protein run ('' for none)."""
    if not isinstance(rows, list):
        raise ValueError(f'{where}: expected a list of samples')
    out, seen = [], set()
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or not str(r.get('sample') or '').strip():
            raise ValueError(f'{where}: row {i + 1} has no sample name')
        name = str(r['sample']).strip()
        if name in seen:
            raise ValueError(f'{where}: sample {name!r} is listed twice')
        seen.add(name)
        out.append({'sample': name,
                    'include': _coerce({'type': 'bool'}, r.get('include', True), where),
                    'condition': str(r.get('condition') or '').strip(),
                    'run': str(r.get('run') or '').strip()})
    return out


def _num(v, what):
    if v is None or str(v).strip() == '':
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        raise ValueError(f'{what} must be a number (got {v!r})')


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
        row = {'run': run,
               'include': _coerce({'type': 'bool'}, r.get('include', True), where),
               'batch': str(r.get('batch') or 'all').strip() or 'all',
               'condition': str(r.get('condition') or 'unknown').strip() or 'unknown',
               'time': _num(r.get('time'), f'{where}: time for {run!r}')}
        subject = str(r.get('subject') or '').strip()
        if subject:
            row['subject'] = subject
        cov = r.get('covariates') or {}
        if not isinstance(cov, dict):
            raise ValueError(f'{where}: covariates for {run!r} must be a mapping')
        cov = {str(k).strip(): _num(v, f'{where}: covariate {k!r} of {run!r}')
               for k, v in sorted(cov.items()) if str(k).strip()}
        if cov:
            row['covariates'] = cov
        out.append(row)
    return out


def params_of(step_id, given, where=None):
    """A node's full parameters (defaults filled in), checked."""
    s = step(step_id)
    where = where or step_id
    given = given or {}
    keys = {f['key'] for f in s['fields']}
    extra = sorted(set(given) - keys)
    if extra:
        raise ValueError(f'{where}: unknown parameter(s) {", ".join(extra)}')
    return {f['key']: _coerce(f, given.get(f['key'], f['default']), f'{where}.{f["key"]}')
            for f in s['fields']}


# Folder names that say nothing about a report (autodiann / DIA-NN layout).
_GENERIC_DIRS = {'final', 'interim', 'diann-result', 'diann_result', 'diann', 'report',
                 'reports', 'result', 'results', 'out', 'output', 'input', ''}


def source_label(path):
    """A default label for a report: its file name without the extension
    unless that is just "report", else the nearest folder whose name is not
    a generic one (final, diann-result, ...)."""
    parts = str(path).replace('\\', '/').rstrip('/').split('/')
    stem = re.sub(r'\.(parquet|tsv|csv|txt)$', '', parts[-1], flags=re.I) if parts else ''
    if stem and stem.lower() not in _GENERIC_DIRS and not stem.lower().startswith('report'):
        return stem
    for d in reversed(parts[:-1]):
        if d.lower() not in _GENERIC_DIRS:
            return d
    return stem or 'report'


def report_sources(p):
    """[(label, path)] of the Read report step: the report first, then the
    further reports ("path" or "label = path" lines). Labels are unique: a
    repeated default label gets -2, -3, ...; a repeated given one is an error."""
    given = [(p.get('report_label') or '', p.get('report') or '')]
    for line in p.get('more_reports') or []:
        lab, sep, path = line.partition('=')
        if not sep or lab.strip().startswith('/'):
            lab, path = '', line
        given.append((lab.strip(), path.strip()))
    out, seen = [], set()
    for lab, path in given:
        if lab and lab in seen:
            raise ValueError(f'two reports are labelled {lab!r}')
        if not lab:
            base = lab = source_label(path)
            i = 2
            while lab in seen:
                lab, i = f'{base}-{i}', i + 1
        if '/' in lab or ':' in lab:
            raise ValueError(f'report label {lab!r}: no "/" or ":" in a label')
        seen.add(lab)
        out.append((lab, path))
    return out


# -- protein set rules ------------------------------------------------------------------
# "name = rule" lines of the Protein sets step. A rule is parsed into a tree:
# ('or', a, b), ('and', a, b), ('not', a), ('atom', kind, value) or
# ('cmp', what, op, number); stages.py evaluates it on the protein groups.
SET_ATOMS = ('organism', 'source', 'contains', 'regex', 'ids', 'set')
SET_FLAGS = ('contaminant', 'shared')
SET_COUNTS = ('peptides', 'precursors', 'runs')
_SET_TOKEN = re.compile(r"""\s*(?:(?P<p>[()&|])|(?P<cmp>(?:peptides|precursors|runs))\s*"""
                        r"""(?P<op><=|>=|=|<|>)\s*(?P<num>\d+(?:\.\d+)?)"""
                        r"""|(?P<atom>[a-z]+):(?:"(?P<q>[^"]*)"|(?P<v>[^\s()&|]+))"""
                        r"""|(?P<word>[a-z]+))""")
SET_NAME = re.compile(r'[A-Za-z0-9_.+-]{1,64}')


def _set_tokens(text):
    pos, out = 0, []
    text = text.strip()
    while pos < len(text):
        m = _SET_TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise ValueError(f'cannot read {text[pos:]!r}')
        pos = m.end()
        if m['p']:
            out.append(m['p'])
        elif m['cmp']:
            out.append(('cmp', m['cmp'], m['op'], float(m['num'])))
        elif m['atom']:
            if m['atom'] not in SET_ATOMS:
                raise ValueError(f'unknown rule {m["atom"]}: (one of {", ".join(SET_ATOMS)})')
            val = m['q'] if m['q'] is not None else m['v']
            if not val:
                raise ValueError(f'{m["atom"]}: needs a value')
            if m['atom'] == 'regex':
                try:
                    re.compile(val)
                except re.error as e:
                    raise ValueError(f'regex:{val}: {e}')
            out.append(('atom', m['atom'], val))
        elif m['word'] in SET_FLAGS:
            out.append(('atom', m['word'], ''))
        elif m['word'] == 'not':
            out.append('not')
        else:
            raise ValueError(f'unknown word {m["word"]!r}')
        while pos < len(text) and text[pos].isspace():
            pos += 1
    return out


def parse_set_rule(text):
    """The tree of one set rule (see SET_ATOMS); ValueError if malformed."""
    toks = _set_tokens(text)
    if not toks:
        raise ValueError('empty rule')
    i = 0

    def peek():
        return toks[i] if i < len(toks) else None

    def take():
        nonlocal i
        i += 1
        return toks[i - 1]

    def expr():
        a = conj()
        while peek() == '|':
            take()
            a = ('or', a, conj())
        return a

    def conj():
        a = unary()
        while peek() == '&':
            take()
            a = ('and', a, unary())
        return a

    def unary():
        t = peek()
        if t is None:
            raise ValueError('the rule ends too early')
        if t == 'not':
            take()
            return ('not', unary())
        if t == '(':
            take()
            a = expr()
            if peek() != ')':
                raise ValueError('a bracket is not closed')
            take()
            return a
        if isinstance(t, tuple):
            return take()
        raise ValueError(f'unexpected {t!r}')
    tree = expr()
    if i != len(toks):
        raise ValueError(f'unexpected {toks[i]!r}')
    return tree


def set_refs(tree):
    """Set names a rule refers to (set:name)."""
    if tree[0] in ('or', 'and'):
        return set_refs(tree[1]) | set_refs(tree[2])
    if tree[0] == 'not':
        return set_refs(tree[1])
    return {tree[2]} if tree[0] == 'atom' and tree[1] == 'set' else set()


def parse_sets(lines):
    """[(name, tree)] of the Protein sets step's lines; a rule may use only
    sets defined above it (and the automatic per-organism / per-source sets,
    checked when the step runs)."""
    out, seen = [], set()
    for line in lines or []:
        name, sep, rule = line.partition('=')
        name = name.strip()
        if not sep or not SET_NAME.fullmatch(name):
            raise ValueError(f'{line!r}: write "name = rule" (name: letters, digits, _ . + -)')
        if name in seen:
            raise ValueError(f'set {name!r} is defined twice')
        try:
            tree = parse_set_rule(rule)
        except ValueError as e:
            raise ValueError(f'set {name}: {e}')
        out.append((name, tree))
        seen.add(name)
    return out


SHARING = ('clean', 'mixed', 'degen', 'contaminant')


def parse_compare(lines):
    """[(query, reference, prefix)] of the Protein sets step's comparisons;
    prefix names their sets (prefix.clean, ...)."""
    pairs = []
    for line in lines or []:
        m = re.fullmatch(r'\s*(\S+)\s+vs\s+(\S+)\s*', line)
        if not m or not SET_NAME.fullmatch(m[1]) or not SET_NAME.fullmatch(m[2]):
            raise ValueError(f'{line!r}: write "set vs set"')
        if m[1] == m[2]:
            raise ValueError(f'{line!r}: compare two different sets')
        if (m[1], m[2]) in pairs:
            raise ValueError(f'{line!r} is listed twice')
        pairs.append((m[1], m[2]))
    n = {}
    for q, _ in pairs:
        n[q] = n.get(q, 0) + 1
    return [(q, r, q if n[q] == 1 else f'{q}.vs.{r}') for q, r in pairs]


def _check_params(step_id, p, where):
    """Checks across the parameters of one (not skipped) node."""
    if step_id == 'read' and not p['report']:
        raise ValueError(f'{where}.report: choose the DIA-NN report')
    if step_id == 'protein_sets':
        try:
            parse_sets(p['sets'])
        except ValueError as e:
            raise ValueError(f'{where}.sets: {e}')
        try:
            parse_compare(p['compare'])
        except ValueError as e:
            raise ValueError(f'{where}.compare: {e}')
    if step_id == 'read':
        try:
            srcs = report_sources(p)
        except ValueError as e:
            raise ValueError(f'{where}.more_reports: {e}')
        paths = [x for _, x in srcs]
        if len(set(paths)) < len(paths):
            raise ValueError(f'{where}.more_reports: a report is listed twice')
    if step_id == 'channel_norm' and not p['normalize_channel']:
        raise ValueError(f'{where}.normalize_channel: give the spike-in channel, or skip '
                         'this step')
    if step_id == 'channel_split' and p['stream'] == 'total' and not p['sum_channels']:
        raise ValueError(f'{where}.sum_channels: give the channels to sum')
    if step_id == 'run_cut' and p['run_cut'] == 'manual' and p['run_cut_threshold'] is None:
        raise ValueError(f'{where}.run_cut_threshold: give the threshold for a manual run cut')
    if step_id == 'samples':
        if p['samples'] is not None and (p['batch_substrings'] or p['condition_substrings']):
            raise ValueError(f'{where}: give samples or substring mappings, not both')
        if p['samples'] is not None and not any(r['include'] for r in p['samples']) \
                and not p['force_keep']:
            raise ValueError(f'{where}.samples: no runs are included')
    if step_id == 'de_fit':
        if p['dea_scheme'] == 'reference' and not p['reference_condition']:
            raise ValueError(f'{where}.reference_condition: choose a reference condition, '
                             'or another comparison scheme')
        if p['dea_scheme'] == 'custom' and not p['contrasts']:
            raise ValueError(f'{where}.contrasts: give at least one contrast')
        if p['covariates_csv'] and p['extra_covariates']:
            raise ValueError(f'{where}: give a covariates CSV or extra_covariates, not both')
        if p['treat_lfc'] < 0:
            raise ValueError(f'{where}.treat_lfc: must be 0 or more')
    if step_id == 'rna_load':
        if not p['rna_path']:
            raise ValueError(f'{where}.rna_path: choose the RNA table')
        if p['rna_samples'] is not None and sum(r['include'] for r in p['rna_samples']) < 2:
            raise ValueError(f'{where}.rna_samples: include at least 2 samples')
    if step_id == 'rna_de' and p['dea_scheme'] == 'reference' and not p['reference_condition']:
        raise ValueError(f'{where}.reference_condition: give the RNA reference condition')
    if step_id == 'turnover_fit' and not (p['turnover_new'] and p['turnover_old']):
        raise ValueError(f'{where}: give both new and pre-existing channels')
    if step_id in ('cluster_profiles',) and p['k'] < 2:
        raise ValueError(f'{where}.k: at least 2 clusters')


# ---------------------------------------------------------------------------
# The tree: structure, providers, keys
# ---------------------------------------------------------------------------

def is_v1(config):
    return bool(config) and 'nodes' not in config and (
        config.get('version', 1) == 1 or 'stages' in config)


def resolve(config, multiplexed=None):
    """The checked tree of a config.

    Returns ``{'nodes': {id: node}, 'order': [ids, parents first], 'roots': [...]}``
    where each node has ``step``, ``kind``, ``parent``, ``children``,
    ``params`` (full, checked), ``skip``, ``label``, ``active`` (not skipped
    and applicable), ``na`` (why not applicable, or ''), ``providers``
    ({artifact: node id or None}) and ``error`` (a problem with what it reads,
    e.g. no ancestor provides an artifact it needs; '' if none).

    *multiplexed*: whether the report is multiplexed (None while unknown:
    multiplex steps then count as applicable). Raises ValueError on a
    structural or parameter problem.
    """
    config = config or {}
    if is_v1(config):
        raise ValueError('version-1 config: convert it with migrate_v1')
    if config.get('version') != CONFIG_VERSION:
        raise ValueError(f'config version {config.get("version")} is not supported '
                         f'(this proteomeio reads version {CONFIG_VERSION})')
    given = config.get('nodes') or {}
    if not isinstance(given, dict) or not given:
        raise ValueError('the analysis has no steps')
    nodes = {}
    for nid, n in given.items():
        if not NODE_ID.fullmatch(str(nid)):
            raise ValueError(f'invalid node id {nid!r}')
        if not isinstance(n, dict):
            raise ValueError(f'node {nid}: expected a mapping')
        s = step(n.get('step'))
        nodes[nid] = {'id': nid, 'step': s['id'], 'kind': s['kind'],
                      'parent': n.get('parent') or None, 'children': [],
                      'skip': bool(n.get('skip')), 'label': str(n.get('label') or ''),
                      'raw': n.get('params') or {}}
    order_hint = {nid: i for i, nid in enumerate(config.get('order') or [])}
    for nid in sorted(nodes, key=lambda x: (order_hint.get(x, 1e9), x)):
        n = nodes[nid]
        p = n['parent']
        if p is None:
            continue
        if p not in nodes:
            raise ValueError(f'node {nid}: parent {p!r} does not exist')
        if nodes[p]['kind'] == 'plot':
            raise ValueError(f'node {nid}: a plot ({p}) cannot have steps below it')
        nodes[p]['children'].append(nid)
    roots = [nid for nid, n in nodes.items() if n['parent'] is None]
    if len(roots) != 1 or nodes[roots[0]]['step'] != 'read':
        raise ValueError('the analysis must start with exactly one Read report step')
    # Parents-first order (depth-first, children in sibling order); detects cycles.
    order, stack = [], [roots[0]]
    while stack:
        nid = stack.pop()
        order.append(nid)
        stack.extend(reversed(nodes[nid]['children']))
    if len(order) != len(nodes):
        raise ValueError('the steps do not form a tree (a cycle or an unreachable step)')
    for nid in order:
        n = nodes[nid]
        s = step(n['step'])
        where = f'{nid} ({s["title"]})'
        n['params'] = params_of(s['id'], n.pop('raw'), where)
        if s['kind'] == 'plot' and n['parent'] is None:
            raise ValueError(f'{where}: a plot needs a step to hang off')
        n['na'] = ''
        if s.get('multiplex') and multiplexed is False:
            n['na'] = 'label-free report'
        # A plot of a skipped step is not drawn.
        n['active'] = not n['skip'] and not n['na'] and not (
            s['kind'] == 'plot' and not nodes[n['parent']]['active'])
        if n['active']:
            _check_params(s['id'], n['params'], where)
    for nid in order:
        _providers(nodes, nid, multiplexed)
    return {'nodes': nodes, 'order': order, 'roots': roots}


def ancestors(nodes, nid, inclusive=False):
    out = [nid] if inclusive else []
    p = nodes[nid]['parent']
    while p is not None:
        out.append(p)
        p = nodes[p]['parent']
    return out


def _providers(nodes, nid, multiplexed):
    n = nodes[nid]
    s = step(n['step'])
    # A plot reads from its own data node too; a step only from above.
    chain = ancestors(nodes, nid, inclusive=False)
    prov, errs = {}, []
    for art, optional in needs(s):
        got = next((a for a in chain if nodes[a]['active']
                    and art in step(nodes[a]['step'])['provides']), None)
        prov[art] = got
        cond = (s.get('needs_when') or {}).get(art)
        if cond and _params_match(n['params'], cond):
            optional = False
        if got is None and not optional:
            title = next((x['title'] for x in STEPS if art in x['provides']), art)
            errs.append(f'needs {title} above it')
    n['providers'] = prov
    if s.get('stream') and n['active']:
        st = prov.get('stream')
        if st and nodes[st]['params']['stream'] != s['stream']:
            errs.append('applies to the per-channel analysis only')
    if s['id'] == 'precursor_filter' and multiplexed and n['active'] \
            and not any(nodes[a]['step'] == 'channel_split' and nodes[a]['active']
                        for a in chain):
        errs.append('a multiplexed report needs a Channel split step above it')
    n['error'] = '; '.join(errs) if n['active'] else ''


def _file_stamp(path):
    try:
        st = os.stat(path)
        return [st.st_size, int(st.st_mtime)]
    except OSError:
        return None


def _params_match(params, cond):
    """Whether params meet cond ({key: value or [values]})."""
    return all(params.get(k) in (v if isinstance(v, list) else [v]) for k, v in cond.items())


def node_key(n, provider_keys):
    s = step(n['step'])
    files = {f['key']: _file_stamp(n['params'][f['key']])
             for f in s['fields'] if f['type'] == 'path' and n['params'].get(f['key'])}
    if s['id'] == 'read' and n['params'].get('more_reports'):
        files['more_reports'] = [_file_stamp(x) for _, x in report_sources(n['params'])[1:]]
    # Fields added to an existing step leave the key alone at their default, so
    # adding them doesn't make every earlier node of that step stale.
    params = {k: v for k, v in n['params'].items()
              if not any(f['key'] == k and f.get('key_default') and v == f['default']
                         for f in s['fields'])}
    # An optional input added to an existing step leaves the key alone while
    # nothing provides it (so earlier nodes of that step don't turn stale).
    quiet = {a for a, cond in (s.get('quiet_needs') or {}).items()
             if not _params_match(n['params'], cond)}
    reads = {a: k for a, k in provider_keys.items()
             if not (k is None and a in s.get('new_needs', ())) and a not in quiet}
    blob = json.dumps({'step': s['id'], 'code': s['code'], 'params': params,
                       'files': files, 'reads': reads}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def keys(tree):
    """{node id: key} for every active node whose inputs resolve (None otherwise)."""
    nodes, k = tree['nodes'], {}
    for nid in tree['order']:
        n = nodes[nid]
        if not n['active'] or n['error']:
            k[nid] = None
            continue
        pk = {a: (k[p] if p else None) for a, p in n['providers'].items()}
        if any(p and k[p] is None for p in n['providers'].values()):
            k[nid] = None
            continue
        k[nid] = node_key(n, pk)
    return k


def node_dir(out, step_id, key):
    return os.path.join(out, NODES_DIR, step_id, key)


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


def record(out, step_id, key):
    """The record written with a node's outputs, or None."""
    if not key:
        return None
    return read_json(os.path.join(node_dir(out, step_id, key), RECORD_FILE))


def _read_multiplexed(out, tree, k):
    root = tree['roots'][0]
    rec = record(out, 'read', k.get(root))
    return (rec or {}).get('summary', {}).get('multiplexed') if rec else None


def resolved_tree(out, config):
    """(tree, keys, multiplexed): resolved once the read step's outcome is
    known (it decides whether multiplex steps apply)."""
    tree = resolve(config)
    k = keys(tree)
    mx = _read_multiplexed(out, tree, k) if out else None
    if mx is not None:
        tree = resolve(config, multiplexed=mx)
        k = keys(tree)
    return tree, k, mx


def subtree(config, node_id):
    """node_id and every node below it, parents first."""
    kids = {}
    for nid, n in config['nodes'].items():
        kids.setdefault(n.get('parent'), []).append(nid)
    out, stack = [], [node_id]
    while stack:
        nid = stack.pop()
        out.append(nid)
        stack.extend(reversed(kids.get(nid, [])))
    return out


def fork(config, node_id, deep=True, params=None, label=''):
    """Copy a node (with everything below it when *deep*) as a new branch
    beside it; *params* updates the copy of node_id. Returns the new id of
    node_id's copy. Edits *config* in place."""
    import copy
    nodes = config['nodes']
    if nodes[node_id].get('parent') is None:
        raise ValueError('the first step cannot be forked')
    ids = _Ids(nodes)
    todo = subtree(config, node_id) if deep else [node_id]
    new = {}
    order = config.setdefault('order', [])
    for nid in todo:
        n = copy.deepcopy(nodes[nid])
        new[nid] = ids.new('p' if step(n['step'])['kind'] == 'plot' else 'n')
        n['parent'] = new.get(n.get('parent'), n.get('parent'))
        n.pop('label', None)
        nodes[new[nid]] = n
        at = order.index(nid) if nid in order else len(order) - 1
        order.insert(at + 1, new[nid])
    top = nodes[new[node_id]]
    top['params'] = dict(top.get('params') or {}, **(params or {}))
    if label:
        top['label'] = label
    return new[node_id]


def remove(config, node_id):
    """Delete a node and everything below it (outputs stay until gc)."""
    gone = set(subtree(config, node_id))
    for nid in gone:
        config['nodes'].pop(nid, None)
    config['order'] = [x for x in config.get('order', []) if x not in gone]
    ui = config.get('ui') or {}
    if 'hidden' in ui:
        ui['hidden'] = [x for x in ui['hidden'] if x not in gone]
    return sorted(gone)


def upstream_closure(tree, node_ids):
    """node_ids plus every node they (transitively) read, parents first."""
    nodes, need = tree['nodes'], set()
    todo = list(node_ids)
    while todo:
        nid = todo.pop()
        if nid in need:
            continue
        need.add(nid)
        todo.extend(p for p in nodes[nid]['providers'].values() if p)
    return [nid for nid in tree['order'] if nid in need]


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

def _diff(old, new):
    return sorted(k for k in set(old or {}) | set(new or {})
                  if (old or {}).get(k) != (new or {}).get(k))


def legacy_outputs(out):
    d = os.path.join(out, LEGACY_DIR)
    try:
        return sorted(x for x in os.listdir(d)
                      if os.path.exists(os.path.join(d, x, RECORD_FILE)))
    except OSError:
        return []


def status(out, config=None):
    """State of every node of the analysis in *out*.

    Per node: ``state`` is ``current`` (its outputs match the config),
    ``stale`` (it has outputs, made with other parameters or inputs:
    ``changed`` and ``upstream`` say which), ``missing`` (never run),
    ``skipped``, ``n/a`` (multiplex step on a label-free report), ``invalid``
    (``error`` says why), or ``running`` / ``failed`` from the last run.
    ``record`` is the newest finished record (summary, manifest), even when
    stale; ``dir`` its folder relative to *out*.
    """
    if config is None:
        config = read_json(os.path.join(out, CONFIG_FILE))
    run = read_json(os.path.join(out, NODES_DIR, RUN_FILE)) or {}
    base = {'config': config, 'nodes': [], 'run': run, 'legacy': legacy_outputs(out)}
    if config is None:
        return dict(base, error=f'no {CONFIG_FILE} in {out}')
    if is_v1(config):
        return dict(base, error='version-1 analysis: open it in the UI to convert it',
                    version=1)
    try:
        tree, k, mx = resolved_tree(out, config)
    except ValueError as e:
        return dict(base, error=str(e))
    index = read_json(os.path.join(out, NODES_DIR, INDEX_FILE)) or {}
    rows = []
    for nid in tree['order']:
        n = tree['nodes'][nid]
        key = k[nid]
        rec = record(out, n['step'], key)
        rkey = key
        last = index.get(nid) or {}
        if rec is None and last.get('key') and last.get('step') == n['step']:
            rec = record(out, n['step'], last['key'])
            rkey = last['key'] if rec else None
        if n['skip'] or (not n['active'] and not n['na']):
            state = 'skipped'
        elif n['na']:
            state = 'n/a'
        elif n['error'] or key is None:
            state = 'invalid'
        elif rec is None:
            state = 'missing'
        elif rkey == key:
            state = 'current'
        else:
            state = 'stale'
        upstream = []
        if rec and state == 'stale':
            old = rec.get('reads') or {}
            for art, p in n['providers'].items():
                if old.get(art) != (k[p] if p else None):
                    upstream.append(art)
        attempt = (run.get('nodes') or {}).get(nid) or {}
        if n['active'] and key and attempt.get('key') == key \
                and attempt.get('state') in ('running', 'failed', 'blocked'):
            state = attempt['state']
        error = n['error'] or ('' if key or not n['active'] else 'reads a step that has a problem')
        rows.append({'id': nid, 'step': n['step'], 'state': state, 'key': key,
                     'changed': _diff(rec.get('params'), n['params'])
                     if rec and state == 'stale' else [],
                     'upstream': upstream, 'record': rec,
                     'dir': os.path.join(NODES_DIR, n['step'], rkey) if rec else '',
                     'attempt': attempt, 'error': error, 'na': n['na'],
                     'providers': n['providers']})
    return dict(base, error='', nodes=rows, multiplexed=mx)


# ---------------------------------------------------------------------------
# Deleting outputs
# ---------------------------------------------------------------------------

def gc(out, config=None, legacy=False):
    """Delete node outputs that no node of the config refers to (neither its
    current key nor its last finished one), half-written ones, and with
    *legacy* the version-1 stage outputs. Returns the folders removed."""
    if config is None:
        config = read_json(os.path.join(out, CONFIG_FILE))
    removed = []
    root = os.path.join(out, NODES_DIR)
    index_path = os.path.join(root, INDEX_FILE)
    index = read_json(index_path) or {}
    keep = set()
    if config and not is_v1(config):
        tree, k, _ = resolved_tree(out, config)
        for nid, n in tree['nodes'].items():
            if k.get(nid):
                keep.add((n['step'], k[nid]))
            last = index.get(nid)
            if last and last.get('step') == n['step']:
                keep.add((last['step'], last['key']))
        index = {nid: v for nid, v in index.items() if nid in tree['nodes']}
        if os.path.isdir(root):
            write_json(index_path, index)
    if os.path.isdir(root):
        for sid in sorted(os.listdir(root)):
            d = os.path.join(root, sid)
            if not os.path.isdir(d):
                continue
            for key in sorted(os.listdir(d)):
                if (sid, key) not in keep:
                    shutil.rmtree(os.path.join(d, key), ignore_errors=True)
                    removed.append(os.path.join(NODES_DIR, sid, key))
            if not os.listdir(d):
                os.rmdir(d)
    if legacy:
        for sid in legacy_outputs(out):
            shutil.rmtree(os.path.join(out, LEGACY_DIR, sid), ignore_errors=True)
            removed.append(os.path.join(LEGACY_DIR, sid))
        for f in (os.path.join(out, LEGACY_DIR, 'run.json'),):
            if os.path.exists(f):
                os.remove(f)
        try:
            os.rmdir(os.path.join(out, LEGACY_DIR))
        except OSError:
            pass
    return removed


# ---------------------------------------------------------------------------
# Version-1 configs
# ---------------------------------------------------------------------------

def migrate_v1(cfg, multiplexed=None):
    """A version-1 config (one parameter set per stage) as the default tree
    with its parameters. *multiplexed*: from the version-1 load record when
    known; otherwise guessed from the channel settings."""
    st = (cfg or {}).get('stages') or {}
    en = (cfg or {}).get('enabled') or {}
    g = lambda sid: dict(st.get(sid) or {})  # noqa: E731
    load, qc, feat, dea = g('load'), g('qc'), g('features'), g('dea')
    explore, go, rna, turn = g('explore'), g('go'), g('rna'), g('turnover')
    if multiplexed is None:
        multiplexed = bool(load.get('channels') or load.get('sum_channels')
                           or load.get('normalize_channel') or en.get('turnover'))

    def pick(src, *names, rename=None):
        rename = rename or {}
        return {rename.get(k, k): src[k] for k in names if k in src}

    params = {
        'read': pick(load, 'report', 'contam_keywords'),
        'channel_norm': pick(load, 'normalize_channel', 'channel_qval'),
        'channel_split': pick(load, 'channels', 'sum_channels', 'channel_qval'),
        'precursor_filter': pick(load, 'qval', 'lib_pg_qval'),
        'contaminants': pick(load, 'contam_tag'),
        'samples': dict(pick(qc, 'samples', 'batch_substrings', 'condition_substrings',
                             'force_keep', 'force_drop'), **pick(load, 'id_qval')),
        'run_filter': pick(qc, 'drop_duplicates', 'min_proteins_per_run'),
        'run_cut': pick(qc, 'run_cut', 'run_cut_metric', 'run_cut_by', 'run_cut_threshold',
                        'run_cut_bw'),
        'feature_cut': pick(feat, 'feature_cut_mode', 'feature_cut_n', 'smooth_sigma'),
        'de_fit': pick(dea, 'dea_scheme', 'reference_condition', 'missingness_covariate',
                       'covariates_csv', 'extra_covariates', 'channel_contrasts'),
        'enrich': pick(go, 'go_organism', 'go_ontology', 'pval_thresh', 'fc_min', 'fc_max'),
        'turnover_fit': pick(turn, 'turnover_new', 'turnover_old', 'turnover_use_imputed',
                             'pval_thresh', 'min_points', 'min_times'),
        'plot_mds': pick(explore, 'mds_top'),
        'plot_volcano': pick(explore, 'volcano_xlim', 'volcano_ylim'),
    }
    if go.get('go_method') == 'gseapy':
        params['enrich']['go_method'] = 'gprofiler'
    run_cut = params['run_cut'].get('run_cut', 'none')
    if run_cut == 'none':
        params['run_cut'].pop('run_cut', None)
    mode = params['feature_cut'].get('feature_cut_mode', 'smooth-min')
    if mode == 'none':
        params['feature_cut'].pop('feature_cut_mode', None)
    dt = str(turn.get('doubling_time') or '').strip()
    growth_skip = True
    if dt in ('estimate', 'estimate_by_condition'):
        params['growth_rate'] = {'by_condition': dt == 'estimate_by_condition'}
        growth_skip = False
    elif dt:
        params['turnover_rates'] = {'doubling_time': dt}
    skip = {'run_cut': run_cut == 'none', 'feature_cut': mode == 'none',
            'contaminants': load.get('remove_contaminants') is False,
            'channel_norm': not load.get('normalize_channel'),
            'enrich': en.get('go') is False,
            'turnover_fit': not en.get('turnover'),
            'growth_rate': growth_skip or not en.get('turnover'),
            'turnover_rates': not (en.get('turnover') and dt)}
    new = template(multiplexed=multiplexed, total=bool(load.get('sum_channels')),
                   turnover=bool(en.get('turnover')), params=params, skip=skip)
    # Plots the version-1 explore stage was told to leave out.
    plots = explore.get('plots')
    if plots is not None:
        drop = {'pca': 'plot_pca', 'mds': 'plot_mds', 'id_depth': 'plot_id_depth',
                'volcano': 'plot_volcano'}
        gone = {v for k, v in drop.items() if k not in plots}
        for nid in [n for n, x in new['nodes'].items() if x['step'] in gone]:
            new['nodes'][nid]['skip'] = True
    if en.get('rna') and rna.get('rna_path'):
        for nid, x in list(new['nodes'].items()):
            if x['step'] == 'cluster_profiles':
                ids = _Ids(new['nodes'])
                load = _add(new, ids, 'rna_load', nid, {'rna_path': rna['rna_path']}, False)
                _add(new, ids, 'rna_corr', load, {}, False)
    # Drop parameters the new steps don't have (coercion would reject them).
    for x in new['nodes'].values():
        keys_ = {f['key'] for f in step(x['step'])['fields']}
        x['params'] = {k: v for k, v in x['params'].items() if k in keys_}
    return new


def adapt_template(config, multiplexed):
    """The default workflow for a multiplexed / label-free report, carrying
    over the parameters (and skips) of the first node of each step in
    *config*: for an analysis set up before its report was read."""
    first = {}
    for nid in config.get('order') or list(config['nodes']):
        n = config['nodes'].get(nid)
        if n and n['step'] != 'channel_split':
            first.setdefault(n['step'], n)
    params = {k: dict(v.get('params') or {}) for k, v in first.items()}
    skip = {k: bool(v.get('skip')) for k, v in first.items()}
    new = template(multiplexed=multiplexed, params=params, skip=skip)
    new['ui'] = config.get('ui') or {'hidden': []}
    return new


def needs_adapting(tree, multiplexed):
    """Whether the tree lacks the channel split a multiplexed report needs."""
    return bool(multiplexed) and not any(
        n['step'] == 'channel_split' for n in tree['nodes'].values())


def migrate_dir(out):
    """The version-2 config for the (version-1) analysis in *out*."""
    cfg = read_json(os.path.join(out, CONFIG_FILE))
    if cfg is None:
        raise ValueError(f'no readable {CONFIG_FILE} in {out}')
    if not is_v1(cfg):
        return cfg
    rec = read_json(os.path.join(out, LEGACY_DIR, 'load', RECORD_FILE))
    mx = (rec or {}).get('summary', {}).get('multiplexed')
    return migrate_v1(cfg, multiplexed=mx)


# ---------------------------------------------------------------------------
# Spec and command line
# ---------------------------------------------------------------------------

def describe():
    """The catalog as JSON-able data (for the UI)."""
    return {'version': CONFIG_VERSION, 'steps': STEPS, 'plots': PLOTS,
            'artifacts': sorted({a for s in ALL_STEPS for a in s['provides']}),
            'templates': {'labelfree': template(),
                          'multiplexed': template(multiplexed=True),
                          'multiplexed_total': template(multiplexed=True, total=True)}}


def check(config):
    """Raise ValueError if *config* cannot be saved (structure, parameters)."""
    resolve(config)


def main(argv):
    import argparse
    p = argparse.ArgumentParser(description='proteomeio analysis spec and status.')
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('describe', help='print the step catalog as JSON')
    for name in ('status', 'check', 'migrate'):
        sp = sub.add_parser(name)
        sp.add_argument('out', help='analysis folder (holds analysis.json)')
        if name == 'migrate':
            sp.add_argument('--stdin', action='store_true',
                            help='convert the version-1 config given on stdin (OUT only '
                                 'supplies its version-1 load record, if any)')
    sp = sub.add_parser('gc', help='delete outputs no node refers to')
    sp.add_argument('out')
    sp.add_argument('--legacy', action='store_true', help='also version-1 stage outputs')
    sp = sub.add_parser('template', help='print the default workflow')
    sp.add_argument('--multiplexed', action='store_true')
    sp.add_argument('--total', action='store_true')
    sp.add_argument('--report', default='')
    a = p.parse_args(argv)
    if a.cmd == 'describe':
        print(json.dumps(describe()))
        return 0
    if a.cmd == 'template':
        print(json.dumps(template(a.multiplexed, a.total, report=a.report)))
        return 0
    if a.cmd == 'status':
        print(json.dumps(status(a.out), default=str))
        return 0
    if a.cmd == 'migrate':
        try:
            if a.stdin:
                cfg = json.loads(sys.stdin.read())
                rec = read_json(os.path.join(a.out, LEGACY_DIR, 'load', RECORD_FILE))
                mx = (rec or {}).get('summary', {}).get('multiplexed')
                print(json.dumps(migrate_v1(cfg, multiplexed=mx) if is_v1(cfg) else cfg))
                return 0
            print(json.dumps(migrate_dir(a.out)))
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return 1
        return 0
    if a.cmd == 'gc':
        try:
            removed = gc(a.out, legacy=a.legacy)
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return 1
        print(json.dumps({'removed': removed}))
        return 0
    cfg = read_json(os.path.join(a.out, CONFIG_FILE))
    if cfg is None:
        print(f'no readable {CONFIG_FILE} in {a.out}', file=sys.stderr)
        return 1
    try:
        check(cfg)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 1
    print('ok')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
