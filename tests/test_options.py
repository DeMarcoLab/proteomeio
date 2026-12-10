"""Tree, keys, status, fork / remove / gc and version-1 migration (options.py).

Standard library only. Run from packages/:  python3 -m unittest discover -s proteomeio/tests
"""
import copy
import json
import os
import shutil
import tempfile
import unittest

from proteomeio import options as o


def tmpl(**kw):
    cfg = o.template(report='/data/report.parquet', **kw)
    return cfg


def by_step(cfg, step):
    return [k for k, n in cfg['nodes'].items() if n['step'] == step]


class TreeTest(unittest.TestCase):
    def test_templates_resolve(self):
        for kw in ({}, {'multiplexed': True}, {'multiplexed': True, 'total': True}):
            cfg = tmpl(**kw)
            for n in cfg['nodes'].values():
                if n['step'] == 'channel_split' and n['params'].get('stream') == 'total':
                    n['params']['sum_channels'] = ['M', 'H']
            tree = o.resolve(cfg)
            self.assertFalse([n for n in tree['nodes'].values() if n['error']], kw)
            self.assertTrue(all(o.keys(tree)[nid] for nid, n in tree['nodes'].items()
                                if n['active']))

    def test_nearest_ancestor_and_skip_pass_through(self):
        cfg = tmpl()
        tree = o.resolve(cfg)
        nodes = tree['nodes']
        quant = by_step(cfg, 'quant')[0]
        norm = by_step(cfg, 'normalize')[0]
        cont = by_step(cfg, 'contaminants')[0]
        # normalize is skipped in the template: quant reads clean from contaminants.
        self.assertTrue(nodes[norm]['skip'])
        self.assertEqual(nodes[quant]['providers']['clean'], cont)
        cfg['nodes'][norm]['skip'] = False
        tree = o.resolve(cfg)
        self.assertEqual(tree['nodes'][quant]['providers']['clean'], norm)

    def test_editing_makes_only_downstream_stale(self):
        cfg = tmpl()
        k1 = o.keys(o.resolve(cfg))
        rf = by_step(cfg, 'run_filter')[0]
        cfg['nodes'][rf]['params'] = {'min_proteins_per_run': 500}
        k2 = o.keys(o.resolve(cfg))
        changed = {nid for nid in k1 if k1[nid] != k2[nid]}
        below = set(o.subtree(cfg, rf))
        self.assertIn(rf, changed)
        self.assertTrue(changed <= below)
        # Upstream nodes and the samples plot keep their keys.
        self.assertEqual(k1[by_step(cfg, 'samples')[0]], k2[by_step(cfg, 'samples')[0]])

    def test_fork_shares_identical_upstream(self):
        cfg = tmpl()
        rc = by_step(cfg, 'run_cut')[0]
        cfg['nodes'][rc]['skip'] = False
        new = o.fork(cfg, rc, params={'run_cut': 'gmm'}, label='gmm')
        k = o.keys(o.resolve(cfg))
        self.assertNotEqual(k[rc], k[new])
        # An identical copy has identical keys all the way down (shared outputs).
        same = o.fork(cfg, rc)
        k = o.keys(o.resolve(cfg))
        old_below, new_below = o.subtree(cfg, rc), o.subtree(cfg, same)
        self.assertEqual([k[x] for x in old_below], [k[x] for x in new_below])
        self.assertEqual(cfg['nodes'][new]['label'], 'gmm')

    def test_plot_of_skipped_step_is_inactive(self):
        cfg = tmpl()
        de = by_step(cfg, 'de_fit')[0]
        cfg['nodes'][de]['skip'] = True
        tree = o.resolve(cfg)
        vol = by_step(cfg, 'plot_volcano')[0]
        self.assertFalse(tree['nodes'][vol]['active'])
        self.assertEqual(tree['nodes'][vol]['error'], '')
        enr = by_step(cfg, 'enrich')[0]
        self.assertIn('Differential abundance', tree['nodes'][enr]['error'])

    def test_structure_errors(self):
        cfg = tmpl()
        bad = copy.deepcopy(cfg)
        bad['nodes']['n2']['parent'] = 'nope'
        with self.assertRaisesRegex(ValueError, 'does not exist'):
            o.resolve(bad)
        bad = copy.deepcopy(cfg)
        p1 = by_step(bad, 'plot_ids')[0]
        bad['nodes']['n99'] = {'step': 'quant', 'parent': p1}
        with self.assertRaisesRegex(ValueError, 'plot'):
            o.resolve(bad)
        bad = copy.deepcopy(cfg)
        bad['nodes']['n2']['params'] = {'qval': 'x'}
        with self.assertRaisesRegex(ValueError, 'number'):
            o.resolve(bad)
        bad = copy.deepcopy(cfg)
        rc = by_step(bad, 'run_cut')[0]
        bad['nodes'][rc].update(skip=False, params={'run_cut': 'manual'})
        with self.assertRaisesRegex(ValueError, 'threshold'):
            o.resolve(bad)
        bad['nodes'][rc]['skip'] = True  # skipped nodes are not checked
        o.resolve(bad)

    def test_multiplexed_steps_on_label_free(self):
        cfg = tmpl(multiplexed=True)
        tree = o.resolve(cfg, multiplexed=False)
        split = by_step(cfg, 'channel_split')[0]
        self.assertEqual(tree['nodes'][split]['na'], 'label-free report')
        pf = by_step(cfg, 'precursor_filter')[0]
        self.assertEqual(tree['nodes'][pf]['providers']['report'], 'n1')
        # A label-free tree on a multiplexed report needs a channel split.
        tree = o.resolve(tmpl(), multiplexed=True)
        pf = by_step(tmpl(), 'precursor_filter')[0]
        self.assertIn('Channel split', tree['nodes'][pf]['error'])

    def test_samples_coercion(self):
        p = o.params_of('samples', {'samples': [
            {'run': 'a', 'condition': 'x', 'subject': 's1', 'covariates': {'age': '3'}},
            {'run': 'b', 'include': 'false'}]})
        self.assertEqual(p['samples'][0]['covariates'], {'age': 3.0})
        self.assertEqual(p['samples'][0]['subject'], 's1')
        self.assertFalse(p['samples'][1]['include'])
        with self.assertRaisesRegex(ValueError, 'twice'):
            o.params_of('samples', {'samples': [{'run': 'a'}, {'run': 'a'}]})


class MigrateTest(unittest.TestCase):
    V1 = {'version': 1,
          'stages': {'load': {'report': '/r.parquet', 'remove_contaminants': False,
                              'qval': 0.02},
                     'qc': {'run_cut': 'gmm', 'run_cut_by': 'condition',
                            'min_proteins_per_run': 900,
                            'samples': [{'run': 'a', 'include': True, 'batch': 'all',
                                         'condition': 'x', 'time': None}]},
                     'features': {'feature_cut_mode': 'none'},
                     'dea': {'dea_scheme': 'reference', 'reference_condition': 'x'},
                     'explore': {'plots': ['pca', 'volcano'], 'volcano_xlim': 3},
                     'go': {'go_method': 'gseapy', 'go_organism': 'mmusculus'}},
          'enabled': {'go': True, 'rna': False, 'turnover': False}}

    def test_migrate_carries_parameters(self):
        cfg = o.migrate_v1(self.V1, multiplexed=False)
        tree = o.resolve(cfg)
        p = lambda step: tree['nodes'][by_step(cfg, step)[0]]  # noqa: E731
        self.assertEqual(p('read')['params']['report'], '/r.parquet')
        self.assertEqual(p('precursor_filter')['params']['qval'], 0.02)
        self.assertTrue(p('contaminants')['skip'])
        self.assertFalse(p('run_cut')['skip'])
        self.assertEqual(p('run_cut')['params']['run_cut'], 'gmm')
        self.assertEqual(p('run_filter')['params']['min_proteins_per_run'], 900)
        self.assertTrue(p('feature_cut')['skip'])
        self.assertEqual(p('de_fit')['params']['reference_condition'], 'x')
        self.assertEqual(p('enrich')['params']['go_method'], 'gprofiler')
        self.assertEqual(p('enrich')['params']['go_organism'], 'mmusculus')
        self.assertEqual(len(p('samples')['params']['samples']), 1)
        # Plots left out by the v1 explore stage are skipped.
        for nid in by_step(cfg, 'plot_mds'):
            self.assertTrue(cfg['nodes'][nid]['skip'])
        for nid in by_step(cfg, 'plot_volcano'):
            self.assertFalse(cfg['nodes'][nid]['skip'])
            self.assertEqual(tree['nodes'][nid]['params']['volcano_xlim'], 3)

    def test_migrate_dir_and_is_v1(self):
        d = tempfile.mkdtemp()
        try:
            o.write_json(os.path.join(d, o.CONFIG_FILE), self.V1)
            self.assertTrue(o.is_v1(self.V1))
            s = o.status(d)
            self.assertEqual(s.get('version'), 1)
            cfg = o.migrate_dir(d)
            self.assertEqual(cfg['version'], 2)
        finally:
            shutil.rmtree(d)


class StatusGcTest(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp()
        self.report = os.path.join(self.out, 'report.parquet')
        open(self.report, 'w').write('x')
        self.cfg = o.template(report=self.report)
        o.write_json(os.path.join(self.out, o.CONFIG_FILE), self.cfg)

    def tearDown(self):
        shutil.rmtree(self.out)

    def finish(self, nid, cfg=None):
        """Write a record for a node as the runner would."""
        tree = o.resolve(cfg or self.cfg)
        k = o.keys(tree)
        n = tree['nodes'][nid]
        d = o.node_dir(self.out, n['step'], k[nid])
        os.makedirs(d, exist_ok=True)
        o.write_json(os.path.join(d, o.RECORD_FILE), {
            'node': nid, 'step': n['step'], 'key': k[nid], 'params': n['params'],
            'reads': {a: (k[p] if p else None) for a, p in n['providers'].items()},
            'summary': {'multiplexed': False} if n['step'] == 'read' else {},
            'manifest': {'plots': [], 'tables': []}})
        idx_path = os.path.join(self.out, o.NODES_DIR, o.INDEX_FILE)
        idx = o.read_json(idx_path) or {}
        idx[nid] = {'step': n['step'], 'key': k[nid]}
        o.write_json(idx_path, idx)

    def state(self):
        return {r['id']: r for r in o.status(self.out)['nodes']}

    def test_status_current_stale_missing(self):
        self.finish('n1')
        self.finish('n2')
        st = self.state()
        self.assertEqual(st['n1']['state'], 'current')
        self.assertEqual(st['n2']['state'], 'current')
        self.assertEqual(st['n5']['state'], 'missing')    # contaminants
        self.assertEqual(st['n3']['state'], 'skipped')    # peptide filter
        self.assertEqual(st['n4']['state'], 'skipped')    # protein sets
        self.cfg['nodes']['n2']['params'] = {'qval': 0.01}
        o.write_json(os.path.join(self.out, o.CONFIG_FILE), self.cfg)
        st = self.state()
        self.assertEqual(st['n2']['state'], 'stale')
        self.assertEqual(st['n2']['changed'], ['qval'])
        self.assertTrue(st['n2']['record'])

    def test_gc_keeps_referenced_and_last_outputs(self):
        self.finish('n1')
        self.finish('n2')
        old_key = o.keys(o.resolve(self.cfg))['n2']
        # Edit n2: its old output is still the node's last one, so gc keeps it.
        self.cfg['nodes']['n2']['params'] = {'qval': 0.01}
        o.write_json(os.path.join(self.out, o.CONFIG_FILE), self.cfg)
        self.assertEqual(o.gc(self.out), [])
        self.assertTrue(os.path.isdir(o.node_dir(self.out, 'precursor_filter', old_key)))
        # Remove the branch: its outputs go.
        o.remove(self.cfg, 'n2')
        o.write_json(os.path.join(self.out, o.CONFIG_FILE), self.cfg)
        removed = o.gc(self.out)
        self.assertEqual(removed, [os.path.join(o.NODES_DIR, 'precursor_filter', old_key)])
        self.assertTrue(os.path.isdir(o.node_dir(self.out, 'read',
                                                 o.keys(o.resolve(self.cfg))['n1'])))

    def test_gc_legacy(self):
        d = os.path.join(self.out, o.LEGACY_DIR, 'qc')
        os.makedirs(d)
        o.write_json(os.path.join(d, o.RECORD_FILE), {})
        self.assertEqual(o.status(self.out)['legacy'], ['qc'])
        o.gc(self.out, legacy=True)
        self.assertFalse(os.path.exists(os.path.join(self.out, o.LEGACY_DIR)))

    def test_cli(self):
        import subprocess
        import sys
        py = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          'options.py')
        r = subprocess.run([sys.executable, py, 'check', self.out], capture_output=True,
                           text=True)
        self.assertEqual(r.stdout.strip(), 'ok', r.stderr)
        r = subprocess.run([sys.executable, py, 'status', self.out], capture_output=True,
                           text=True)
        self.assertEqual(len(json.loads(r.stdout)['nodes']), len(self.cfg['nodes']))
        r = subprocess.run([sys.executable, py, 'describe'], capture_output=True, text=True)
        self.assertIn('templates', json.loads(r.stdout))


if __name__ == '__main__':
    unittest.main()
