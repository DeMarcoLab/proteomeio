"""The runner and the Python steps on a synthetic DIA-NN report, with the R
calls (limpa quantification / DE, MDS) replaced by stand-ins (fake_r.py).

Run from packages/:  python3 -m unittest discover -s proteomeio/tests
"""
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from proteomeio import options as o, stages
from proteomeio.tests import fake_r


def synthetic_report(path, n_runs=12, n_prot=240, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    conds = ['ctrl', 'trt', 'trt2']
    base = rng.normal(16, 2, n_prot)
    effect = np.where(np.arange(n_prot) < 30, 1.5, 0.0)
    for r in range(n_runs):
        run = f'S{r:02d}_{conds[r % 3]}'
        depth = 0.0 if r != n_runs - 1 else -3.0   # one poor run
        for p in range(n_prot):
            lvl = base[p] + (effect[p] if conds[r % 3] == 'trt' else 0) + rng.normal(0, 0.2)
            if rng.random() < 0.08 + (0.6 if lvl + depth < 13 else 0):
                continue
            prot = f'P{p:05d}' if p >= 5 else f'Cont_P{p:05d}'
            for k in range(3):
                q = np.exp(lvl + depth + rng.normal(0, 0.3))
                rows.append({
                    'Run': run, 'Channel': '', 'Precursor.Id': f'PEP{p}_{k}2',
                    'Protein.Group': prot, 'Protein.Names': prot, 'Genes': f'G{p}',
                    'Proteotypic': 1, 'Stripped.Sequence': f'PEP{p}{k}',
                    'Modified.Sequence': f'PEP{p}{k}', 'Precursor.Charge': 2,
                    'Precursor.Normalised': q, 'Precursor.Quantity': q,
                    'Q.Value': 0.001, 'Lib.Q.Value': 0.001, 'Lib.PG.Q.Value': 0.001,
                    'PG.Q.Value': 0.001, 'PG.MaxLFQ': np.exp(lvl + depth),
                    'Precursor.Mz': 500 + p + k / 10, 'RT.Start': p / 10, 'RT.Stop': p / 10 + 0.1})
    pd.DataFrame(rows).to_parquet(path, index=False)
    return sorted({r['Run'] for r in rows})


class _ReportFixture:
    @classmethod
    def setUpClass(cls):
        fake_r.install(stages)
        cls.out = tempfile.mkdtemp()
        cls.report = os.path.join(cls.out, 'report.parquet')
        cls.runs = synthetic_report(cls.report)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out)

    def config(self, out):
        samples = [{'run': r, 'include': True, 'batch': 'b1' if i < 6 else 'b2',
                    'condition': r.split('_')[1], 'subject': f's{i // 3}',
                    'covariates': {'score': float(i % 4)}} for i, r in enumerate(self.runs)]
        cfg = o.template(report=self.report, params={'read': {'contam_keywords': []}})
        for n in cfg['nodes'].values():
            if n['step'] == 'samples':
                n['params'] = {'samples': samples}
            if n['step'] == 'run_filter':
                n['params'] = {'min_proteins_per_run': 50}
            if n['step'] == 'enrich':
                n['skip'] = True  # R (clusterProfiler)
            if n['step'] in ('run_cut', 'normalize', 'outlier_qc', 'peptide_filter',
                             'cluster_profiles'):
                n['skip'] = False
            if n['step'] == 'run_cut':
                n['params'] = {'run_cut': 'manual', 'run_cut_threshold': 150,
                               'run_cut_metric': 'n_protein_groups'}
            if n['step'] == 'cluster_profiles':
                n['params'] = {'k': 2}
            if n['step'] == 'de_fit':
                n['params'] = {'dea_scheme': 'reference', 'reference_condition': 'ctrl'}
        return cfg


class RunnerTest(_ReportFixture, unittest.TestCase):
    def test_full_run_branch_and_rerun(self):
        out = os.path.join(self.out, 'a1')
        os.makedirs(out)
        cfg = self.config(out)
        st = stages.run(out, config=cfg)
        bad = {k: v for k, v in st['nodes'].items() if v['state'] not in ('done', 'current')}
        self.assertEqual(bad, {})
        status = {r['id']: r for r in o.status(out)['nodes']}
        self.assertTrue(all(r['state'] in ('current', 'skipped') for r in status.values()))

        def node(step):
            return next(r for r in status.values() if r['step'] == step)
        # Contaminants removed; the poor run dropped by the manual run cut.
        self.assertEqual(node('contaminants')['record']['summary']['contaminant_tag'], 'Cont_')
        rc = node('run_cut')['record']['summary']
        self.assertEqual(rc['n_kept'], len(self.runs) - 1)
        de = node('de_fit')['record']['summary']['comparisons']
        self.assertEqual(sorted(de), ['trt2_vs_ctrl', 'trt_vs_ctrl'])
        self.assertGreater(de['trt_vs_ctrl'], 10)  # the planted effect
        # Which side a positive fold change is, in the table titles and notes.
        tabs = {t['file']: t for t in node('de_fit')['record']['manifest']['tables']}
        t = tabs['dea_trt_vs_ctrl.tsv']
        self.assertIn('higher in trt than in ctrl', t['title'])
        self.assertIn('Coef.cond > 0: higher in trt than in ctrl', t['info'])
        info = o.read_json(os.path.join(out, node('de_fit')['dir'], 'contrasts.json'))
        self.assertEqual(info['directions']['trt2_vs_ctrl']['down'],
                         'higher in ctrl than in trt2')
        vol = node('plot_volcano')['record']['manifest']['plots'][0]
        self.assertIn('higher in', vol['caption'])
        self.assertTrue(vol['info'])
        # Shared identifications: the dropped run is in 'before' only.
        ov = node('plot_id_overlap')['record']
        self.assertEqual(ov['summary']['runs_before'], len(self.runs))
        self.assertEqual(ov['summary']['runs_after'], len(self.runs) - 1)
        files = {p['file'] for p in ov['manifest']['plots']}
        self.assertIn('overlap_conditions.png', files)
        self.assertIn('overlap_runs_precursors_after.png', files)
        t = pd.read_csv(os.path.join(out, node('plot_id_overlap')['dir'], 'overlap_runs.csv'))
        pg = t[(t['level'] == 'protein_groups') & (t['stage'] == 'before')]
        self.assertEqual(pg['row'].nunique(), len(self.runs))
        diag = pg[pg['row'] == pg['column']]
        self.assertTrue((diag['fraction'] == 1).all())
        self.assertTrue(((pg['fraction'] - pg['shared'] / pg['n_column']).abs() < 1e-3).all())
        aft = t[(t['level'] == 'protein_groups') & (t['stage'] == 'after')]
        self.assertEqual(aft['row'].nunique(), len(self.runs) - 1)
        c = pd.read_csv(os.path.join(out, node('plot_id_overlap')['dir'],
                                     'overlap_conditions.csv'))
        self.assertEqual(sorted(c['row'].unique()), ['ctrl', 'trt', 'trt2'])
        d = os.path.join(out, node('plot_id_overlap')['dir'])
        s = pd.read_csv(os.path.join(d, 'overlap_runs_summary.csv'))
        self.assertEqual(len(s), 2 * len(self.runs) + 2 * (len(self.runs) - 1))
        self.assertFalse(s.loc[s['stage'] == 'before', 'kept'].all())
        m = pd.read_parquet(os.path.join(d, 'overlap_runs_protein_groups_before.parquet'))
        self.assertEqual(m.shape, (len(self.runs), len(self.runs)))
        self.assertEqual(sorted(np.diag(m)), sorted(pg[pg['row'] == pg['column']]['n_row']))
        corr = node('correct')['record']['summary']['removed']
        self.assertIn('score', corr)
        # Hit maps: selectable runs (named as in the samples table) and proteins.
        kinds = {'plot_ids': {'run'}, 'plot_pca': {'run'}, 'plot_mds': {'run'},
                 'plot_volcano': {'protein'}, 'plot_ma': {'protein'},
                 'plot_sample_corr': {'run'}, 'plot_id_overlap': {'run'},
                 'plot_missingness': {'run', 'protein'}, 'plot_quantities': {'run'},
                 'plot_id_depth': {'run'}, 'plot_missing_vs_intensity': {'protein'}}
        prots = set(pd.read_csv(os.path.join(out, node('feature_cut')['dir'], 'proteins.csv'))
                    ['Protein.Group'])
        for step, want in kinds.items():
            r = node(step)
            for p in r['record']['manifest']['plots']:
                if p['file'] == 'overlap_conditions.png':
                    self.assertNotIn('hits', p)
                    continue
                self.assertIn('hits', p, (step, p['file']))
                h = o.read_json(os.path.join(out, r['dir'], p['hits']))
                ids = {}
                for L in h['layers']:
                    for spec in ([L['rows'], L['cols']] if L['type'] == 'grid' else [L]):
                        if spec:
                            ids.setdefault(spec['kind'], set()).update(spec['ids'])
                self.assertEqual(set(ids), want, (step, p['file']))
                self.assertLessEqual(ids.get('run', set()), set(self.runs), step)
                self.assertLessEqual(ids.get('protein', set()), prots, step)
                pts = [xy for L in h['layers'] if L['type'] == 'points' for xy in L['xy']]
                self.assertTrue(all(0 <= x <= h['width'] and 0 <= y <= h['height']
                                    for x, y in pts), step)
        pca = node('plot_pca')
        h = o.read_json(os.path.join(out, pca['dir'], 'pca.hits.json'))
        self.assertEqual(sorted({a['column'] for a in h['axes']}), ['PC0', 'PC1', 'PC2'])
        self.assertEqual(len(h['axes']), 9)   # three panels
        lo = pd.read_csv(os.path.join(out, pca['dir'], 'pca_loadings.csv'))
        self.assertEqual(list(lo.columns), ['Protein.Group', 'Genes', 'PC0', 'PC1', 'PC2'])
        tabs = {t['file']: t for t in pca['record']['manifest']['tables']}
        self.assertEqual(tabs['pca_loadings.csv']['item'],
                         {'kind': 'protein', 'column': 'Protein.Group'})
        mds = node('plot_mds')
        lo = pd.read_csv(os.path.join(out, mds['dir'], 'mds_loadings.csv'))
        self.assertEqual(list(lo.columns)[2:], ['dim1', 'dim2'])
        self.assertTrue(lo['dim1'].abs().max() <= 1)
        tabs = {t['file']: t for t in node('samples')['record']['manifest']['tables']}
        self.assertEqual(tabs['runs.csv']['item'], {'kind': 'run', 'column': 'Run'})
        tabs = {t['file']: t for t in node('de_fit')['record']['manifest']['tables']}
        self.assertEqual(tabs['dea_trt_vs_ctrl.tsv']['item'],
                         {'kind': 'protein', 'column': 'Protein.Group'})
        for r in status.values():
            if r['step'].startswith('plot_') and r['state'] == 'current':
                plots = r['record']['manifest']['plots']
                self.assertTrue(plots, r['step'])
                for p in plots:
                    self.assertTrue(os.path.exists(os.path.join(out, r['dir'], p['file'])))

        # A second run does nothing.
        st = stages.run(out)
        self.assertEqual({v['state'] for v in st['nodes'].values()}, {'current'})

        # Fork the normalisation: upstream stays current, only the branch runs.
        cfg = o.read_json(os.path.join(out, o.CONFIG_FILE))
        norm = next(k for k, n in cfg['nodes'].items() if n['step'] == 'normalize')
        new = o.fork(cfg, norm, params={'method': 'quantile'})
        o.write_json(os.path.join(out, o.CONFIG_FILE), cfg)
        st = stages.run(out)
        ran = {k for k, v in st['nodes'].items() if v['state'] == 'done'}
        tree = o.resolve(cfg)
        self.assertEqual(ran, {k for k in o.subtree(cfg, new) if tree['nodes'][k]['active']})
        # Run one node by id even though it is current.
        st = stages.run(out, nodes=[norm])
        self.assertEqual(st['nodes'][norm]['state'], 'done')
        # Many runs: no per-pair CSV, no run labels; the rest still made.
        ov_id = next(k for k, n in cfg['nodes'].items() if n['step'] == 'plot_id_overlap')
        with mock.patch.object(stages, 'OVERLAP_PAIRS_MAX', 5), \
                mock.patch('proteomeio.plotting.OVERLAP_LABEL_MAX', 5):
            st = stages.run(out, nodes=[ov_id])
        self.assertEqual(st['nodes'][ov_id]['state'], 'done')
        rec = next(r for r in o.status(out)['nodes'] if r['id'] == ov_id)['record']
        tables = {t['file'] for t in rec['manifest']['tables']}
        self.assertNotIn('overlap_runs.csv', tables)
        self.assertIn('overlap_runs_summary.csv', tables)
        self.assertEqual(len(rec['manifest']['plots']), 5)

        # Manual feature cuts: dropped by hand, a hand-picked set, no automatic cut.
        fc = next(k for k, n in cfg['nodes'].items() if n['step'] == 'feature_cut')

        def cut(**params):
            cfg['nodes'][fc]['params'].update(params)
            o.write_json(os.path.join(out, o.CONFIG_FILE), cfg)
            st = stages.run(out, nodes=[fc])
            self.assertEqual(st['nodes'][fc]['state'], 'done')
            r = next(r for r in o.status(out)['nodes'] if r['id'] == fc)
            return (pd.read_csv(os.path.join(out, r['dir'], 'proteins.csv'))
                    .set_index('Protein.Group'), r['record']['summary'])
        t, s = cut(feature_cut_mode='none', drop_proteins=['P00010', 'NOPE'])
        self.assertEqual(t.loc['P00010', 'reason'], 'dropped by hand')
        self.assertEqual(int((~t['kept']).sum()), 1)
        self.assertEqual(s['dropped_by_hand'], 1)
        self.assertEqual(s['not_found'], ['NOPE'])
        t, s = cut(only_proteins=['P00010', 'P00011', 'P00012'])
        self.assertEqual(sorted(t.index[t['kept']]), ['P00011', 'P00012'])
        self.assertEqual(t.loc['P00013', 'reason'], 'not in the chosen set')
        t, s = cut(feature_cut_mode='max-missing', feature_cut_n=0, only_proteins=[],
                   drop_proteins=[])
        self.assertTrue((t.loc[~t['kept'], 'reason'] == 'automatic cut').all())
        self.assertEqual(int(t['kept'].sum()), int((t['n_missing'] == 0).sum()))

        # Results as Python objects (the main line).
        res = stages.load_results(out)
        self.assertIn('trt_vs_ctrl', res['dea'])
        self.assertEqual(res['corrected'].shape[0], len(self.runs) - 1)

        # Manual protein removal upstream: gone from the data, so from the QC matrix.
        ps = next(k for k, n in cfg['nodes'].items() if n['step'] == 'protein_select')
        qm = next(k for k, n in cfg['nodes'].items() if n['step'] == 'qc_matrix')
        self.assertTrue(cfg['nodes'][ps]['skip'])
        cfg['nodes'][ps].update(skip=False, params={'drop_proteins': ['P00010', 'P00011;X'],
                                                    'match': 'member'})
        o.write_json(os.path.join(out, o.CONFIG_FILE), cfg)
        st = stages.run(out, nodes=[qm])
        self.assertEqual(st['nodes'][ps]['state'], 'done')
        self.assertEqual(st['nodes'][qm]['state'], 'done')
        recs = {r['id']: r for r in o.status(out)['nodes']}
        s = recs[ps]['record']['summary']
        self.assertEqual((s['removed'], s['not_found']), (2, ['X']))
        cols = pd.read_parquet(os.path.join(out, recs[qm]['dir'], 'pcadf_qc.parquet')).columns
        self.assertNotIn('P00010', cols)
        self.assertNotIn('P00011', cols)
        self.assertIn('P00012', cols)
        rm = pd.read_csv(os.path.join(out, recs[ps]['dir'], 'removed_proteins.csv'))
        self.assertEqual(sorted(rm['Protein.Group']), ['P00010', 'P00011'])

    def test_custom_contrasts_imputed_quant_and_failure_blocks(self):
        out = os.path.join(self.out, 'a2')
        os.makedirs(out)
        cfg = self.config(out)
        for n in cfg['nodes'].values():
            if n['step'] == 'de_fit':
                n['params'] = {'dea_scheme': 'custom', 'min_obs': 2,
                               'contrasts': ['treated = (trt + trt2)/2 - ctrl', 'trt - trt2']}
            if n['step'] == 'quant':
                n['params'] = {'method': 'knn'}
            if n['step'] == 'correct':
                n['params'] = {'method': 'regress', 'terms': ['batch']}
            if n['step'] == 'cluster_profiles':
                n['params'] = {'k': 500}  # more clusters than proteins: fails
        st = stages.run(out, config=cfg)
        de = next(v for k, v in st['nodes'].items() if cfg['nodes'][k]['step'] == 'de_fit')
        self.assertEqual(de['state'], 'done')
        status = {r['id']: r for r in o.status(out)['nodes']}
        de = next(r for r in status.values() if r['step'] == 'de_fit')
        self.assertEqual(sorted(de['record']['summary']['comparisons']),
                         ['treated', 'trt-trt2'])
        self.assertEqual(de['record']['summary']['method'], 'limma')
        info = o.read_json(os.path.join(out, de['dir'], 'contrasts.json'))
        self.assertEqual(info['directions']['treated']['up'],
                         'higher in the mean of trt, trt2 than in ctrl')
        self.assertEqual(info['directions']['trt-trt2']['up'], 'higher in trt than in trt2')
        cl = next(r for r in status.values() if r['step'] == 'cluster_profiles')
        self.assertEqual(cl['state'], 'failed')
        self.assertEqual(st['state'], 'failed')
        # Plots of the knn quantification ran; MDS reports why it can't.
        mds = [r for r in status.values() if r['step'] == 'plot_mds']
        self.assertTrue(all(r['state'] == 'failed' for r in mds))
        self.assertIn('standard errors', mds[0]['attempt']['error'])


def synthetic_rna(report, path, seed=1):
    """Counts following the report's protein levels (genes G<p> as lower-case
    symbols beside a gene-id column), plus RNA-only genes; one RNA sample per
    run, named rna_<run>."""
    rng = np.random.default_rng(seed)
    df = pd.read_parquet(report)
    lvl = np.log2(df.groupby(['Genes', 'Run'])['PG.MaxLFQ'].first()).unstack()
    lvl = lvl.apply(lambda r: r.fillna(r.mean()), axis=1)
    lvl = pd.concat([lvl, pd.DataFrame(rng.normal(20, 2, (60, lvl.shape[1])),
                                       index=[f'RNAONLY{i}' for i in range(60)],
                                       columns=lvl.columns)])
    lam = 2 ** (lvl - 20 + 9 + rng.normal(0, 0.3, lvl.shape))
    counts = pd.DataFrame(rng.poisson(lam), index=lvl.index,
                          columns=[f'rna_{r}' for r in lvl.columns])
    counts.insert(0, 'gene_name', [g.lower() for g in lvl.index])
    counts.insert(0, 'gene_id', [f'ID{i:05d}' for i in range(len(lvl))])
    counts.to_csv(path, index=False)
    return [c for c in counts.columns if c.startswith('rna_')]


class EnrichDotTest(_ReportFixture, unittest.TestCase):

    def _run(self, name, fake):
        out = os.path.join(self.out, name)
        os.makedirs(out)
        cfg = self.config(out)
        ids = o._Ids(cfg['nodes'])
        enr = next(k for k, n in cfg['nodes'].items() if n['step'] == 'enrich')
        cfg['nodes'][enr]['skip'] = False
        dot = o._add(cfg, ids, 'plot_enrich_dot', enr, {}, False)
        real = stages._run_enrich_r
        stages._run_enrich_r = fake
        try:
            stages.run(out, config=cfg)
        finally:
            stages._run_enrich_r = real
        return {r['id']: r for r in o.status(out)['nodes']}[dot]

    def test_empty_lists_get_empty_panels(self):
        def fake(ctx, mode, df, prefix, universe=None, p=None):
            # Terms only for the first comparison's up list.
            t = pd.DataFrame({'ID': ['T1'], 'Description': 'term', 'p.adjust': 0.01,
                              'GeneRatio': '2/10', 'Count': 2})
            return (t if 'trt_' in prefix and 'trt2' not in prefix else pd.DataFrame(),
                    pd.DataFrame())
        st = self._run('some', fake)
        self.assertIn(st['state'], ('done', 'current'), st)
        files = {p['file']: p for p in st['record']['manifest']['plots']}
        self.assertIn('enrich_dot.png', files)
        self.assertIn('gene ratio', files['enrich_dot.png']['info'])
        enr = next(r for r in o.status(os.path.join(self.out, 'some'))['nodes']
                   if r['step'] == 'enrich')
        t = enr['record']['manifest']['tables'][0]
        self.assertEqual(t['file'], 'enrich_trt_vs_ctrl_up.tsv')
        self.assertIn('up: trt_vs_ctrl, higher in trt than in ctrl', t['title'])

    def test_no_terms_anywhere(self):
        st = self._run('none', lambda *a, **k: (pd.DataFrame(), pd.DataFrame()))
        self.assertIn(st['state'], ('done', 'current'), st)


class RnaTest(_ReportFixture, unittest.TestCase):

    def test_rna_steps(self):
        out = os.path.join(self.out, 'r1')
        os.makedirs(out)
        path = os.path.join(self.out, 'rna_counts.csv')
        cols = synthetic_rna(self.report, path)
        cfg = self.config(out)
        ids = o._Ids(cfg['nodes'])
        end = next(k for k, n in cfg['nodes'].items() if n['step'] == 'cluster_profiles')
        rows = [{'sample': c, 'include': True, 'condition': c.split('_')[-1], 'run': c[4:]}
                for c in cols]
        rows[0]['condition'] = ''   # no condition: used for sample-level comparisons only
        rows[-1]['include'] = False   # the poor run's sample (its run is cut)
        load = o._add(cfg, ids, 'rna_load', end, {'rna_path': path, 'rna_samples': rows}, False)
        comp = o._add(cfg, ids, 'rna_corr', load, {'n_pcs': 3}, False)
        de = o._add(cfg, ids, 'rna_de', comp, {}, False)
        o._add(cfg, ids, 'plot_rna_de_overlap', de, {}, False)
        o._add(cfg, ids, 'plot_rna_de_overlap', de, {'criterion': 'top_n', 'top_n': 20}, False)
        go = o._add(cfg, ids, 'plot_rna_go_overlap', de, {}, False)
        for n in cfg['nodes'].values():
            if n['step'] == 'enrich':
                n['skip'] = False

        def fake_enrich(ctx, mode, df, prefix, universe=None, p=None):
            # Terms from the first letters of the genes: protein and RNA share some.
            t = lambda g: pd.DataFrame({'ID': [f'T{str(x)[-1]}' for x in g],
                                        'Description': 'term', 'p.adjust': 0.01}
                                       ).drop_duplicates('ID')
            return t(df.loc[df['direction'] == 'up', 'gene']), t(df.loc[df['direction'] == 'down', 'gene'])
        real = stages._run_enrich_r
        stages._run_enrich_r = fake_enrich
        try:
            st = stages.run(out, config=cfg)
        finally:
            stages._run_enrich_r = real
        bad = {k: v for k, v in st['nodes'].items() if v['state'] not in ('done', 'current')}
        self.assertEqual(bad, {})
        status = {r['id']: r for r in o.status(out)['nodes']}

        ld = status[load]['record']['summary']
        self.assertEqual(ld['samples'], len(cols) - 1)
        self.assertEqual(ld['shared_conditions'], ['ctrl', 'trt', 'trt2'])
        self.assertGreater(ld['shared_genes'], 150)        # lower-case symbols joined
        self.assertEqual(ld['matched_samples'], len(cols) - 1)
        self.assertEqual(ld['unresolved_runs'], [])

        cs = status[comp]['record']['summary']
        self.assertGreater(cs['abundance']['r'], 0.8)
        self.assertEqual(cs['shared_conditions'], ['ctrl', 'trt', 'trt2'])
        self.assertGreater(cs['condition_fc']['trt'], cs['condition_fc']['trt2'])
        self.assertGreater(cs['matched']['own_best_fraction'], 0.5)
        self.assertEqual(len(cs['pcs']['cosines']), 3)
        plots = {p['file'] for p in status[comp]['record']['manifest']['plots']}
        self.assertTrue({'rna_abundance.png', 'rna_condition_fc.png', 'rna_matched_genes.png',
                         'rna_sample_pairs.png', 'rna_pc_alignment.png'} <= plots)

        ds = status[de]['record']['summary']
        self.assertEqual(sorted(ds['comparisons']), ['trt2_vs_ctrl', 'trt_vs_ctrl'])
        self.assertGreater(ds['comparisons']['trt_vs_ctrl']['up'], 10)
        ov = [r for r in status.values() if r['step'] == 'plot_rna_de_overlap']
        self.assertEqual(len(ov), 2)
        for r in ov:
            s = r['record']['summary']['comparisons']['trt_vs_ctrl']
            self.assertGreater(s['shared'], 5)
            self.assertLess(s['p'], 1e-3)
            for p in r['record']['manifest']['plots']:
                self.assertTrue(os.path.exists(os.path.join(out, r['dir'], p['file'])))

        gs = status[go]['record']['summary']
        self.assertGreater(gs['shared_terms'], 0)
        self.assertGreater(gs['protein_terms'], 0)

        # Protein comparisons the RNA cannot make are left out; none left fails.
        cfg = o.read_json(os.path.join(out, o.CONFIG_FILE))
        for r in rows:
            r['condition'] = 'ctrl' if r['condition'] == 'ctrl' else 'other'
        cfg['nodes'][load]['params']['rna_samples'] = rows
        o.write_json(os.path.join(out, o.CONFIG_FILE), cfg)
        st = stages.run(out)
        self.assertEqual(st['nodes'][de]['state'], 'failed')
        self.assertIn('name the RNA conditions', st['nodes'][de]['error'])
        cs = o.status(out)['nodes']
        cs = next(r for r in cs if r['id'] == comp)['record']['summary']
        self.assertEqual(cs['shared_conditions'], ['ctrl'])
        self.assertNotIn('condition_fc', cs)


class RnaUnitTest(unittest.TestCase):
    def test_deseq2(self):
        try:
            import pydeseq2  # noqa: F401
        except ImportError:
            self.skipTest('pydeseq2 is not installed')
        from proteomeio import rna
        rng = np.random.default_rng(0)
        n, conds = 400, ['A-1', 'B 2', 'ctrl']           # names unsafe in a formula
        samples = [f's{i}' for i in range(9)]
        cond = pd.Series([c for c in conds for _ in range(3)], index=samples)
        mu = rng.lognormal(5, 1.5, n)[:, None] * np.ones((1, 9))
        mu[:40, :3] *= 8                                  # up in A-1
        mu[:, 3:6] *= 2                                   # B 2: deeper libraries only
        counts = pd.DataFrame(rng.negative_binomial(5, 5 / (5 + mu)),
                              index=[f'g{i}' for i in range(n)], columns=samples)
        w = {'A-1_vs_ctrl': {'A-1': 1.0, 'ctrl': -1.0},
             'B 2_vs_ctrl': {'B 2': 1.0, 'ctrl': -1.0},
             'A-1_vs_others': {'A-1': 1.0, 'B 2': -0.5, 'ctrl': -0.5}}
        out = rna.run_deseq2(counts, cond, w, n_cpus=1)
        a = out['A-1_vs_ctrl']
        self.assertEqual(list(a.columns[:5]), ['log2FC', 'AveExpr', 't', 'P.Value', 'adj.P.Val'])
        self.assertGreater(a['log2FC'].iloc[:40].median(), 2.5)
        self.assertGreater((a['adj.P.Val'].iloc[:40] < 0.05).mean(), 0.9)
        b = out['B 2_vs_ctrl']                            # depth normalised away
        self.assertLess(abs(b['log2FC'].median()), 0.15)
        self.assertLess((b['adj.P.Val'] < 0.05).sum(), 10)
        self.assertGreater(out['A-1_vs_others']['log2FC'].iloc[:40].median(), 2.5)
        bonf = rna.run_deseq2(counts, cond, {'k': w['A-1_vs_ctrl']}, padj='bonferroni',
                              n_cpus=1)['k']
        self.assertTrue((bonf['adj.P.Val'].dropna() >= a['adj.P.Val'].dropna() - 1e-12).all())

    def test_contrasts(self):
        from proteomeio import rna
        from proteomeio.processing import parse_contrasts
        info = {'scheme': 'reference', 'keys': ['b_vs_a', 'c_vs_a'],
                'involved': {'b_vs_a': ['b', 'a'], 'c_vs_a': ['c', 'a']},
                'conditions': ['a', 'b', 'c']}
        w, dropped = rna.protein_contrasts(info, {}, ['a', 'b'])
        self.assertEqual(w, {'b_vs_a': {'b': 1.0, 'a': -1.0}})
        self.assertEqual(dropped, ['c_vs_a'])
        info = {'scheme': 'custom', 'keys': ['late', 'b-a'], 'involved': {},
                'conditions': ['a', 'b', 'c']}
        w, _ = rna.protein_contrasts(info, {'contrasts': ['late = (b + c)/2 - a', 'b-a']},
                                     ['a', 'b', 'c'], parse=parse_contrasts)
        self.assertEqual(w['late'], {'b': 0.5, 'c': 0.5, 'a': -1.0})
        vm = rna.scheme_contrasts('vs-mean', ['a', 'b', 'c'])
        self.assertEqual(vm['a_vs_others'], {'a': 1.0, 'b': -0.5, 'c': -0.5})

    def test_read_table_and_terms(self):
        from proteomeio import rna
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, 't.tsv')
            pd.DataFrame({'id': ['ENSMUSG00000000001', 'ENSMUSG00000000002'],
                          'length': [100, 200], 's1': [1, 2], 's2': [3, 4]}).to_csv(
                p, sep='\t', index=False)
            with self.assertRaisesRegex(ValueError, 'Ensembl'):
                rna.read_table(p)
            m, info = rna.read_table(p, gene_column='id')  # named explicitly: allowed
            self.assertEqual(list(m.columns), ['length', 's1', 's2'])
        finally:
            shutil.rmtree(d)
        sets = rna.term_sets({('k', 'gsea'): pd.DataFrame(
            {'ID': ['GO:1', 'GO:2'], 'Description': ['x', 'y'], 'p.adjust': [0.01, 0.02],
             'NES': [1.5, -2.0]})})
        self.assertEqual(list(sets[('k', 'up')].index), ['GO:1'])
        self.assertEqual(list(sets[('k', 'down')].index), ['GO:2'])
        c, n = rna.concordance_curve(pd.DataFrame({'P': [0.1, 0.2, 0.3]}, index=list('abc')),
                                     pd.DataFrame({'P': [0.2, 0.1, 0.3]}, index=list('abc')))
        self.assertEqual(list(c), [0.0, 1.0, 1.0])


class IdOverlapTest(unittest.TestCase):
    def test_fractions(self):
        from proteomeio.processing import id_overlap
        df = pd.DataFrame({'Run': ['a', 'a', 'a', 'b', 'b', 'c'],
                           'Protein.Group': ['P1', 'P2', 'P2', 'P1', 'P3', 'P1'],
                           'Q.Value': [0.001] * 5 + [0.5], 'PG.Q.Value': 0.001})
        frac, shared, n = id_overlap(df)
        self.assertEqual(n.to_dict(), {'a': 2, 'b': 2, 'c': 0})
        self.assertEqual(shared.loc['a', 'b'], 1)
        self.assertAlmostEqual(frac.loc['b', 'a'], 0.5)
        self.assertTrue(np.isnan(frac.loc['a', 'c']))
        gf, _, gn = id_overlap(df, groups={'a': 'x', 'b': 'x', 'c': 'y'})
        self.assertEqual(gn.to_dict(), {'x': 3, 'y': 0})
        self.assertAlmostEqual(gf.loc['x', 'x'], 1.0)

    def test_incidence(self):
        from proteomeio.processing import id_incidence, id_overlap, overlap_from_incidence
        rng = np.random.default_rng(0)
        df = pd.DataFrame({'Run': rng.choice(list('abcdef'), 400),
                           'Precursor.Id': rng.choice([f'X{i}' for i in range(60)], 400)})
        df['Protein.Group'] = 'P' + df['Precursor.Id'].str[1:].astype(int).floordiv(3).astype(str)
        m, runs, feats, prot = id_incidence(df, feature='Precursor.Id')
        self.assertEqual(list(runs), list('abcdef'))
        self.assertEqual(m.shape, (6, len(feats)))
        self.assertEqual(prot['X7'], 'P2')
        for x in feats:   # the 0/1 matrix is the set of (run, precursor) pairs
            self.assertEqual(set(runs[m[:, feats.get_loc(x)].nonzero()[0]]),
                             set(df.loc[df['Precursor.Id'] == x, 'Run']))
        full = overlap_from_incidence(m, runs)
        for a, b in zip(full, overlap_from_incidence(m, runs, chunk=2)):
            pd.testing.assert_frame_equal(pd.DataFrame(a), pd.DataFrame(b))
        a, b, c = runs[:3]
        x, y = set(df.loc[df['Run'] == a, 'Precursor.Id']), set(df.loc[df['Run'] == b,
                                                                        'Precursor.Id'])
        self.assertEqual(full[1].loc[a, b], len(x & y))
        groups = {a: 'g', b: 'g', c: 'h'}
        pooled = overlap_from_incidence(m, runs, groups=groups)
        direct = id_overlap(df, groups=groups, feature='Precursor.Id')
        for p_, d_ in zip(pooled, direct):
            pd.testing.assert_frame_equal(pd.DataFrame(p_), pd.DataFrame(d_))
        self.assertEqual(pooled[2]['g'], len(x | y))


class ContrastTest(unittest.TestCase):
    def test_parse(self):
        from proteomeio.processing import parse_contrasts
        w = parse_contrasts(['late = (d7 + d14)/2 - d0', 'd7-d0', '2*d14 - 2*d0'],
                            ['d0', 'd7', 'd14'])
        self.assertEqual(w['late'], {'d7': 0.5, 'd14': 0.5, 'd0': -1.0})
        self.assertEqual(w['d7-d0'], {'d7': 1.0, 'd0': -1.0})
        with self.assertRaisesRegex(ValueError, 'not a condition'):
            parse_contrasts(['x - d0'], ['d0', 'd7'])
        with self.assertRaisesRegex(ValueError, 'only sums'):
            parse_contrasts(['d0 * d7'], ['d0', 'd7'])


if __name__ == '__main__':
    unittest.main()
