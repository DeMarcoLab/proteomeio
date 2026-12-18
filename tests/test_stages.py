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


def synthetic_report(path, n_runs=12, n_prot=240, seed=0, prefix='P', pep='PEP', shared_peps=0,
                     species=None, rt_shift=None):
    """prefix / pep: protein and precursor id prefixes (contaminants stay
    Cont_P...); the first shared_peps proteins keep the PEP precursor ids;
    species: a UniProt species code for the entry names (PROT_SPECIES);
    rt_shift(p, k): minutes added to protein p's precursor k's RT."""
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
            prot = f'{prefix}{p:05d}' if p >= 5 else f'Cont_P{p:05d}'
            pp = 'PEP' if p < shared_peps else pep
            for k in range(3):
                q = np.exp(lvl + depth + rng.normal(0, 0.3))
                rows.append({
                    'Run': run, 'Channel': '', 'Precursor.Id': f'{pp}{p}_{k}2',
                    'Protein.Group': prot,
                    'Protein.Names': f'{prot}_{species}' if species else prot, 'Genes': f'G{p}',
                    'Proteotypic': 1, 'Stripped.Sequence': f'PEP{p}{k}',
                    'Modified.Sequence': f'PEP{p}{k}', 'Precursor.Charge': 2,
                    'Precursor.Normalised': q, 'Precursor.Quantity': q,
                    'Q.Value': 0.001, 'Lib.Q.Value': 0.001, 'Lib.PG.Q.Value': 0.001,
                    'PG.Q.Value': 0.001, 'PG.MaxLFQ': np.exp(lvl + depth),
                    'Precursor.Mz': 500 + p + k / 10,
                    'RT.Start': p / 10 + (rt_shift(p, k) if rt_shift else 0),
                    'RT.Stop': p / 10 + 0.1 + (rt_shift(p, k) if rt_shift else 0)})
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
            if n['step'] in ('enrich', 'annotate'):
                n['skip'] = True  # R (clusterProfiler, OrgDb), Complex Portal download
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

    def _run(self, name, fake, params=None):
        out = os.path.join(self.out, name)
        os.makedirs(out)
        cfg = self.config(out)
        ids = o._Ids(cfg['nodes'])
        enr = next(k for k, n in cfg['nodes'].items() if n['step'] == 'enrich')
        cfg['nodes'][enr]['skip'] = False
        cfg['nodes'][enr].setdefault('params', {}).update(params or {})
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

    def test_genemap(self):
        def fake(ctx, mode, df, prefix, universe=None, p=None):
            # enrich.r's map of the input identifiers to symbols.
            pd.DataFrame({'gene': df['gene'], 'mapped': [f'S{g[1:]}' for g in df['gene']],
                          'symbol': [f'S{g[1:]}' for g in df['gene']]}).to_csv(
                os.path.join(ctx.subdir('work'), f'{prefix}_map.csv'), index=False)
            t = pd.DataFrame({'ID': ['T1'], 'Description': 'term', 'p.adjust': 0.01,
                              'geneID': '/'.join(f'S{g[1:]}' for g in df['gene'][:3])})
            return t, pd.DataFrame()
        self._run('gm', fake)
        enr = next(r for r in o.status(os.path.join(self.out, 'gm'))['nodes']
                   if r['step'] == 'enrich')
        d = os.path.join(self.out, 'gm', enr['dir'])
        g = pd.read_csv(os.path.join(d, 'genemap_trt_vs_ctrl.tsv'), sep='\t')
        self.assertTrue(set(g['list']) <= {'up', 'down'})
        self.assertEqual(g['symbol'].iloc[0], f'S{g["Protein.Group"].iloc[0][1:]}')
        self.assertTrue(((g['list'] == 'up') == (g['log2FC'] > 0)).all())

    def test_detected_vs_proteome(self):
        calls = []

        def fake(ctx, mode, df, prefix, universe=None, p=None):
            calls.append((mode, prefix, universe, len(df)))
            t = pd.DataFrame({'ID': ['T1'], 'Description': 'term', 'p.adjust': 0.01,
                              'GeneRatio': '2/10', 'Count': 2})
            return t, pd.DataFrame()
        st = self._run('det', fake, {'analysis': 'detected'})
        self.assertIn(st['state'], ('done', 'current'), st)
        self.assertEqual(len(calls), 1)
        mode, prefix, universe, n = calls[0]
        self.assertEqual((mode, prefix, universe), ('ora', 'detected', None))
        enr = next(r for r in o.status(os.path.join(self.out, 'det'))['nodes']
                   if r['step'] == 'enrich')
        self.assertEqual(enr['record']['summary']['detected'], {'proteins': n, 'terms': 1})
        self.assertEqual([t['file'] for t in enr['record']['manifest']['tables']],
                         ['enrich_detected.tsv'])
        self.assertIn('every annotated gene', st['record']['manifest']['plots'][0]['info'])

    def test_no_terms_anywhere(self):
        st = self._run('none', lambda *a, **k: (pd.DataFrame(), pd.DataFrame()))
        self.assertIn(st['state'], ('done', 'current'), st)


def _fake_annotate(ctx, ids, organism, experimental=False):
    """Symbols G<n>; P00005-P00059 in the nucleus, the rest in the cytosol."""
    rows = []
    for i in ids:
        a = i.split(';')[0]
        n = int(a[1:]) if a[1:].isdigit() else None
        rows.append({'id': i, 'symbol': f'G{n}' if n is not None else '',
                     'compartments': '' if n is None else 'Nucleus' if n < 60 else 'Cytosol'})
    return pd.DataFrame(rows)


COMPLEX_TAB = (
    '#Complex ac\tRecommended name\tIdentifiers (and stoichiometry) of molecules in complex\t'
    'Expanded participant list\n'
    'CPX-1\tUp complex\tx\tP00005(1)|P00006(2)|P00007(1)|P00008(1)|[P00009,P00010](1)|'
    'P00011-PRO_0000001(1)|CHEBI:15422(1)\n'
    'CPX-2\tFlat complex\tx\tP00100(1)|P00101(1)|P00102(1)|Q99999(1)\n'
    'CPX-3\tBarely measured\tx\tP00120(1)|Q99998(1)\n')


class AnnotateTest(_ReportFixture, unittest.TestCase):

    def _cfg(self, name):
        out = os.path.join(self.out, name)
        os.makedirs(out)
        cfg = self.config(out)
        return out, cfg, o._Ids(cfg['nodes'])

    def test_compartments_and_complexes(self):
        out, cfg, ids = self._cfg('annot')
        cpx = os.path.join(out, '7227.tsv')
        with open(cpx, 'w') as f:
            f.write(COMPLEX_TAB)
        node = next(k for k, n in cfg['nodes'].items() if n['step'] == 'annotate')
        cfg['nodes'][node].update(skip=False, params={'complex_file': cpx, 'fc_min': 0.5,
                                                      'pval_thresh': 0.05})
        with mock.patch.object(stages, '_run_annotate_r', _fake_annotate), \
                mock.patch.object(stages, '_fetch_complex_portal',
                                  side_effect=AssertionError('no download with a file')):
            st = stages.run(out, config=cfg)
        bad = {k: v for k, v in st['nodes'].items() if v['state'] not in ('done', 'current')}
        self.assertEqual(bad, {})
        status = {r['id']: r for r in o.status(out)['nodes']}
        rec = status[node]['record']
        self.assertEqual(rec['summary']['complexes_known'], 3)
        d = os.path.join(out, status[node]['dir'])
        ct = pd.read_csv(os.path.join(d, 'compartments_trt_vs_ctrl.tsv'), sep='\t')
        nuc = ct[(ct['compartment'] == 'Nucleus') & (ct['list'] == 'up')].iloc[0]
        # The planted effect is on P00005-P00029: all nuclear here.
        self.assertGreater(nuc['in_list'], 10)
        self.assertGreater(nuc['in_list'] / nuc['list_size'], 0.6)  # a few false positives
        self.assertLess(nuc['adj_p_more'], 0.05)
        cx = pd.read_csv(os.path.join(d, 'complexes_trt_vs_ctrl.tsv'), sep='\t')
        self.assertEqual(list(cx['complex']), ['CPX-1', 'CPX-2'])   # CPX-3: 1 measured
        c1 = cx.iloc[0]
        self.assertEqual(c1['subunits'], 6)   # the [A,B] set is one subunit; CHEBI left out
        self.assertGreaterEqual(c1["up"], 3)
        self.assertLess(c1["p_up"], 0.05)
        m = pd.read_csv(os.path.join(d, 'complex_members_trt_vs_ctrl.tsv'), sep='\t',
                        keep_default_na=False)
        c2 = m[m['complex'] == 'CPX-2']
        self.assertEqual(c2.loc[c2['accessions'] == 'Q99999', 'measured'].tolist(), [False])
        self.assertEqual(c2.loc[c2['accessions'] == 'P00100', 'gene'].tolist(), ['G100'])
        tabs = {t['file']: t for t in rec['manifest']['tables']}
        self.assertEqual(tabs['complex_members_trt_vs_ctrl.tsv']['item'],
                         {'kind': 'protein', 'column': 'Protein.Group'})
        # Default plots of the step.
        plots = [r for r in status.values() if r['step'] in ('plot_compartments', 'plot_complexes')]
        self.assertEqual(len(plots), 2)
        files = {p['file'] for r in plots for p in r['record']['manifest']['plots']}
        self.assertIn('compartments.png', files)
        self.assertIn('complexes_trt_vs_ctrl.png', files)
        cxp = next(p for r in plots for p in r['record']['manifest']['plots']
                   if p['file'] == 'complexes_trt_vs_ctrl.png')
        self.assertIn('hits', cxp)   # subunit dots select proteins

    def _run_scope(self, name, params):
        out, cfg, ids = self._cfg(name)
        cpx = os.path.join(out, '7227.tsv')
        with open(cpx, 'w') as f:
            f.write(COMPLEX_TAB)
        node = next(k for k, n in cfg['nodes'].items() if n['step'] == 'annotate')
        cfg['nodes'][node].update(skip=False, params=dict(params, complex_file=cpx))
        prot = mock.Mock(return_value=({'Nucleus': 2000, 'Cytosol': 8000}, 10000, 20000))
        with mock.patch.object(stages, '_run_annotate_r', _fake_annotate), \
                mock.patch.object(stages, '_proteome_compartments', prot):
            st = stages.run(out, config=cfg)
        bad = {k: v for k, v in st['nodes'].items() if v['state'] not in ('done', 'current')}
        self.assertEqual(bad, {})
        status = {r['id']: r for r in o.status(out)['nodes']}
        return status, node, os.path.join(out, status[node]['dir']), prot

    def test_detected_vs_proteome(self):
        status, node, d, prot = self._run_scope('annot_det', {'proteins': 'detected'})
        self.assertEqual(prot.call_count, 1)
        rec = status[node]['record']
        self.assertEqual(rec['summary']['mode'], 'detected')
        self.assertEqual(list(rec['summary']['comparisons']), ['detected'])
        ct = pd.read_csv(os.path.join(d, 'compartments_detected.tsv'), sep='\t')
        self.assertEqual(set(ct['list']), {'in'})
        self.assertEqual(set(ct['background']), {'proteome'})
        nuc = ct[ct['compartment'] == 'Nucleus'].iloc[0]
        self.assertEqual((nuc['in_background'], nuc['background_size']), (2000, 10000))
        cx = pd.read_csv(os.path.join(d, 'complexes_detected.tsv'), sep='\t')
        self.assertIn('p_in', cx)
        self.assertTrue((cx['in_list'] == cx['measured']).all())
        plots = [r for r in status.values() if r['step'] in ('plot_compartments', 'plot_complexes')]
        files = {p['file'] for r in plots for p in r['record']['manifest']['plots']}
        self.assertIn('complexes_detected.png', files)

    def test_chosen_proteins(self):
        status, node, d, prot = self._run_scope(
            'annot_sub', {'proteins': 'subset', 'subset': ['P00005', 'P00006', 'P00007', 'P00100',
                                                           'NOPE']})
        self.assertEqual(prot.call_count, 0)   # against the detected proteins
        ct = pd.read_csv(os.path.join(d, 'compartments_selected.tsv'), sep='\t')
        self.assertEqual(set(ct['background']), {'detected'})
        self.assertEqual(ct['list_size'].max(), 4)
        m = pd.read_csv(os.path.join(d, 'complex_members_selected.tsv'), sep='\t',
                        keep_default_na=False)
        self.assertEqual(set(m.loc[m['Protein.Group'].isin(['P00005', 'P00006']), 'list']), {'in'})

    def test_chosen_needs_no_de(self):
        _, cfg, _ = self._cfg('annot_tree')
        de = next(k for k, n in cfg['nodes'].items() if n['step'] == 'de_fit')
        node = next(k for k, n in cfg['nodes'].items() if n['step'] == 'annotate')
        cfg['nodes'][de]['skip'] = True
        cfg['nodes'][node]['skip'] = False
        self.assertIn('Differential', o.resolve(cfg)['nodes'][node]['error'])
        cfg['nodes'][node].setdefault('params', {})['proteins'] = 'detected'
        self.assertEqual(o.resolve(cfg)['nodes'][node]['error'], '')

    def test_complexes_unavailable_keeps_compartments(self):
        out, cfg, ids = self._cfg('annot_nocpx')
        node = next(k for k, n in cfg['nodes'].items() if n['step'] == 'annotate')
        cfg['nodes'][node]['skip'] = False
        with mock.patch.object(stages, '_run_annotate_r', _fake_annotate), \
                mock.patch.object(stages, '_fetch_complex_portal',
                                  side_effect=RuntimeError('offline')):
            st = stages.run(out, config=cfg)
        self.assertEqual(st['nodes'][node]['state'], 'done')
        status = {r['id']: r for r in o.status(out)['nodes']}
        self.assertIn('offline', status[node]['record']['summary']['note'])

    def test_read_complexes(self):
        p = os.path.join(self.out, 'cpx.tsv')
        with open(p, 'w') as f:
            f.write(COMPLEX_TAB)
        c = stages._read_complexes(p)
        self.assertEqual(c[0][2], [['P00005'], ['P00006'], ['P00007'], ['P00008'],
                                   ['P00009', 'P00010'], ['P00011']])


class StringTest(_ReportFixture, unittest.TestCase):

    def test_string_network(self):
        out = os.path.join(self.out, 'string')
        os.makedirs(out)
        cfg = self.config(out)
        ids = o._Ids(cfg['nodes'])
        de = next(k for k, n in cfg['nodes'].items() if n['step'] == 'enrich')
        node = o._add(cfg, ids, 'string_network', de, {'fc_min': 0.5, 'pval_thresh': 0.05,
                                                       'go_organism': 'dmelanogaster'}, False)
        plot = o._add(cfg, ids, 'plot_string', node, {}, False)
        calls = []

        def fake_api(method, data, fmt='tsv'):
            calls.append((method, dict(data)))
            if method == 'version':
                return [{'string_version': '12.0'}]
            if method == 'get_string_ids':
                q = data['identifiers'].split('\r')
                return pd.DataFrame({'queryItem': q, 'stringId': [f'7227.S{x[1:]}' for x in q],
                                     'preferredName': [f'g{x[1:]}' for x in q]}).iloc[1:]
            sids = data['identifiers'].split('\r')
            pairs = [(sids[i], sids[i + 1]) for i in range(0, len(sids) - 1, 2)]
            return pd.DataFrame({'stringId_A': [a for a, _ in pairs], 'stringId_B': [b for _, b in pairs],
                                 'preferredName_A': 'a', 'preferredName_B': 'b',
                                 'score': '0.9', 'escore': '0.5'})
        with mock.patch.object(stages, '_string_api', fake_api):
            st = stages.run(out, config=cfg)
        bad = {k: v for k, v in st['nodes'].items() if v['state'] not in ('done', 'current')}
        self.assertEqual(bad, {})
        self.assertTrue(all(c[1].get('species') == 7227 for c in calls if c[0] != 'version'))
        net = [c for c in calls if c[0] == 'network']
        self.assertTrue(net and all(c[1]['required_score'] == 700 for c in net))
        status = {r['id']: r for r in o.status(out)['nodes']}
        rec = status[node]['record']
        self.assertEqual(rec['summary']['string_version'], '12.0')
        s = rec['summary']['comparisons']['trt_vs_ctrl']
        self.assertEqual(s['in_string'], s['proteins'] - 1)   # the first query unknown
        self.assertGreater(s['edges'], 3)
        d = os.path.join(out, status[node]['dir'])
        nodes = pd.read_csv(os.path.join(d, 'string_trt_vs_ctrl_nodes.tsv'), sep='\t',
                            keep_default_na=False)
        self.assertEqual((nodes['string_id'] == '').sum(), 1)
        self.assertTrue(set(nodes['list']) <= {'up', 'down'})
        e = pd.read_csv(os.path.join(d, 'string_trt_vs_ctrl_edges.tsv'), sep='\t')
        self.assertTrue(set(e['group_a']) | set(e['group_b']) <= set(nodes['Protein.Group']))
        p = status[plot]['record']['manifest']['plots']
        self.assertIn('string_trt_vs_ctrl.png', {x['file'] for x in p})
        self.assertTrue(all('hits' in x for x in p if x['file'].startswith('string_')))

    def test_detected_most_abundant(self):
        out = os.path.join(self.out, 'string_det')
        os.makedirs(out)
        cfg = self.config(out)
        ids = o._Ids(cfg['nodes'])
        qm = next(k for k, n in cfg['nodes'].items() if n['step'] == 'feature_cut')
        node = o._add(cfg, ids, 'string_network', qm, {'proteins': 'detected', 'max_proteins': 20,
                                                       'go_organism': 'dmelanogaster'}, False)
        plot = o._add(cfg, ids, 'plot_string', node, {}, False)

        def fake_api(method, data, fmt='tsv'):
            if method == 'version':
                return [{'string_version': '12.0'}]
            if method == 'get_string_ids':
                q = data['identifiers'].split('\r')
                return pd.DataFrame({'queryItem': q, 'stringId': [f'7227.S{x[1:]}' for x in q],
                                     'preferredName': [f'g{x[1:]}' for x in q]})
            sids = data['identifiers'].split('\r')
            return pd.DataFrame({'stringId_A': sids[:-1], 'stringId_B': sids[1:],
                                 'preferredName_A': 'a', 'preferredName_B': 'b', 'score': '0.9'})
        with mock.patch.object(stages, '_string_api', fake_api):
            st = stages.run(out, config=cfg)
        bad = {k: v for k, v in st['nodes'].items() if v['state'] not in ('done', 'current')}
        self.assertEqual(bad, {})
        status = {r['id']: r for r in o.status(out)['nodes']}
        s = status[node]['record']['summary']
        self.assertEqual(s['mode'], 'detected')
        self.assertEqual(s['comparisons']['detected']['proteins'], 20)
        self.assertGreater(s['comparisons']['detected']['of'], 20)
        self.assertIn('string_detected.png',
                      {x['file'] for x in status[plot]['record']['manifest']['plots']})

    def test_not_in_default_workflow(self):
        steps = {n['step'] for n in o.template()['nodes'].values()}
        self.assertNotIn('string_network', steps)
        self.assertIn('annotate', steps)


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


class MultiReportTest(_ReportFixture, unittest.TestCase):
    """Two searches of the same runs (merge) and two sets of runs (distinct)."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        os.makedirs(os.path.join(cls.out, 'human', 'final'))
        cls.report2 = os.path.join(cls.out, 'human', 'final', 'report.parquet')
        # Human groups 0-99 co-elute with the dros ones (same m/z and RT), 100-149
        # with their first precursor only, 150 on not at all.
        synthetic_report(cls.report2, seed=1, prefix='Q', pep='QEP', shared_peps=10,
                         species='HUMAN',
                         rt_shift=lambda p, k: 0 if p < 100 or (p < 150 and k == 0) else 5)
        cls.report_d = os.path.join(cls.out, 'dros', 'report.parquet')
        os.makedirs(os.path.dirname(cls.report_d))
        synthetic_report(cls.report_d, species='DROME')

    def multi_config(self, combine, samples):
        cfg = self.config(None)
        for n in cfg['nodes'].values():
            if n['step'] == 'read':
                n['params'].update(report_label='dros', more_reports=[self.report2],
                                   combine=combine)
            if n['step'] == 'samples':
                n['params'] = {'samples': samples}
            if n['step'] in ('normalize', 'outlier_qc', 'cluster_profiles', 'run_cut'):
                n['skip'] = True
        return cfg

    def node(self, out, step):
        return next(r for r in o.status(out)['nodes'] if r['step'] == step)

    def test_sources(self):
        p = {'report': '/a/dros/final/report.parquet', 'report_label': '',
             'more_reports': ['/b/human/diann-result/final/report.parquet',
                              'mine = /c/x.parquet', '/d/human/final/report.parquet']}
        self.assertEqual([lab for lab, _ in o.report_sources(p)],
                         ['dros', 'human', 'mine', 'human-2'])
        p['more_reports'] = ['x = /b/r.parquet', 'x = /c/r.parquet']
        with self.assertRaises(ValueError):
            o.report_sources(p)

    def test_merge(self):
        out = os.path.join(self.out, 'merge')
        os.makedirs(out)
        samples = [{'run': r, 'include': True, 'condition': r.split('_')[1]} for r in self.runs]
        st = stages.run(out, config=self.multi_config('merge', samples))
        bad = {k: v for k, v in st['nodes'].items() if v['state'] not in ('done', 'current')}
        self.assertEqual(bad, {})
        comb = self.node(out, 'read')['record']['summary']['combined']
        self.assertEqual(comb['sources'], ['dros', 'human'])
        self.assertEqual(comb['runs_in_every_source'], len(self.runs))
        self.assertEqual(comb['shared_protein_groups'], 5)       # the Cont_ groups
        self.assertEqual(comb['shared_precursor_ids'], 30)   # PEP0-9, in both searches
        clean = pd.read_parquet(os.path.join(out, self.node(out, 'precursor_filter')['dir'],
                                             'clean.parquet'))
        self.assertEqual(set(clean['Source']), {'dros', 'human'})
        self.assertIn('dros:Cont_P00000', set(clean['Protein.Group']))
        self.assertIn('human:Cont_P00000', set(clean['Protein.Group']))
        sh = clean[clean['Shared.Sources'] != '']
        self.assertEqual(set(sh['Shared.Sources']), {'dros,human'})
        self.assertTrue(sh['Precursor.Id'].str.match(r'^(dros|human):PEP').all())
        # Ids found by one search only keep their name; shared ones are renamed
        # in every run (also where only one search found them).
        one = ~clean['Precursor.Original'].str.match(r'^PEP\d_')
        self.assertTrue((clean.loc[one, 'Precursor.Id'] == clean.loc[one, 'Precursor.Original']).all())
        self.assertFalse((clean.loc[~one, 'Precursor.Id'] == clean.loc[~one, 'Precursor.Original']).any())
        # Both organisms' proteins are quantified, as separate groups.
        q = pd.read_parquet(os.path.join(out, self.node(out, 'quant')['dir'], 'quant.parquet'))
        self.assertTrue(any(c.startswith('P0') for c in q.columns))
        self.assertTrue(any(c.startswith('Q0') for c in q.columns))
        de = self.node(out, 'de_fit')['record']['summary']['comparisons']
        self.assertGreater(de['trt_vs_ctrl'], 10)

    def test_distinct(self):
        out = os.path.join(self.out, 'distinct')
        os.makedirs(out)
        samples = [{'run': f'{src}/{r}', 'include': True, 'batch': src,
                    'condition': r.split('_')[1]}
                   for src in ('dros', 'human') for r in self.runs]
        st = stages.run(out, config=self.multi_config('distinct', samples))
        bad = {k: v for k, v in st['nodes'].items() if v['state'] not in ('done', 'current')}
        self.assertEqual(bad, {})
        read = self.node(out, 'read')
        self.assertEqual(read['record']['summary']['n_runs'], 2 * len(self.runs))
        runs = pd.read_csv(os.path.join(out, read['dir'], 'runs.csv'))
        self.assertEqual(dict(zip(runs['Run'], runs['Source']))[f'human/{self.runs[0]}'], 'human')
        self.assertNotIn('Shared.Sources', pd.read_parquet(os.path.join(
            out, self.node(out, 'precursor_filter')['dir'], 'clean.parquet')).columns)

    def test_sets(self):
        out = os.path.join(self.out, 'sets')
        os.makedirs(out)
        samples = [{'run': r, 'include': True, 'condition': r.split('_')[1]} for r in self.runs]
        cfg = self.multi_config('merge', samples)
        for n in cfg['nodes'].values():
            if n['step'] == 'read':
                n['params']['report'] = self.report_d
                n['params']['report_label'] = ''
            if n['step'] == 'protein_sets':
                n['skip'] = False
                n['params'] = {'sets': ['big = set:HUMAN & ids:Q00005,Q00006 | contains:p0001',
                                        'clean_dros = set:DROME & not contaminant',
                                        'unshared = not shared & peptides>=3',
                                        'only_dros = set:DROME.clean & peptides>=2'],
                               'compare': ['DROME vs HUMAN']}
            if n['step'] == 'protein_select':
                n['skip'] = False
                n['params'] = {'keep_sets': ['HUMAN']}
        sid = next(k for k, n in cfg['nodes'].items() if n['step'] == 'samples')
        cfg['nodes']['p90'] = {'step': 'plot_set_counts', 'parent': sid,
                               'params': {'group_by': 'condition'}}
        cfg['nodes']['p91'] = {'step': 'plot_set_counts', 'parent': sid,
                               'params': {'stack': 'only_dros big', 'unit': 'peptides'}}
        cfg['order'] = list(cfg['order']) + ['p90', 'p91']
        st = stages.run(out, config=cfg)
        bad = {k: v for k, v in st['nodes'].items() if v['state'] not in ('done', 'current')}
        self.assertEqual(bad, {})
        ps = self.node(out, 'protein_sets')
        sm = ps['record']['summary']
        # Automatic sets: organisms (entry-name suffixes) and sources.
        self.assertEqual(sm['sets']['DROME'], sm['sets']['dros'])
        self.assertEqual(sm['sets']['HUMAN'], sm['sets']['human'])
        t = pd.read_csv(os.path.join(out, ps['dir'], 'protein_sets.csv'), keep_default_na=False)
        t = t.set_index('Protein.Group')
        sets = lambda g: t.loc[g, 'sets'].split(';')
        self.assertEqual(t.loc['Q00005', 'organism'], 'HUMAN')
        self.assertEqual(str(t.loc['dros:Cont_P00000', 'contaminant']), 'True')
        self.assertIn('big', sets('Q00005'))
        self.assertIn('big', sets('P00010'))          # contains:p0001
        self.assertNotIn('big', sets('Q00007'))
        self.assertNotIn('clean_dros', sets('dros:Cont_P00000'))
        self.assertIn('clean_dros', sets('P00100'))
        self.assertEqual(str(t.loc['Q00009', 'shared']), 'True')   # PEP ids, p < 10
        self.assertIn('unshared', sets('Q00100'))
        self.assertEqual(int(t.loc['Q00100', 'n_peptides']), 3)
        # Only the human groups are quantified.
        q = pd.read_parquet(os.path.join(out, self.node(out, 'quant')['dir'], 'quant.parquet'))
        cols = [c for c in q.columns if c != 'RunID']
        self.assertTrue(cols and all(c.startswith('Q0') for c in cols), cols[:5])
        with self.assertRaises(ValueError):
            o.parse_sets(['a = organism:X &'])
        # Shared precursors: dros groups vs the human ones.
        cat = t['DROME vs HUMAN']
        self.assertEqual(cat['P00050'], 'degen')
        self.assertEqual(cat['P00120'], 'mixed')
        self.assertEqual(cat['P00200'], 'clean')
        self.assertEqual(cat['dros:Cont_P00001'], 'contaminant')
        self.assertEqual(t.loc['P00120', 'DROME vs HUMAN partner'], 'Q00120')
        self.assertEqual(str(t.loc['P00120', 'DROME vs HUMAN matched']), '1')
        self.assertEqual(cat['Q00050'], '')                    # not in the query set
        self.assertIn('only_dros', sets('P00200'))
        self.assertNotIn('only_dros', sets('P00050'))
        comp = sm['comparisons']['DROME vs HUMAN']
        self.assertEqual(comp['clean'], len(t[cat == 'clean']))
        # Per-run counts.
        plots = {r['id']: r for r in o.status(out)['nodes'] if r['id'] in ('p90', 'p91')}
        c = pd.read_csv(os.path.join(out, plots['p90']['dir'], 'set_counts.csv'))
        self.assertEqual(set(c['category']), {'clean', 'mixed', 'degen', 'contaminant'})
        self.assertEqual(set(c['block']), {'ctrl', 'trt', 'trt2'})
        self.assertTrue(os.path.exists(os.path.join(out, plots['p90']['dir'], 'set_counts.png')))
        c = pd.read_csv(os.path.join(out, plots['p91']['dir'], 'set_counts.csv'))
        self.assertEqual(set(c['category']), {'only_dros', 'big', 'other'})
        self.assertTrue(os.path.exists(os.path.join(out, plots['p91']['dir'], 'set_counts.png')))

    def test_run_overview(self):
        """The Read step's runs table: identifications at 1%, protein groups per
        organism, and DIA-NN's .stats.tsv when it is beside the report."""
        rows = []
        for run, n_h, n_y in (('r1', 12, 11), ('r2', 10, 0)):
            for i in range(n_h):
                rows.append((run, f'H{i}', f'P{i}', f'X{i}_HUMAN', 0.001))
            for i in range(n_y):
                rows.append((run, f'Y{i}', f'Q{i}', f'X{i}_YEAST', 0.001))
            rows.append((run, 'bad', 'Z1', 'Z1_HUMAN', 0.5))
        df = pd.DataFrame(rows, columns=['Run', 'Precursor.Id', 'Protein.Group', 'Protein.Names',
                                         'Q.Value'])
        df['PG.Q.Value'] = 0.001
        d = os.path.join(self.out, 'overview')
        os.makedirs(d)
        rep = os.path.join(d, 'report.parquet')
        pd.DataFrame({'File.Name': [r'D:\\data\\r1.raw', '/x/r2.d'], 'MS1.Signal': [1e9, 2e9],
                      'FWHM.RT': [0.1, 0.2]}).to_csv(os.path.join(d, 'report.stats.tsv'),
                                                     sep='\t', index=False)
        t = stages._run_overview(df, [('a', rep)], {'sources': ['a']})
        self.assertEqual(t.loc['r1', 'precursors_id'], 23)
        self.assertEqual(t.loc['r1', 'protein_groups_HUMAN'], 12)
        self.assertEqual(t.loc['r2', 'protein_groups_YEAST'], 0)
        self.assertEqual(t.loc['r2', 'ms1_signal'], 2e9)
        self.assertEqual(t.loc['r1', 'fwhm_rt'], 0.1)
        one = stages._run_overview(df[df['Protein.Names'].str.endswith('HUMAN')], [('a', rep + 'x')],
                                   {'sources': ['a']})
        self.assertEqual([c for c in one.columns if c.startswith('protein_groups_')], ['protein_groups_id'])
        self.assertNotIn('ms1_signal', one.columns)

    def test_auto_compare(self):
        """Protein sets turned on with nothing given: the two organisms are
        compared both ways, and the step's default plots are drawn."""
        out = os.path.join(self.out, 'autocmp')
        os.makedirs(out)
        samples = [{'run': r, 'include': True, 'condition': r.split('_')[1]} for r in self.runs]
        cfg = self.multi_config('merge', samples)
        for n in cfg['nodes'].values():
            if n['step'] == 'read':
                n['params']['report'] = self.report_d
                n['params']['report_label'] = ''
            if n['step'] == 'protein_sets':
                n['skip'] = False
                n['params'] = {}
        st = stages.run(out, config=cfg)
        bad = {k: v for k, v in st['nodes'].items() if v['state'] not in ('done', 'current')}
        self.assertEqual(bad, {})
        sm = self.node(out, 'protein_sets')['record']['summary']
        self.assertEqual(sorted(sm['comparisons']), ['DROME vs HUMAN', 'HUMAN vs DROME'])
        self.assertIn('DROME.clean', sm['sets'])
        self.assertIn('HUMAN.degen', sm['sets'])
        status = o.status(out)['nodes']
        ps = next(r['id'] for r in status if r['step'] == 'protein_sets')
        drawn = {r['step']: r for r in status if r['step'] in ('plot_set_counts', 'plot_set_summary')
                 and cfg['nodes'][r['id']]['parent'] == ps}
        self.assertEqual(sorted(drawn), ['plot_set_counts', 'plot_set_summary'])
        for r in drawn.values():
            self.assertTrue(r['record']['manifest']['plots'], r['step'])

    def test_auto_comparisons_many(self):
        orgs = ['HUMAN'] * 12 + ['YEAST'] * 12 + ['ECOLI'] * 11 + ['PIG'] * 3 + ['BOVIN'] * 12
        t = pd.DataFrame({'organism': orgs + ['HUMAN+YEAST', 'unknown'],
                          'contaminant': [False] * 38 + [True] * 12 + [False, False]},
                         index=[f'G{i}' for i in range(len(orgs) + 2)])
        sets, how = {}, {}
        pairs = stages._auto_comparisons(t, sets, how)
        # BOVIN: contaminants only; PIG: too few.
        self.assertEqual(pairs, [(o, f'not_{o}', o) for o in ('ECOLI', 'HUMAN', 'YEAST')])
        self.assertEqual(int(sets['not_HUMAN'].sum()), 12 + 11 + 3 + 1)
        self.assertTrue(sets['not_HUMAN']['G50'])          # HUMAN+YEAST: also yeast
        self.assertFalse(sets['not_HUMAN']['G51'])         # unknown
        one = pd.DataFrame({'organism': ['HUMAN'] * 20, 'contaminant': False})
        self.assertEqual(stages._auto_comparisons(one, {}, {}), [])

    def test_match_by_precursor(self):
        q = pd.DataFrame({'Run': ['a', 'a', 'b'], 'Precursor.Id': ['x', 'y', 'x']})
        r = pd.DataFrame({'Run': ['a', 'b'], 'Precursor.Id': ['x', 'y']}, index=[10, 11])
        qi, ri = stages._match_pairs(q, r, {'match': 'precursor', 'within': 'run'})
        self.assertEqual(list(zip(qi, ri)), [(0, 10)])
        qi, ri = stages._match_pairs(q, r, {'match': 'precursor', 'within': 'all'})
        self.assertEqual(sorted(zip(qi, ri)), [(0, 10), (1, 11), (2, 10)])

    def test_enrich_on_protein_sets(self):
        """The Enrichment step's protein-sets analysis: no comparison needed, the
        identified background limited to the list's organism."""
        out = os.path.join(self.out, 'enrich_sets')
        os.makedirs(out)
        samples = [{'run': r, 'include': True, 'condition': r.split('_')[1]} for r in self.runs]
        cfg = self.multi_config('merge', samples)
        for n in cfg['nodes'].values():
            if n['step'] == 'read':
                n['params']['report'] = self.report_d
                n['params']['report_label'] = ''
            if n['step'] == 'protein_sets':
                n['skip'] = False
                n['params'] = {'compare': ['DROME vs HUMAN']}
            if n['step'] == 'de_fit':
                n['skip'] = True
        enr = next(k for k, n in cfg['nodes'].items() if n['step'] == 'enrich')
        cfg['nodes'][enr].update(skip=False, params={'analysis': 'sets', 'go_organism': 'auto',
                                                     'set_lists': ['DROME.clean', 'HUMAN']})
        cfg['nodes']['p95'] = {'step': 'plot_set_enrich', 'parent': enr, 'params': {}}
        cfg['order'] = list(cfg['order']) + ['p95']
        calls = []

        def fake_enrich(ctx, mode, df, prefix, universe=None, p=None):
            calls.append((prefix, len(df), len(universe), p['go_organism']))
            return pd.DataFrame({'ID': ['GO:1'], 'Description': ['t'], 'p.adjust': [0.01],
                                 'GeneRatio': ['1/2'], 'Count': [1]}), pd.DataFrame()
        self.assertEqual(o.resolve(cfg)['nodes'][enr]['error'], '')
        with mock.patch.object(stages, '_run_enrich_r', fake_enrich):
            st = stages.run(out, config=cfg)
        self.assertIn(st['nodes'][enr]['state'], ('done', 'current'))
        self.assertIn(st['nodes']['p95']['state'], ('done', 'current'))
        status = {r['id']: r for r in o.status(out)['nodes']}
        summ = status[enr]['record']['summary']
        self.assertEqual(summ['analysis'], 'sets')
        self.assertEqual(sorted(summ['lists']), ['DROME.clean', 'HUMAN'])
        orgs = {c[0]: c[3] for c in calls}
        self.assertEqual(orgs, {'set_DROME.clean': 'dmelanogaster', 'set_HUMAN': 'hsapiens'})
        # Each list's background: its own organism's groups, not every one.
        bg = {c[0]: c[2] for c in calls}
        self.assertLess(bg['set_DROME.clean'], summ['background'])
        self.assertLess(bg['set_HUMAN'], summ['background'])
        self.assertLessEqual(bg['set_DROME.clean'] + bg['set_HUMAN'], summ['background'] + 50)
        dot = next(r for r in status.values() if r['step'] == 'plot_enrich_dot'
                   and cfg['nodes'][r['id']]['parent'] == enr)
        self.assertTrue(dot['record']['manifest']['plots'])

    def test_set_analyses(self):
        """Set enrichment, set heatmap / summary and shared identifications by set."""
        out = os.path.join(self.out, 'phase4')
        os.makedirs(out)
        samples = [{'run': r, 'include': True, 'condition': r.split('_')[1]} for r in self.runs]
        cfg = self.multi_config('merge', samples)
        for n in cfg['nodes'].values():
            if n['step'] == 'read':
                n['params']['report'] = self.report_d
                n['params']['report_label'] = ''
            if n['step'] == 'protein_sets':
                n['skip'] = False
                n['params'] = {'compare': ['DROME vs HUMAN']}
        sid = next(k for k, n in cfg['nodes'].items() if n['step'] == 'samples')
        add = {
            'n90': {'step': 'set_enrich', 'parent': sid,
                    'params': {'lists': ['DROME.clean', 'DROME.degen'], 'universe': 'DROME',
                               'per': 'condition'}},
            'p90': {'step': 'plot_set_enrich', 'parent': 'n90', 'params': {}},
            'p91': {'step': 'plot_set_heatmap', 'parent': sid,
                    'params': {'sets': ['DROME.mixed'], 'per': 'condition', 'top_n': 20}},
            'p92': {'step': 'plot_set_summary', 'parent': sid, 'params': {}},
            'p93': {'step': 'plot_id_overlap', 'parent': sid,
                    'params': {'only_sets': ['DROME.clean', 'HUMAN'], 'match': 'accession',
                               'group_by': 'condition'}},
        }
        cfg['nodes'].update(add)
        cfg['order'] = list(cfg['order']) + list(add)
        calls = []

        def fake_enrich(ctx, mode, df, prefix, universe=None, p=None):
            calls.append((prefix, len(df), len(universe), p['go_organism']))
            genes = sorted(df['gene'])[:3]
            return pd.DataFrame({'ID': [f'GO:{g}' for g in genes] + ['GO:common'],
                                 'Description': genes + ['common'],
                                 'p.adjust': [0.01] * (len(genes) + 1)}), pd.DataFrame()
        with mock.patch.object(stages, '_run_enrich_r', fake_enrich):
            st = stages.run(out, config=cfg)
        bad = {k: v for k, v in st['nodes'].items() if v['state'] not in ('done', 'current')}
        self.assertEqual(bad, {})
        status = {r['id']: r for r in o.status(out)['nodes']}
        # One list per set and condition, organism from the entry names.
        lists = status['n90']['record']['summary']['lists']
        self.assertEqual(sorted(lists), sorted(f'{s} {c}' for s in ('DROME.clean', 'DROME.degen')
                                               for c in ('ctrl', 'trt', 'trt2')))
        self.assertTrue(all(c[3] == 'dmelanogaster' for c in calls))
        self.assertTrue(all(v['proteins'] > 0 for v in lists.values()))
        ov = pd.read_csv(os.path.join(out, status['p90']['dir'], 'term_overlap.csv'), index_col=0)
        self.assertEqual(ov.shape, (6, 6))
        self.assertTrue((np.diag(ov.to_numpy()) == 1).all())
        # Wide table of the mixed groups.
        w = pd.read_csv(os.path.join(out, status['p91']['dir'], 'set_quantities.csv'),
                        index_col=0, keep_default_na=False)
        self.assertTrue(len(w) and set(w['DROME vs HUMAN']) == {'mixed'})
        self.assertIn('log2 MaxLFQ trt', w.columns)
        self.assertIn('precursors ctrl', w.columns)
        self.assertTrue(os.path.exists(os.path.join(out, status['p91']['dir'], 'set_heatmap.png')))
        s = pd.read_csv(os.path.join(out, status['p92']['dir'], 'precursors_per_group.csv'))
        g = s[(s['group'] == 'ctrl') & (s['category'] == 'clean')]['geomean_precursors'].iat[0]
        self.assertAlmostEqual(g, 3.0, delta=0.3)
        # Shared identifications between conditions, of the two sets only.
        titles = [x['title'] for x in status['p93']['record']['manifest']['plots']]
        self.assertIn('Shared identifications between conditions', titles)
        c = pd.read_csv(os.path.join(out, status['p93']['dir'], 'overlap_conditions.csv'))
        pg = c[(c['level'] == 'protein_groups') & (c['stage'] == 'before')
               & (c['row'] == c['column'])]
        ps = next(r for r in status.values() if r['step'] == 'protein_sets')['record']['summary']
        self.assertLessEqual(pg['n_column'].max(),
                             ps['comparisons']['DROME vs HUMAN']['clean'] + ps['sets']['HUMAN'])
