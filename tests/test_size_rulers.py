"""Cell-size ruler normalisation (Lanz et al. 2023) on synthetic single cells.

Run from packages/:  python3 -m unittest discover -s proteomeio/tests
"""
import os
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd

from proteomeio import options as o, stages, processing as pr
from proteomeio.tests import fake_r
from proteomeio.tests.test_stages import _ReportFixture


def _ref():
    return pd.read_csv(pr.SIZE_SLOPES_FILE)


def _genes(n, seed=0):
    """n reference proteins with an RPE slope and a single-word gene symbol,
    histones H4 and H3.2 included."""
    ref = _ref()
    ref = ref[ref['slope_rpe'].notna() & ref['genes'].notna()]
    ref = ref[~ref['genes'].str.contains(';')]
    first = ref['genes'].str.split().str[0]
    ref = ref[~first.duplicated(keep=False)].assign(sym=first)
    pick = ref.sample(n - 2, random_state=seed)
    h = _ref().set_index('entry_name').loc[['H4_HUMAN', 'H32_HUMAN']]
    hist = pd.DataFrame({'sym': ['H4C1', 'H3C15'], 'slope_rpe': h['slope_rpe'].values,
                         'uniprot': h['uniprot'].values, 'entry_name': h.index})
    return pd.concat([hist, pick[['sym', 'slope_rpe', 'uniprot', 'entry_name']]],
                     ignore_index=True)


def synthetic_cells(n_cells=40, n_prot=300, seed=1):
    """Precursor log intensities with a planted per-cell size effect
    (slope x log size) and per-cell loading differences."""
    rng = np.random.default_rng(seed)
    g = _genes(n_prot, seed)
    m = rng.normal(0, 0.35, n_cells)
    load = rng.normal(0, 0.5, n_cells)
    rows, groups = {}, {}
    for i, r in g.iterrows():
        base = rng.normal(16, 1.5)
        for k in range(3):
            pid = f'{r.sym}_{k}'
            v = base + rng.normal(0, 0.3) + r.slope_rpe * m + load + rng.normal(0, 0.15, n_cells)
            v[rng.random(n_cells) < 0.05] = np.nan
            rows[pid] = v
            groups[pid] = f'X{i:04d}'
    cells = [f'c{j:02d}' for j in range(n_cells)]
    logmat = pd.DataFrame(rows, index=cells).T
    pg = pd.Series(groups)
    gtab = pd.DataFrame({'Protein.Group': [f'X{i:04d}' for i in range(n_prot)],
                         'Genes': g['sym'].str.capitalize().values})  # mouse-style case
    return logmat, pg, gtab, pd.Series(m, index=cells), g


class SizeSlopesTest(unittest.TestCase):
    def test_matching(self):
        ref = _ref().set_index('entry_name')
        groups = pd.DataFrame({
            'Protein.Group': ['MOUSE1', 'P62805', 'Q71DI3-2;A0A000', 'AMBIG', 'NONE'],
            'Genes': ['H4c1;H4c2', '', '', 'H4C1;H2AX', 'Zzz9']})
        s = pr.size_slopes_for(groups, reference='rpe')
        self.assertEqual(s.loc['MOUSE1', 'entry_name'], 'H4_HUMAN')
        self.assertEqual(s.loc['MOUSE1', 'match'], 'gene')
        self.assertEqual(s.loc['P62805', 'match'], 'accession')
        self.assertAlmostEqual(s.loc['P62805', 'slope'], ref.loc['H4_HUMAN', 'slope_rpe'])
        self.assertEqual(s.loc['Q71DI3-2;A0A000', 'entry_name'], 'H32_HUMAN')
        self.assertNotIn('AMBIG', s.index)   # two reference proteins
        self.assertNotIn('NONE', s.index)
        hlf = pr.size_slopes_for(groups, reference='hlf')
        self.assertAlmostEqual(hlf.loc['MOUSE1', 'slope'], ref.loc['H4_HUMAN', 'slope_hlf'])


class SizeRulerTest(unittest.TestCase):
    def test_recovers_size_and_removes_it(self):
        logmat, pg, gtab, m_true, g = synthetic_cells()
        slopes = pr.size_slopes_for(gtab)['slope']
        self.assertEqual(len(slopes), len(gtab))
        norm, m, rulers = pr.normalize_size_rulers(logmat, pg, slopes, n_rulers=5)
        self.assertEqual(len(rulers), 5)
        self.assertTrue((rulers['slope'].abs() >= 0.3).all())
        self.assertGreater(np.corrcoef(m, m_true)[0, 1], 0.95)
        self.assertAlmostEqual(float(m.mean()), 0.0, places=9)
        # The size effect is gone: protein profiles no longer follow the true size.
        def size_corr(mat):
            prot = mat.sub(mat.mean(axis=1), axis=0).groupby(pg).median()
            steep = slopes[slopes.abs() > 0.4].index
            return prot.loc[steep].T.corrwith(m_true).abs().median()
        med, _ = pr.normalize_median(logmat)
        self.assertGreater(size_corr(med), 0.6)
        self.assertLess(size_corr(norm), 0.3)
        self.assertEqual(norm.shape, logmat.shape)
        self.assertTrue(norm.isna().equals(logmat.isna()))

    def test_no_rulers(self):
        logmat, pg, _, _, _ = synthetic_cells(n_prot=20)
        with self.assertRaisesRegex(ValueError, 'no size-ruler proteins'):
            pr.normalize_size_rulers(logmat, pg, pd.Series(dtype=float))


class KeyDefaultTest(unittest.TestCase):
    def test_new_fields_keep_old_keys(self):
        full = o.params_of('normalize', {'method': 'median'})
        old = {k: v for k, v in full.items() if k not in ('ruler_ref', 'n_rulers')}
        key = lambda p: o.node_key({'step': 'normalize', 'params': p}, {})
        self.assertEqual(key(full), key(old))
        self.assertNotEqual(key(dict(full, n_rulers=6)), key(full))
        self.assertNotEqual(key(dict(full, method='size_rulers')), key(full))


class SizeRulerStageTest(_ReportFixture, unittest.TestCase):
    """The normalize step with method size_rulers in a full run, on the shared
    synthetic report with real gene symbols and a planted size effect."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        df = pd.read_parquet(cls.report)
        prots = sorted(df['Protein.Group'].unique())
        g = _genes(len(prots), seed=3)
        sym = dict(zip(prots, g['sym'].str.capitalize()))
        slope = dict(zip(prots, g['slope_rpe']))
        runs = sorted(df['Run'].unique())
        m = dict(zip(runs, np.random.default_rng(5).normal(0, 0.4, len(runs))))
        df['Genes'] = df['Protein.Group'].map(sym)
        shift = np.exp(df['Protein.Group'].map(slope) * df['Run'].map(m))
        for c in ('Precursor.Normalised', 'Precursor.Quantity', 'PG.MaxLFQ'):
            df[c] = df[c] * shift
        df.to_parquet(cls.report, index=False)
        cls.m = pd.Series(m)

    def test_size_rulers_step(self):
        out = os.path.join(self.out, 'sr')
        os.makedirs(out)
        cfg = self.config(out)
        norm = next(k for k, n in cfg['nodes'].items() if n['step'] == 'normalize')
        cfg['nodes'][norm]['params'] = {'method': 'size_rulers'}
        for n in cfg['nodes'].values():
            if n['step'] == 'cluster_profiles':
                n['skip'] = True  # too few DE hits once size noise is planted (any method)
        st = stages.run(out, config=cfg)
        self.assertEqual(st['nodes'][norm]['state'], 'done')
        rec = {r['id']: r for r in o.status(out)['nodes']}[norm]
        summ = rec['record']['summary']
        self.assertEqual(summ['method'], 'size_rulers')
        self.assertEqual(len(summ['rulers']), 5)
        files = {t['file'] for t in rec['record']['manifest']['tables']}
        self.assertTrue({'size_rulers.csv', 'cell_sizes.csv'} <= files)
        sizes = pd.read_csv(os.path.join(out, rec['dir'], 'cell_sizes.csv'), index_col=0)
        # 9 runs survive the run cut; five noisy rulers give a rough estimate.
        self.assertGreater(np.corrcoef(sizes['log2_size'], self.m[sizes.index])[0, 1], 0.75)
        plots = {p['file'] for p in rec['record']['manifest']['plots']}
        self.assertIn('cell_sizes.png', plots)
        bad = {k: v for k, v in st['nodes'].items() if v['state'] not in ('done', 'current')}
        self.assertEqual(bad, {})


if __name__ == '__main__':
    unittest.main()
