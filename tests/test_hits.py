"""Hit maps: recorded positions land on the marks in the saved PNG.

Run from packages/:  python3 -m unittest proteomeio.tests.test_hits
"""
import os
import shutil
import tempfile
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from proteomeio import hits, options as o, stages

RGB = ['#ff0000', '#00ff00', '#0000ff']
PURE = {(255, 0, 0): 'r', (0, 255, 0): 'g', (0, 0, 255): 'b'}


class HitsTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir)
        plt.close('all')

    def save(self, fig, remap=None):
        name = stages._save_fig(fig, os.path.join(self.dir, 'f.png'), remap=remap)
        from PIL import Image
        img = np.asarray(Image.open(os.path.join(self.dir, 'f.png')).convert('RGB')).astype(int)
        h = o.read_json(os.path.join(self.dir, name)) if name else None
        if h:
            self.assertEqual((h['height'], h['width']), img.shape[:2])
        return h, img

    def colour(self, img, x, y):
        return PURE.get(tuple(img[int(y), int(x)]))

    def test_scatter_with_cropped_margins(self):
        fig, ax = plt.subplots(figsize=(5, 4))
        sc = ax.scatter([0, 1, 2], [0, 2, 1], c=RGB, s=200)
        ax.set_title('a long title ' * 8)          # the tight bbox crops around it
        ax.set_xlim(-0.5, 1.5)                      # the third point is outside
        hits.tag_points(sc, 'run', ['r', 'g', 'b'])
        h, img = self.save(fig)
        L, = h['layers']
        self.assertEqual(L['ids'], ['r', 'g'])
        for (x, y), i in zip(L['xy'], L['ids']):
            self.assertEqual(self.colour(img, x, y), i)

    def test_invisible_points_3d_and_remap(self):
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(projection='3d')
        ax.scatter([0, 1, 2], [0, 1, 0], [0, 2, 1], c=RGB, s=300, depthshade=False)
        hits.points(ax, [0, 1, 2], [0, 1, 0], 'run', ['r', 'g', 'b'], z=[0, 2, 1])
        hits.tag_axis(ax, 'z', 'pca_loadings.csv', 'PC2')
        h, img = self.save(fig, remap={'run': {'g': ('G', 'g#H')}})
        L, = h['layers']
        self.assertEqual(L['ids'], ['r', 'G', 'b'])
        self.assertEqual(L['labels'], [None, 'g#H', None])
        for (x, y), i in zip(L['xy'], 'rgb'):
            self.assertEqual(self.colour(img, x, y), i)
        a, = h['axes']
        self.assertEqual((a['table'], a['column']), ('pca_loadings.csv', 'PC2'))
        self.assertTrue(a['box'][0] < a['box'][2] and a['box'][1] < a['box'][3])

    def test_heatmap_cells_and_bands(self):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 4))
        im = a1.imshow(np.array([[0, 1, 2], [2, 0, 1]]), cmap=ListedColormap(RGB),
                       aspect='auto')
        hits.tag_grid(a1, im, rows=('run', ['x', 'y']), cols=('protein', ['p', 'q', 's']))
        a2.barh(range(3), [3, 3, 3], color=RGB, height=0.9)
        hits.tag_bands(a2, 'y', 'run', ['r', 'g', 'b'])
        h, img = self.save(fig)
        grid, bands = h['layers']
        x0, y0, x1, y1 = grid['box']
        want = [['r', 'g', 'b'], ['b', 'r', 'g']]
        for i in range(2):
            for j in range(3):
                x = x0 + (j + 0.5) / 3 * (x1 - x0)
                y = y0 + (i + 0.5) / 2 * (y1 - y0)
                self.assertEqual(self.colour(img, x, y), want[i][j])
        x0, y0, x1, y1 = bands['box']
        self.assertIsNone(bands['cols'])
        for i, c in enumerate('rgb'):
            y = y0 + (i + 0.5) / 3 * (y1 - y0)
            self.assertEqual(self.colour(img, x0 + 0.1 * (x1 - x0), y), c)

    def test_untagged_figure_has_no_hit_map(self):
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        h, _ = self.save(fig)
        self.assertIsNone(h)
        self.assertFalse(os.path.exists(os.path.join(self.dir, 'f.hits.json')))


class FeatureCutKeyTest(unittest.TestCase):
    def test_new_fields_keep_old_keys(self):
        n = {'step': 'feature_cut', 'params': {'feature_cut_mode': 'smooth-min',
                                               'feature_cut_n': 20, 'smooth_sigma': 10.0}}
        old = o.node_key(n, {})
        n['params'].update(drop_proteins=[], only_proteins=[])
        self.assertEqual(o.node_key(n, {}), old)
        n['params']['drop_proteins'] = ['P1']
        self.assertNotEqual(o.node_key(n, {}), old)


if __name__ == '__main__':
    unittest.main()
