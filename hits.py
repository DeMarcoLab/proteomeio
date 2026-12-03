"""
proteomeio.hits
===============
Hit maps: where the selectable marks of a saved figure are, in pixels of the
PNG, so that a viewer (the autodiann UI) can lay a transparent overlay on the
image and let runs or protein groups be picked from it.

Plotting functions tag what they draw; the tags are plain attributes, inert
outside :func:`save`:

* :func:`tag_points` -- a scatter (one point per item; 3-D scatters too).
* :func:`tag_grid` -- a heatmap drawn with ``imshow``: rows and / or columns.
* :func:`tag_bands` -- one band per item along an axis (bars or boxes at
  positions 0, 1, ...).
* :func:`tag_axis` -- an axis whose label / tick area opens a table (e.g. PCA
  loadings).

*kind* is ``'run'`` (a run of the samples table) or ``'protein'`` (a protein
group). :func:`save` writes the PNG and returns the hit map::

    {"version": 1, "width": W, "height": H,          # PNG pixels
     "layers": [
       {"type": "points", "kind": "run", "ids": [...], "labels": [...],
        "xy": [[x, y], ...]},
       {"type": "grid", "box": [x0, y0, x1, y1],      # corner of row 0 / column 0,
        "rows": {"kind", "ids", "labels"} | null,     # then the opposite corner
        "cols": {"kind", "ids", "labels"} | null}],
     "axes": [{"box": [x0, y0, x1, y1], "table": "pca_loadings.csv",
               "column": "PC1", "title": "PC1"}]}

Pixel y grows downwards (image convention). A grid's row i spans the
fraction [i/n, (i+1)/n] of the way from y0 to y1 (columns likewise in x).
"""

import json
import struct

import numpy as np

ATTR = '_pio_hits'
VERSION = 1


def _tags(obj):
    if not hasattr(obj, ATTR):
        setattr(obj, ATTR, [])
    return getattr(obj, ATTR)


def _strs(xs):
    return None if xs is None else [str(x) for x in xs]


def tag_points(artist, kind, ids, labels=None):
    """*artist*: a scatter (PathCollection) or a Line2D with markers, one
    point per id, in order."""
    _tags(artist).append({'type': 'points', 'kind': kind, 'ids': _strs(ids),
                          'labels': _strs(labels)})
    return artist


def points(ax, x, y, kind, ids, z=None, labels=None):
    """An invisible scatter at (x, y[, z]) carrying the tags: for plots whose
    marks are drawn otherwise (several coloured scatters, a 2-D histogram).
    Leaves the axis limits as they are."""
    lims = (ax.get_xlim(), ax.get_ylim()) if z is None else None
    auto = (ax.get_autoscalex_on(), ax.get_autoscaley_on())
    args = (x, y) if z is None else (x, y, z)
    art = ax.scatter(*args, s=0, alpha=0, label='_nolegend_')
    if lims is not None and ax.has_data():
        ax.set_xlim(*lims[0])
        ax.set_ylim(*lims[1])
        ax.set_autoscalex_on(auto[0])
        ax.set_autoscaley_on(auto[1])
    return tag_points(art, kind, ids, labels)


def tag_grid(ax, image, rows=None, cols=None):
    """*image*: the AxesImage of a heatmap. *rows* / *cols*: (kind, ids) or
    (kind, ids, labels), in display order (row 0 first)."""
    def spec(x):
        if x is None:
            return None
        kind, ids, *labels = x
        return {'kind': kind, 'ids': _strs(ids), 'labels': _strs(labels[0]) if labels else None}
    _tags(ax).append({'type': 'grid', 'image': image, 'rows': spec(rows), 'cols': spec(cols)})
    return ax


def tag_bands(ax, axis, kind, ids, labels=None):
    """Item i occupies data positions [i - 0.5, i + 0.5] along *axis* ('x' or
    'y'), the whole axes the other way (bar charts, one box per sample)."""
    _tags(ax).append({'type': 'bands', 'axis': axis, 'kind': kind, 'ids': _strs(ids),
                      'labels': _strs(labels)})
    return ax


def tag_axis(ax, axis, table, column, title=None):
    """Clicking *axis* ('x', 'y' or 'z') of *ax* opens *table* (a file of the
    same output folder), at *column*."""
    _tags(ax).append({'type': 'axis', 'axis': axis, 'table': table, 'column': column,
                      'title': title or column})
    return ax


# ---------------------------------------------------------------------------

def _png_size(path):
    with open(path, 'rb') as f:
        head = f.read(24)
    return struct.unpack('>II', head[16:24])


def _box(b, px):
    (x0, y0), (x1, y1) = px(b.x0, b.y0), px(b.x1, b.y1)
    return [round(float(v), 1) for v in (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))]


def _points(artist, ax, tag, px):
    from matplotlib.lines import Line2D
    if isinstance(artist, Line2D):
        xy, tr = np.column_stack(artist.get_data()).astype(float), artist.get_transform()
    else:
        xy, tr = np.asarray(artist.get_offsets(), float), artist.get_offset_transform()
    ids, labels = tag['ids'], tag['labels']
    n = min(len(ids), len(xy))
    if not n:
        return None
    disp = tr.transform(xy[:n])
    ok = np.isfinite(disp).all(axis=1)
    if ax is not None:
        b = ax.bbox
        ok &= ((disp[:, 0] >= b.x0 - 1) & (disp[:, 0] <= b.x1 + 1)
               & (disp[:, 1] >= b.y0 - 1) & (disp[:, 1] <= b.y1 + 1))
    keep = np.flatnonzero(ok)
    if not len(keep):
        return None
    pts = [[round(float(x), 1), round(float(y), 1)] for x, y in (px(*disp[i]) for i in keep)]
    return {'type': 'points', 'kind': tag['kind'], 'ids': [ids[i] for i in keep],
            'labels': [labels[i] for i in keep] if labels else None, 'xy': pts}


def _grid(ax, tag, px):
    if tag['type'] == 'grid':
        l, r, b, t = tag['image'].get_extent()
        (x0, y0), (x1, y1) = ax.transData.transform([(l, t), (r, b)])
        # imshow's extent runs from row 0's edge (top, origin='upper') to the
        # last row's; with origin='lower' row 0 is at b.
        if tag['image'].origin == 'lower':
            (x0, y0), (x1, y1) = ax.transData.transform([(l, b), (r, t)])
        rows, cols = (dict(x) if x else None for x in (tag['rows'], tag['cols']))
    else:
        n = len(tag['ids'])
        spec = {'kind': tag['kind'], 'ids': tag['ids'], 'labels': tag['labels']}
        bb = ax.bbox
        if tag['axis'] == 'x':
            x0, x1 = (ax.transData.transform([(-0.5, 0), (n - 0.5, 0)])[:, 0])
            y0, y1 = bb.y1, bb.y0
            rows, cols = None, spec
        else:
            y0, y1 = (ax.transData.transform([(0, -0.5), (0, n - 0.5)])[:, 1])
            x0, x1 = bb.x0, bb.x1
            rows, cols = spec, None
    (a, b_), (c, d) = px(x0, y0), px(x1, y1)
    return {'type': 'grid', 'box': [round(float(v), 1) for v in (a, b_, c, d)],
            'rows': rows, 'cols': cols}


def _axis_box(ax, which, renderer, px):
    axis = {'x': ax.xaxis, 'y': ax.yaxis, 'z': getattr(ax, 'zaxis', None)}[which]
    if axis is None:
        return None
    try:
        b = axis.get_tightbbox(renderer)
    except Exception:
        b = None
    if b is None or not np.isfinite([b.x0, b.y0, b.x1, b.y1]).all():
        b = axis.label.get_window_extent(renderer)
    return _box(b, px)


def _remap(spec, remap):
    """Ids of *spec* (a layer or a grid's rows / cols) through remap[kind]:
    {id drawn: id reported, or (id reported, label)}. Without a label the
    drawn id becomes the label when it differs; given labels stay."""
    m = (remap or {}).get(spec['kind']) if spec else None
    if not m:
        return spec
    old = spec.get('labels')
    ids, labels = [], []
    for k, i in enumerate(spec['ids']):
        v = m.get(i, i)
        nid, lab = v if isinstance(v, tuple) else (v, i if str(v) != i else None)
        ids.append(str(nid))
        labels.append(old[k] if old else (None if lab is None else str(lab)))
    spec['ids'] = ids
    spec['labels'] = labels if any(x is not None for x in labels) else None
    return spec


def collect(fig, bbox, dpi, size, remap=None):
    """The hit map of *fig* saved with ``bbox_inches=bbox`` (inches) at *dpi*
    into a PNG of *size* (w, h); None when nothing is tagged. *remap*:
    {kind: {id drawn: id reported}} (e.g. a sample to its run)."""
    renderer = fig.canvas.get_renderer()
    sx = size[0] / (bbox.width * dpi) if bbox.width else 1.0
    sy = size[1] / (bbox.height * dpi) if bbox.height else 1.0

    def px(x, y):
        return ((x / fig.dpi - bbox.x0) * dpi * sx, (bbox.y1 - y / fig.dpi) * dpi * sy)

    layers, axes = [], []
    for ax in fig.axes:
        for tag in getattr(ax, ATTR, []):
            if tag['type'] in ('grid', 'bands'):
                layers.append(_grid(ax, tag, px))
            elif tag['type'] == 'axis':
                box = _axis_box(ax, tag['axis'], renderer, px)
                if box:
                    axes.append({'box': box, 'table': tag['table'], 'column': tag['column'],
                                 'title': tag['title']})
        for art in ax.get_children():
            for tag in getattr(art, ATTR, []):
                layer = _points(art, ax, tag, px)
                if layer:
                    layers.append(layer)
    if not layers and not axes:
        return None
    for layer in layers:
        if layer['type'] == 'grid':
            _remap(layer['rows'], remap)
            _remap(layer['cols'], remap)
        else:
            _remap(layer, remap)
    return {'version': VERSION, 'width': int(size[0]), 'height': int(size[1]),
            'layers': layers, 'axes': axes}


def tagged(fig):
    return any(getattr(ax, ATTR, None) or any(getattr(a, ATTR, None) for a in ax.get_children())
               for ax in fig.axes)


def save(fig, path, dpi=150, pad=0.1, remap=None):
    """Save *fig* as *path* (cropped like ``bbox_inches='tight'``); returns
    its hit map, or None when nothing in it is tagged."""
    if not tagged(fig):
        fig.savefig(path, bbox_inches='tight', pad_inches=pad, dpi=dpi)
        return None
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox = fig.get_tightbbox(renderer).padded(pad)
    fig.savefig(path, bbox_inches=bbox, dpi=dpi)
    # The saved draw can move nothing (the bbox is fixed), but redraw at the
    # figure's own dpi so 3-D projections and transforms are the saved ones.
    fig.canvas.draw()
    return collect(fig, bbox, dpi, _png_size(path), remap)


def write(hits, path):
    with open(path, 'w') as f:
        json.dump(hits, f, separators=(',', ':'))
