"""Stand-ins for the R calls (limpa, MDS) so the Python steps can run end to end."""
import os
import numpy as np
import pandas as pd
from scipy import stats as sst


def fake_limpa(report_path, output_dir, contrast_groups, rscript='Rscript'):
    os.makedirs(output_dir, exist_ok=True)
    out = {'dea': {}}
    if str(report_path).endswith('.parquet'):
        df = pd.read_parquet(report_path)
        df = df[df['Q.Value'] <= 0.01]
        m = np.log(df.groupby(['Protein.Group', 'Run'])['Precursor.Normalised'].sum()).unstack()
        m = m[m.notna().mean(axis=1) > 0.3]
        m = m.apply(lambda r: r.fillna(r.min() - 0.5), axis=1)
        m.to_csv(os.path.join(output_dir, 'quant_for_de.csv'))
        open(os.path.join(output_dir, 'y_protein.rds'), 'w').write('fake')
        for f in ('protein_quant.csv', 'protein_se.csv', 'precursor_impute.csv', 'precursor_se.csv'):
            open(os.path.join(output_dir, f), 'w').write('x')
        out.update(protein_quant=m.T, protein_se=m.T * 0 + 0.1,
                   protein_genes=pd.DataFrame({'NPeptides': 2, 'Genes': [f'G{int(str(p)[-5:])}' for p in m.index]}, index=m.index),
                   peptide_quant=m.T.iloc[:, :5], peptide_se=m.T.iloc[:, :5] * 0)
        return out
    if str(report_path).endswith('.rds'):
        m = pd.read_csv(os.path.join(os.path.dirname(report_path), 'quant_for_de.csv'), index_col=0)
    else:
        m = pd.read_csv(report_path, index_col=0)
    for g in contrast_groups:
        d = g['design'].reindex(m.columns)
        X = np.column_stack([np.ones(len(d)), d.to_numpy(float)])
        cols = ['(Intercept)'] + list(d.columns)
        Y = m.to_numpy(float).T
        b, *_ = np.linalg.lstsq(X, Y, rcond=None)
        res = Y - X @ b
        dof = max(len(d) - X.shape[1], 1)
        s2 = (res ** 2).sum(0) / dof
        xtx = np.linalg.pinv(X.T @ X)
        tab = pd.DataFrame(index=m.index)
        def add(name, coef, se):
            t = coef / se
            p = 2 * sst.t.sf(np.abs(t), dof)
            tab[f'Coef.{name}'] = coef
            tab[f't.{name}'] = t
            tab[f'P.value.{name}'] = p
            tab[f'SE.{name}'] = se
            o = np.argsort(p); q = np.empty_like(p); n = len(p)
            q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
            tab[f'adj.P.Val.{name}'] = np.minimum(q, 1)
        for j, c in enumerate(cols):
            add(c, b[j], np.sqrt(xtx[j, j] * s2))
        cm = g.get('contrasts')
        if cm is not None:
            for cn in cm.columns:
                w = cm[cn].reindex(cols).to_numpy(float)
                add(cn, w @ b, np.sqrt((w @ xtx @ w) * s2))
        out['dea'][g['name']] = tab
    return out


def fake_mds(quant, se, output_csv, top=500, rscript='Rscript'):
    from sklearn.decomposition import PCA
    x = quant.fillna(0)
    c = PCA(2).fit_transform(x - x.mean())
    df = pd.DataFrame({'dim1': c[:, 0], 'dim2': c[:, 1], 'var_explained_1': 0.3,
                       'var_explained_2': 0.2}, index=quant.index)
    df.to_csv(output_csv)
    return df


def fake_rna_limma(expr, conditions, contrasts, mode, padj, workdir, rscript='Rscript'):
    """Ordinary least squares on log2 CPM (voom) or the log values (trend)."""
    x = expr[list(conditions.index)].astype(float)
    if mode == 'voom':
        x = np.log2((x + 0.5).div(x.sum() + 1.0, axis=1) * 1e6)
    conds = sorted(set(conditions))
    X = np.column_stack([(conditions == c).to_numpy(float) for c in conds])
    Y = x.to_numpy(float).T
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    dof = max(len(conditions) - len(conds), 1)
    s2 = ((Y - X @ b) ** 2).sum(0) / dof
    xtx = np.linalg.pinv(X.T @ X)
    out = {}
    for key, w in contrasts.items():
        c = np.array([w.get(k, 0.0) for k in conds])
        est = c @ b
        se = np.sqrt((c @ xtx @ c) * s2) + 1e-12
        t = est / se
        p = 2 * sst.t.sf(np.abs(t), dof)
        o = np.argsort(p); q = np.empty_like(p); n = len(p)
        q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
        out[key] = pd.DataFrame({'log2FC': est, 'AveExpr': x.mean(axis=1).to_numpy(), 't': t,
                                 'P.Value': p, 'adj.P.Val': np.minimum(q, 1)},
                                index=pd.Index(x.index, name='gene'))
    return out


def fake_rna_deseq2(counts, conditions, contrasts, padj='BH', alpha=0.05, n_cpus=None):
    """Stands in for PyDESeq2 (not needed to run the tests): the voom fake."""
    return fake_rna_limma(counts, conditions, contrasts, 'voom', padj, '')


def install(stages):
    stages.run_limpa_pipeline = fake_limpa
    stages.run_limpa_mds = fake_mds
    stages.run_rna_limma = fake_rna_limma
    stages.run_rna_deseq2 = fake_rna_deseq2
