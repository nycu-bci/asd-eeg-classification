"""Reaggregate saved EEGMiner trial predictions and repeat integration tests."""
import argparse
import csv
import itertools
import json
import statistics
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import f, t

# User configuration. Relative paths are resolved from the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANOVA_INPUT = PROJECT_ROOT / 'integration_input' / 'task_integration_anova_input.json'
POOLING_ROOT = PROJECT_ROOT / 'output'
OUTPUT_DIR = PROJECT_ROOT / 'integration_results'

NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def read_sheet(book, number):
    with zipfile.ZipFile(book) as archive:
        rows = ET.fromstring(archive.read(f'xl/worksheets/sheet{number}.xml')).findall('.//m:row', NS)
        values = [[''.join(cell.itertext()) for cell in row] for row in rows]
    return [dict(zip(values[0], row)) for row in values[1:]]


def metrics(labels, predictions):
    tp = sum(y == p == 1 for y, p in zip(labels, predictions))
    tn = sum(y == p == 0 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    return 50 * (tp / (tp + fn) + tn / (tn + fp)), 100 * 5 * tp / (5 * tp + 4 * fn + fp)


def rm(x):
    n, k = x.shape
    ss = n * np.sum((x.mean(0) - x.mean()) ** 2)
    error = np.sum((x - x.mean(0) - x.mean(1)[:, None] + x.mean()) ** 2)
    stat = (ss / (k - 1)) / (error / ((n - 1) * (k - 1)))
    center = np.eye(k) - np.ones((k, k)) / k
    cov = center @ np.cov(x, rowvar=False) @ center
    epsilon = np.trace(cov) ** 2 / ((k - 1) * np.trace(cov @ cov))
    df1, df2 = k - 1, (k - 1) * (n - 1)
    return dict(F=float(stat), df1=df1, df2=df2, p=float(f.sf(stat, df1, df2)),
                df1_gg=float(df1 * epsilon), df2_gg=float(df2 * epsilon),
                p_gg=float(f.sf(stat, df1 * epsilon, df2 * epsilon)))


def paired(a, b, label):
    d = a - b
    sd = d.std(ddof=1)
    stat = d.mean() / (sd / np.sqrt(len(d))) if sd > 1e-12 else (np.inf if abs(d.mean()) > 1e-12 else 0)
    return dict(comparison=label, difference=float(d.mean()), t=float(stat), p=float(2*t.sf(abs(stat), len(d)-1)))


def holm(rows):
    running = 0
    for i, row in enumerate(sorted(rows, key=lambda row: row['p'])):
        running = max(running, min(1, (len(rows)-i)*row['p']))
        row['p_holm'] = running
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--anova-input', type=Path, default=ANOVA_INPUT)
    parser.add_argument('--pooling-root', type=Path, default=POOLING_ROOT,
                        help='Parent of the balanced and imbalanced multi-task run folders.')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    source = json.loads(args.anova_input.read_text(encoding='utf-8'))
    configs = source['metadata']['task_compositions']
    conditions = ['imbalanced', 'balanced']
    seeds = source['metadata']['seeds']
    strategies = ['decision_fusion', 'data_pooling']
    long = source['long_data']
    lookup = {(r['sampling_condition'], r['task_composition'], r['strategy'], r['seed']): r for r in long}
    audit = []
    for condition in conditions:
        run_directory = args.pooling_root / f'multi_task_sliding_1_0p2_{condition}'
        files = sorted(run_directory.rglob('EEGMiner_test_predictions.xlsx'))
        expected = len(configs) * len(seeds)
        if len(files) != expected:
            raise ValueError(f'Expected {expected} prediction workbooks under {run_directory}, found {len(files)}')
        seen = set()
        for file in files:
            cfg = json.loads((file.parents[2] / 'config/pipeline_config.json').read_text(encoding='utf-8'))
            comp, seed = cfg['task']['task_group'], cfg['training']['seed']
            if (comp, seed) in seen:
                raise ValueError(f'Duplicate composition and seed in {run_directory}: {comp}, {seed}')
            seen.add((comp, seed))
            row = lookup[condition, comp, 'data_pooling', seed]
            groups = defaultdict(lambda: defaultdict(list))
            for trial in read_sheet(file, 2):
                groups[trial['subject_id']][trial['task_name']].append(float(trial['MeanASDProbability']))
            labels, old, new = [], [], []
            for subject in read_sheet(file, 3):
                sid = subject['subject_id']; task = groups[sid]
                assert set(task) == set(configs[comp])
                trial_mean = statistics.mean(p for v in task.values() for p in v)
                assert abs(trial_mean - float(subject['MeanASDProbability'])) < 1e-10
                probability = statistics.mean(statistics.mean(v) for v in task.values())
                labels.append(int(subject['true_label'])); old.append(int(subject['predicted_label'])); new.append(int(probability > 0.5))
                audit.append(dict(sampling=condition, composition=comp, seed=seed, subject=sid, old_probability=trial_mean, new_probability=probability, old_label=old[-1], new_label=new[-1], true_label=labels[-1], source=str(file)))
            assert len(labels)==34
            old_metrics = metrics(labels, old)
            assert np.allclose(old_metrics, [row['result_ba'], row['result_f2']], atol=1e-9)
            for name, value in zip(['ba','f2'], metrics(labels,new)):
                row[f'result_{name}'] = value
                row[f'delta_{name}'] = value-row[f'reference_{name}']
    def values(c, comp, strategy, metric, field='result'):
        return np.array([lookup[c,comp,strategy,seed][f'{field}_{metric}'] for seed in seeds])
    anova, comparisons, summary = [], [], []
    for metric in ['ba','f2']:
        for c in conditions:
            y = np.array([[values(c,comp,s,metric) for s in strategies] for comp in configs]).transpose(2,0,1)
            for effect, matrix in [('composition',y.mean(2)),('strategy',y.mean(1)),('interaction',y[:,:,1]-y[:,:,0])]:
                anova.append(dict(sampling=c, metric=metric, effect=effect, **rm(matrix if matrix.ndim==2 else matrix[:,None])))
            for j,s in enumerate(strategies):
                comparisons.extend(dict(sampling=c,metric=metric,family='composition',fixed=s,**r) for r in holm([paired(y[:,a,j],y[:,b,j],f'{list(configs)[a]} - {list(configs)[b]}') for a,b in itertools.combinations(range(len(configs)),2)]))
            comparisons.extend(dict(sampling=c,metric=metric,family='strategy',fixed='composition',**r) for r in holm([paired(y[:,i,1],y[:,i,0],comp) for i,comp in enumerate(configs)]))
            comparisons.extend(dict(sampling=c,metric=metric,family='posthoc_reference',fixed='',**r) for r in holm([paired(values(c,comp,s,metric),values(c,comp,s,metric,'reference'),f'{comp} | {s}') for comp in configs for s in strategies]))
            for comp in configs:
                for s in strategies:
                    v=values(c,comp,s,metric); ref=values(c,comp,s,metric,'reference'); summary.append(dict(sampling=c,composition=comp,strategy=s,metric=metric,mean=float(v.mean()),sd=float(v.std(ddof=1)),reference=float(ref.mean()),delta=float((v-ref).mean())))
        cells=[(comp,s) for comp in configs if comp!='fix_both_tasks' for s in strategies]
        i,b=[np.array([values(c,comp,s,metric) for comp,s in cells]).T for c in conditions]
        for effect,matrix in [('composition_strategy',(i+b)/2),('sampling',np.stack([i.mean(1),b.mean(1)],axis=1)),('interaction',b-i)]:
            anova.append(dict(sampling='both',metric=metric,effect=effect,**rm(matrix)))
        comparisons.extend(dict(sampling='both',metric=metric,family='sampling',fixed='',**r) for r in holm([paired(b[:,j],i[:,j],f'{comp} | {s}') for j,(comp,s) in enumerate(cells)]))
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for filename, rows in [('subject_audit',audit),('seed_results',long),('summary',summary),('anova',anova),('paired_comparisons',comparisons)]:
        with (args.output_dir/f'{filename}.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print('Changed labels:',sum(r['old_label']!=r['new_label'] for r in audit))
    for r in anova: print(r)
    for r in comparisons:
        if r['p_holm']<.05: print(r)


if __name__=='__main__':
    main()
