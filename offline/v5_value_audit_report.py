"""Calibration, discrimination and roster-cluster uncertainty for V5 value audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from selfplay.v5_teacher import digest, save_json


EDGES = np.linspace(0, 1, 11)


def weighted_auc(p, wins, losses):
    """Probability a scored win has a higher forecast than a scored loss."""
    order = np.argsort(p)
    p = p[order]
    wins, losses = wins[order], losses[order]
    if wins.sum() == 0 or losses.sum() == 0:
        return np.nan
    start = np.r_[0, np.flatnonzero(p[1:] != p[:-1]) + 1]
    a, b = np.add.reduceat(wins, start), np.add.reduceat(losses, start)
    return float(np.sum(a * (b.cumsum() - 0.5*b)) / (a.sum()*b.sum()))


def analyze(p, y, groups, *, bootstraps=2000, seed=137916):
    """Root-weighted scoring and resampling whole opposing rosters."""
    p, y = np.asarray(p), np.asarray(y)
    if y.ndim != 2 or y.shape[0] != len(p) or len(groups) != len(p) or y.shape[1] % 2:
        raise ValueError('Expected complete even-repeat root outcomes and roster labels')
    if not np.isin(y, (0, 0.5, 1)).all() or not (0 <= p).all() or not (p <= 1).all():
        raise ValueError('Bad probabilities or outcomes')
    labels, idx = np.unique(['|'.join(g) for g in groups], return_inverse=True)
    if len(labels) < 2:
        raise ValueError('Need at least two roster clusters')
    means = y.mean(1)
    n = len(p)
    counts = np.bincount(idx)
    sums = np.bincount(idx, weights=means)
    held_out_rate = (means.sum() - sums[idx]) / (n - counts[idx])
    brier = ((p[:, None] - y)**2).mean(1)
    base = ((held_out_rate[:, None] - y)**2).mean(1)
    half = y.shape[1]//2
    split_error = (p - y[:, :half].mean(1)) * (p - y[:, half:].mean(1))
    bin_id = np.minimum(9, np.searchsorted(EDGES, p, side='right')-1)
    indicators = np.eye(10)[bin_id]
    wins, losses = (y == 1).sum(1), (y == 0).sum(1)

    def stats(w):
        def mean(x):
            return float(np.average(x, weights=w))
        errors = w * (p-means)
        total_bin = w @ indicators
        residual = errors @ indicators
        values = dict(prediction=mean(p), outcome=mean(means), bias=mean(p-means),
                      brier=mean(brier), base_rate_brier=mean(base),
                      brier_gain=mean(base-brier), chance_brier=mean(((0.5-y)**2).mean(1)),
                      ece=float(np.abs(residual).sum()/w.sum()),
                      auc=weighted_auc(p, wins*w, losses*w),
                      squared_latent_error=mean(split_error))
        with np.errstate(invalid='ignore', divide='ignore'):
            bins = np.stack((w @ (indicators*p[:, None]), w @ (indicators*means[:, None]),
                             residual)) / total_bin
        return values, bins

    point, bins = stats(np.ones(n))
    rng = np.random.default_rng(seed)
    sampled_values, sampled_bins = [], []
    for _ in range(bootstraps):
        multiplicities = rng.multinomial(len(labels), np.full(len(labels), 1/len(labels)))
        values, table = stats(multiplicities[idx])
        sampled_values.append(list(values.values()))
        sampled_bins.append(table)
    cis = np.nanpercentile(np.asarray(sampled_values), [2.5, 97.5], axis=0).T
    sampled_bins = np.asarray(sampled_bins)
    report_bins = []
    for b in range(10):
        mask = bin_id == b
        if not mask.any():
            continue
        report_bins.append(dict(lo=float(EDGES[b]), hi=float(EDGES[b+1]), roots=int(mask.sum()),
                                rosters=len(set(idx[mask])), prediction=float(bins[0,b]),
                                outcome=float(bins[1,b]), bias=float(bins[2,b]),
                                outcome_ci95=np.nanpercentile(sampled_bins[:,1,b], [2.5,97.5]).tolist(),
                                bias_ci95=np.nanpercentile(sampled_bins[:,2,b], [2.5,97.5]).tolist()))
    return dict(roots=n, repeats=y.shape[1], rosters=len(labels), ties=int((y==0.5).sum()),
                metrics={k: dict(value=v, ci95=ci.tolist()) for (k,v),ci in zip(point.items(),cis,strict=True)},
                bins=report_bins)


def run(folder):
    data = json.loads((folder/'results.json').read_text())
    frozen = json.loads((folder/'predictions.json').read_text())
    rows = data['rows']
    if data['plan'] != frozen['plan'] or len(rows) != len(frozen['rows']):
        raise ValueError('Prediction artifact changed')
    for row, old in zip(rows, frozen['rows'], strict=True):
        if any(row[key] != val for key, val in old.items() if key not in ('sampled_outcomes','sampled_first')):
            raise ValueError('Forecast changed after rollout')
    if any(None in r['sampled_outcomes'] or None in r['sampled_first'] for r in rows):
        raise ValueError('Incomplete continuation')
    for path, expected in data['plan']['sources'].items():
        if digest(path) != expected:
            raise ValueError(f'Source panel drift: {path}')
    groups = [r['roster'] for r in rows]
    p = np.array([r['probabilities'][r['side']] for r in rows])
    q = np.array([r['probabilities'][1-r['side']] for r in rows])
    y = np.array([r['sampled_outcomes'] for r in rows])
    raw = np.array([r['raw_outcomes'] for r in rows])
    same = np.array([[a == r['raw'] for a in r['sampled_first']] for r in rows])
    if not np.array_equal(y[same], raw[same]):
        raise ValueError('Paired equality failure')
    report = dict(source=digest(folder/'results.json'),
                  identical_first_actions=int(same.sum()), total_repeat_pairs=int(same.size),
                  own=analyze(p,y,groups), opponent=analyze(q,1-y,groups),
                  fixed_raw=analyze(p,raw,groups),
                  complement_mae=float(np.abs(p+q-1).mean()),
                  panel={}, turn={})
    for key,out_key in (('panel','panel'), ('realized_turn','turn')):
        for label in sorted({r[key] for r in rows}):
            mask = np.array([r[key] == label for r in rows])
            if len({tuple(g) for g,m in zip(groups,mask,strict=True) if m}) < 2:
                continue
            report[out_key][label] = analyze(p[mask], y[mask], [g for g,m in zip(groups,mask,strict=True) if m], bootstraps=500)
    _, unique = np.unique([r['obs_sha256'] for r in rows], return_index=True)
    report['unique_own'] = analyze(p[unique], y[unique], [groups[i] for i in unique])
    report['source_plan'] = data['plan']
    save_json(folder/'summary.json', report)
    for name in ('own','opponent','fixed_raw'):
        print(name, json.dumps(report[name]['metrics'], indent=2))
    print('Own bins', json.dumps(report['own']['bins'], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    run(parser.parse_args().folder)
