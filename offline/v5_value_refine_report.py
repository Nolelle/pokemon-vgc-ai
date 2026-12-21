"""Compare frozen residual forecasts on independent paired rollouts."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from offline.v5_value_audit_report import analyze
from selfplay.v5_teacher import digest, save_json


def paired_gain(raw, candidate, outcomes, groups, bootstraps=4000, seed=82917):
    """Positive differences mean a smaller candidate Brier error."""
    raw, candidate, outcomes = np.array(raw), np.array(candidate), np.array(outcomes)
    errors = ((raw[...,None]-outcomes)**2-(candidate[...,None]-outcomes)**2)
    gain = errors.reshape(len(errors),-1).mean(1)
    by_roster = defaultdict(list)
    for value, group in zip(gain,groups,strict=True):
        by_roster[tuple(group)].append(value)
    totals = np.array([sum(values) for values in by_roster.values()])
    counts = np.array([len(values) for values in by_roster.values()])
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(counts),np.ones(len(counts))/len(counts),size=bootstraps)
    samples = (weights@totals)/(weights@counts)
    return dict(gain=float(gain.mean()),ci95=np.percentile(samples,[2.5,97.5]).tolist(),
                roots=len(gain),rosters=len(counts),better=int((gain>0).sum()),
                worse=int((gain<0).sum()),tied=int((gain==0).sum()))


def analysis(rows, names, subgroups=True):
    groups = [r['roster'] for r in rows]
    side = np.array([r['side'] for r in rows])
    y = np.asarray([r['sampled_outcomes'] for r in rows])
    outcomes = np.stack([np.where(side[:,None]==0,y,1-y), np.where(side[:,None]==1,y,1-y)],axis=1)
    raw = np.asarray([r['forecasts']['raw'] for r in rows])
    result = {}
    for name in names:
        p = np.asarray([r['forecasts'][name] for r in rows])
        own = p[np.arange(len(rows)),side]
        opp = p[np.arange(len(rows)),1-side]
        summary = dict(
            combined=analyze(p.flatten(),outcomes.reshape(-1,y.shape[-1]),
                             [g for g in groups for _ in (0,1)]),
            own=analyze(own,y,groups),opp=analyze(opp,1-y,groups),
            paired_brier=paired_gain(raw,p,outcomes,groups),
            mean_abs_probability_change=float(np.abs(raw-p).mean()),
            complement_mae=float(np.abs(p.sum(1)-1).mean()))
        if subgroups:
            summary['turn'] = {}
            summary['panel'] = {}
            for key,field in (('turn','realized_turn'),('panel','panel')):
                for label in sorted({r[field] for r in rows}):
                    mask = np.array([r[field]==label for r in rows])
                    keep = [g for g,m in zip(groups,mask,strict=True) if m]
                    summary[key][label] = paired_gain(raw[mask],p[mask],outcomes[mask],keep,bootstraps=2000)
        result[name] = summary
    return result


def run(folder):
    path = folder/'results.json'
    data = json.loads(path.read_text())
    before = json.loads((folder/'predictions.json').read_text())
    head = json.loads((folder/'frozen_head.json').read_text())
    plan = data['plan']
    if plan != before['plan'] or digest(folder/'frozen_head.json')!=plan['head']:
        raise ValueError('Frozen plan or head changed')
    for source,expected in (plan['sources']|data['label_sources']).items():
        if digest(source)!=expected:
            raise ValueError(f'Probe source changed: {source}')
    rows = data['rows']
    if len(rows)!=len(before['rows']):
        raise ValueError('Missing test forecasts')
    for row,old in zip(rows,before['rows'],strict=True):
        if any(row[k]!=v for k,v in old.items()):
            raise ValueError('Test forecast changed')
        if None in row['sampled_outcomes'] or None in row['sampled_first']:
            raise ValueError('Test rollouts incomplete')
    names = list(rows[0]['forecasts'])
    same = sum(a==r['raw'] for r in rows for a in r['sampled_first'])
    repeats = sum(len(r['sampled_outcomes']) for r in rows)
    result = dict(source=digest(path), selected=head['selected'], best_context=head['best_context'],
                  validation_scores=head['validation_scores'], repeats=repeats,
                  same_raw_first=same, all=analysis(rows,names),
                  novel=analysis([r for r in rows if r['novel']],names,subgroups=False))
    save_json(folder/'summary.json',result)
    for section in ('all','novel'):
        print(section)
        for name,report in result[section].items():
            print(name,'Brier',report['combined']['metrics']['brier'], 'Gain',report['paired_brier'],
                  'AUC',report['combined']['metrics']['auc'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    run(parser.parse_args().folder)
