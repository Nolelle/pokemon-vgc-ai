"""Fit and independently evaluate a frozen-context V5 value correction."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from offline.v5_opening_study import CHECKPOINT, LADDER_SHA256, TEAM, request
from offline.v5_probe import OUT as PROBE, SEEDS
from offline.v5_value_audit import replay_roots, sample_batch
from selfplay.v5_rollouts import readiness
from selfplay.v5_teacher import digest, json_digest, load_pools, save_json
from vgc.rl.context_order import ContextOrder
from vgc.rl.v5_live import load_live_rust_policy

TRAIN = Path('runs/v5_value_audit/full/results.json')
CANDIDATES = {'raw': None, 'scalar': None, **{f'context_{p:g}': p for p in (0.01, 0.03, 0.1, 0.3, 1, 3, 10)}}


def array(x):
    return torch.as_tensor(x, dtype=torch.float64)


def features(context, logit, name):
    """Use only own frozen board context and base value logit."""
    if name == 'scalar':
        return logit[..., None]
    normed = F.layer_norm(context, (context.shape[-1],))
    return torch.cat([logit[..., None], normed], dim=-1)


def fit_head(context, logits, targets, name):
    if name == 'raw':
        return {'name': name}
    x = features(array(context), array(logits), name)
    logits, targets = array(logits), array(targets)
    mean = x.mean(0)
    sd = x.std(0, unbiased=False).clamp_min(1e-6)
    design = (x - mean) / sd
    coef = torch.zeros(x.shape[-1]+1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([coef], max_iter=100, tolerance_grad=1e-9,
                           line_search_fn='strong_wolfe')
    penalty = CANDIDATES[name]

    def closure():
        opt.zero_grad()
        z = logits + coef[0] + design @ coef[1:]
        # Slight shrinkage of the global correction keeps estimates bounded.
        reg = 0.001 * coef[:2].square().sum()
        if penalty is not None:
            reg += penalty * coef[2:].square().sum()
        loss = F.binary_cross_entropy_with_logits(z, targets) + 0.5 * reg
        loss.backward()
        return loss

    opt.step(closure)
    return dict(name=name, mean=mean.tolist(), sd=sd.tolist(), coef=coef.detach().tolist())


def corrected_logits(context, logits, head):
    """Apply frozen correction to the single-seat value logit in search inference."""
    if head['name'] == 'raw':
        return logits
    x = features(context, logits, head['name'])
    mean, sd, coef = [torch.as_tensor(head[k], dtype=x.dtype, device=x.device)
                      for k in ('mean', 'sd', 'coef')]
    return logits + coef[0] + ((x-mean)/sd) @ coef[1:]


@torch.no_grad()
def predict(context, logits, head):
    return corrected_logits(array(context), array(logits), head).sigmoid().numpy()


def folds(groups, count=8):
    labels = sorted(set(groups))
    rng = np.random.default_rng(662201)
    shuffled = rng.permutation(len(labels))
    by_roster = {labels[i]: j % count for j,i in enumerate(shuffled)}
    return np.array([by_roster[g] for g in groups])


def fit_select(context, logit, targets, groups):
    assignments = folds(groups)
    scores = {}
    predictions = {}
    for name in CANDIDATES:
        p = np.full(len(targets), np.nan)
        for k in sorted(set(assignments)):
            train = assignments != k
            head = fit_head(context[train], logit[train], targets[train], name)
            p[~train] = predict(context[~train], logit[~train], head)
        if not np.isfinite(p).all():
            raise ValueError('Incomplete grouped validation forecasts')
        predictions[name] = p
        scores[name] = float(((p-targets)**2).mean())
    selected = min(scores, key=scores.get)
    best_context = min((n for n in scores if n.startswith('context_')), key=scores.get)
    names = list(dict.fromkeys([selected, best_context, 'scalar']))
    heads = {n: fit_head(context, logit, targets, n) for n in names}
    return selected, best_context, scores, predictions, heads, assignments


@torch.no_grad()
def encode_roots(model, rows, roots):
    contexts, logits = [], []
    for start in range(0, len(roots), 32):
        obs = []
        for row, root in zip(rows[start:start+32], roots[start:start+32], strict=True):
            for s in (0, 1):
                own = request(0, s, root, ContextOrder(), [], np.zeros(2))[0].obs
                if sha256(own.tobytes()).hexdigest() != row['observation_hashes'][s]:
                    raise ValueError('Projection changed during feature collection')
                obs.append(own)
        enc = model.encode_board(torch.from_numpy(np.stack(obs)))
        value, logit = model.value_from_context(enc.context)
        expected = np.array([r['probabilities'] for r in rows[start:start+32]])
        np.testing.assert_allclose((value.cpu().numpy().reshape(-1,2)+1)/2, expected, atol=1e-6)
        contexts.append(enc.context.cpu().numpy())
        logits.append(logit.cpu().numpy())
    return np.concatenate(contexts), np.concatenate(logits)


def unique_roots(rows, other_hashes=()):
    """Exclude entire game positions if either seat's observation repeats."""
    seen = set(other_hashes)
    keep = []
    for row in rows:
        current = set(row['observation_hashes'])
        use = not bool(current & seen)
        keep.append(use)
        seen.update(current)
    return np.array(keep, dtype=bool)


def training_labels(rows):
    out = []
    for row in rows:
        p = np.mean(row['sampled_outcomes'])
        out.extend([p,1-p] if row['side']==0 else [1-p,p])
    return np.array(out)


def train(model, pool, team, folder):
    data = json.loads(TRAIN.read_text())
    plan = data['plan']
    if plan['checkpoint'] != LADDER_SHA256 or plan['team'] != digest(TEAM) or plan['pool'] != json_digest(pool):
        raise ValueError('Training audit input mismatch')
    rows = data['rows']
    frozen = [{k: row[k] for k in ('probabilities','observation_hashes')} for row in rows]
    roots = replay_roots(model, rows, pool, team)
    for row, expected in zip(rows, frozen, strict=True):
        if row['observation_hashes'] != expected['observation_hashes']:
            raise ValueError('Training observation drift')
        np.testing.assert_allclose(row['probabilities'],expected['probabilities'],atol=1e-7)
    ctx, logit = encode_roots(model, rows, roots)
    mask = np.repeat(unique_roots(rows), 2)
    groups = [tuple(row['roster']) for row in rows for _ in (0,1)]
    labels = training_labels(rows)[mask]
    selected,best_context,scores,preds,heads,assign = fit_select(
        ctx[mask], logit[mask], labels, [g for g,m in zip(groups,mask,strict=True) if m])
    obj = dict(source=digest(TRAIN), checkpoint=LADDER_SHA256, selected=selected,
               best_context=best_context, validation_scores=scores, heads=heads,
               training_roots=int(mask.sum())//2, validation_folds=assign.tolist(),
               validation_forecasts={k: v.tolist() for k,v in preds.items()},
               training_indices=np.flatnonzero(mask).tolist(), targets=labels.tolist())
    save_json(folder/'frozen_head.json',obj)
    print('Frozen grouped validation',scores,'selected',selected,flush=True)
    return obj, rows


def test_roots(pool):
    rows, sources = [], {}
    for panel in SEEDS:
        folder = PROBE / str(panel)
        path = folder / 'roots.json'
        old = json.loads(path.read_text())
        plan = old['plan']
        if (plan != json.loads((folder/'plan.json').read_text()) or plan['seed'] != panel
                or plan['checkpoint_sha256'] != LADDER_SHA256 or plan['team_sha256'] != digest(TEAM)
                or plan['pool_sha256'] != json_digest(pool) or plan['repeats'] != 12):
            raise ValueError('Probe panel mismatch')
        sources[str(path)] = digest(path)
        sources[str(folder/'plan.json')] = digest(folder/'plan.json')
        for row in old['rows']:
            keys = ('side','target_turn','realized_turn','opponent','roster','game_seed',
                    'simulator_seed','preview','trace','obs_sha256','raw')
            rows.append(dict(panel=panel, **{k: row[k] for k in keys}))
    return rows,sources


def attach_paired_labels(rows):
    """Only call after all value-head predictions are frozen to disk."""
    sources = {}
    offset = 0
    for panel in SEEDS:
        path = PROBE / str(panel) / 'results.json'
        data = json.loads(path.read_text())
        sources[str(path)] = digest(path)
        plan = data['plan']
        for i, row in enumerate(data['rows']):
            target = rows[offset+i]
            if target['panel'] != panel or any(row[k] != target[k] for k in ('game_seed','obs_sha256','raw','side')):
                raise ValueError('Test label and root mismatch')
            outcomes = np.asarray(row['terminal'])[:, row['candidates'].index(row['raw'])]
            if len(outcomes) != plan['repeats'] or not np.isin(outcomes,[0,0.5,1]).all():
                raise ValueError('Test continuation labels malformed')
            target.update(raw_outcomes=outcomes.tolist(),sampled_outcomes=[None]*len(outcomes),
                          sampled_first=[None]*len(outcomes), **{k: row[k] for k in (
                              'terminal_simulator_seeds','terminal_action_seeds','opponent_replies')})
        offset += len(data['rows'])
    if offset != len(rows):
        raise ValueError('Test labels incomplete')
    return sources


def run(out, batch):
    torch.set_num_threads(1)
    readiness()
    if digest(CHECKPOINT) != LADDER_SHA256:
        raise ValueError('Checkpoint drift')
    model = load_live_rust_policy(CHECKPOINT, device='cpu', auto_expand_dex=False)
    _,pool = load_pools()
    team = TEAM.read_text().strip()
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    trained,training = train(model,pool,team,out)
    rows,sources = test_roots(pool)
    train_seeds = {r['game_seed'] for r in training}
    test_seeds = {r['game_seed'] for r in rows}
    if train_seeds & test_seeds or len(test_seeds) != len(rows):
        raise ValueError('Probe games overlap training games')
    roots = replay_roots(model,rows,pool,team)
    ctx,logit = encode_roots(model,rows,roots)
    heads = {'raw': {'name':'raw'}, **trained['heads']}
    forecasts = {name: predict(ctx,logit,head).reshape(-1,2) for name,head in heads.items()}
    unique = unique_roots(rows, (h for row in training for h in row['observation_hashes']))
    for i,row in enumerate(rows):
        row['novel'] = bool(unique[i])
        row['forecasts'] = {name: p[i].tolist() for name,p in forecasts.items()}
        np.testing.assert_allclose(row['forecasts']['raw'],row['probabilities'],atol=1e-6)
    plan = dict(source=digest(Path(__file__)), training=digest(TRAIN), head=digest(out/'frozen_head.json'),
                checkpoint=LADDER_SHA256, team=digest(TEAM), pool=json_digest(pool), sources=sources,
                batch=batch, selection=trained['selected'], best_context=trained['best_context'])
    save_json(out/'predictions.json',dict(plan=plan,rows=rows))
    print(f'Frozen test forecasts: {len(rows)} games, {unique.sum()} novel observation pairs',flush=True)
    # Only now read terminal labels from the existing search artifacts to verify the paired simulation.
    label_sources = attach_paired_labels(rows)
    indices = [(i,j) for i,row in enumerate(rows) for j in range(len(row['raw_outcomes']))]
    for start_index in range(0,len(indices),batch):
        sample_batch(model,rows,roots,indices[start_index:start_index+batch])
        if start_index % (8*batch)==0 or start_index+batch>=len(indices):
            print('Completed',min(len(indices),start_index+batch),'of',len(indices),flush=True)
            save_json(out/'progress.json',dict(plan=plan,rows=rows))
    save_json(out/'results.json',dict(plan=plan,label_sources=label_sources,rows=rows,seconds=time.monotonic()-start))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--batch',type=int,default=64)
    args = parser.parse_args()
    run(args.out,args.batch)
