"""Audit frozen V5 value predictions using paired, terminal policy rollouts."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pikapro
import torch

from offline.arena_v51 import _joint_choices
from offline.v52_continue import _check_fork
from offline.v5_opening_study import CHECKPOINT, LADDER_SHA256, TEAM, request
from offline.v5_scoring import SEEDS
from selfplay.v5_rollouts import readiness, roster
from selfplay.v5_teacher import digest, json_digest, load_pools, save_json
from vgc.rl.context_order import ContextOrder
from vgc.rl.v5_live import load_live_rust_policy


@torch.no_grad()
def replay_roots(model, rows, pool, team):
    roots = []
    for row in rows:
        side = row['side']
        opponent = pool[row['opponent']][0]
        if list(roster(opponent)) != row['roster']:
            raise ValueError('Source roster drift')
        teams = [team, opponent] if side == 0 else [opponent, team]
        root = pikapro.Battle('championsvgc', teams, seed=row['simulator_seed'],
                              players=['p1', 'p2'])
        for choices in [row['preview'], *row['trace']]:
            for seat, wire in enumerate(choices):
                if wire is not None:
                    root.submit(seat, wire)
        if root.over or root.turn != row['realized_turn'] or any(
            root.request_kind(s) != 'move' for s in (0, 1)
        ):
            raise ValueError('Replayed root drift')
        obs = np.stack([request(0, s, root, ContextOrder(), [], np.zeros(2))[0].obs
                        for s in (0, 1)])
        if sha256(obs[side].tobytes()).hexdigest() != row['obs_sha256']:
            raise ValueError('Own public observation changed')
        values = model.values_from_obs(obs).astype(float)
        if not np.isfinite(values).all() or (np.abs(values) > 1).any():
            raise ValueError('Invalid network value')
        roots.append(root)
        row['probabilities'] = ((values + 1) / 2).tolist()
        row['observation_hashes'] = [sha256(x.tobytes()).hexdigest() for x in obs]
    return roots


@torch.no_grad()
def sample_batch(model, rows, roots, indices):
    """Use the exact paired seed streams of the existing fixed-raw branches."""
    branches, streams, history, prior = [], [], {}, {}
    for i, (index, repeat) in enumerate(indices):
        row = rows[index]
        root = roots[index]
        branch = root.fork(seed=row['terminal_simulator_seeds'][repeat])
        if repeat == 0:
            _check_fork(root, branch)
        branches.append(branch)
        streams.append(np.random.default_rng(row['terminal_action_seeds'][repeat]).random((2, 1001, 2)))
        for s in (0, 1):
            history[i, s], prior[i, s] = ContextOrder(), []
    requests = np.zeros((len(branches), 2), dtype=int)
    first_choices = [dict() for _ in branches]
    space = branches[0].space
    for _ in range(1000):
        jobs = []
        for i, battle in enumerate(branches):
            if battle.over:
                continue
            for s in (0, 1):
                if battle.request_kind(s) == 'wait':
                    continue
                key = i, s
                job, prior[key] = request(i, s, battle, history[key], prior[key],
                                          streams[i][s, requests[key]])
                requests[key] += 1
                jobs.append(job)
        if not jobs:
            break
        for ident, side, wire in _joint_choices(model, jobs, space):
            if requests[ident, side] == 1:
                first_choices[ident][side] = wire
            battle = branches[ident]
            if wire not in {str(c) for c in battle.legal_choices(side)}:
                raise ValueError('Illegal sampled action')
            battle.submit(side, wire)
    if not all(b.over for b in branches):
        raise ValueError('Policy continuation did not finish')
    for battle, choices, (index, repeat) in zip(branches, first_choices, indices, strict=True):
        row = rows[index]
        side = row['side']
        if choices[1-side] != row['opponent_replies'][repeat]:
            raise ValueError('Paired opponent sample changed')
        point = 0.5 if battle.winner is None else float(battle.winner == side)
        if choices[side] == row['raw'] and point != row['raw_outcomes'][repeat]:
            raise ValueError('Same actions and paired streams gave different outcomes')
        row['sampled_outcomes'][repeat] = point
        row['sampled_first'][repeat] = choices[side]


def extract_rows(pool):
    sources, rows = {}, []
    seen = set()
    for panel in SEEDS:
        base = Path('runs/v5_scoring') / str(panel)
        path = base / 'results.json'
        result = json.loads(path.read_text())
        plan = result['plan']
        if (plan['seed'] != panel or plan['checkpoint_sha256'] != LADDER_SHA256
                or plan['team_sha256'] != digest(TEAM) or plan['pool_sha256'] != json_digest(pool)):
            raise ValueError('Source panel mismatch')
        for filename in ('plan.json', 'roots.json'):
            sources[str(base / filename)] = digest(base / filename)
        sources[str(path)] = digest(path)
        old = json.loads((base / 'roots.json').read_text())
        if plan != old['plan'] or len(old['rows']) != len(result['rows']):
            raise ValueError('Pre-outcome roots do not match')
        for row, prior in zip(result['rows'], old['rows'], strict=True):
            keys = ('side', 'turn', 'target_turn', 'realized_turn', 'opponent', 'roster',
                    'game_seed', 'simulator_seed', 'preview', 'trace', 'obs_sha256', 'raw')
            reduced = {k: row[k] for k in keys if k in row}
            if any(prior[k] != v for k, v in reduced.items()):
                raise ValueError('Source position drift')
            if row['game_seed'] in seen:
                raise ValueError('Repeated source game seed')
            seen.add(row['game_seed'])
            index = row['candidates'].index(row['raw'])
            points = np.asarray(row['terminal'])[:, index]
            n = plan['repeats']
            if len(points) != n or not np.isin(points, [0, 0.5, 1]).all():
                raise ValueError('Bad paired outcomes')
            reduced.update(panel=panel, raw_outcomes=points.tolist(), sampled_outcomes=[None]*n,
                           sampled_first=[None]*n, **{k: row[k] for k in (
                               'terminal_simulator_seeds', 'terminal_action_seeds', 'opponent_replies')})
            rows.append(reduced)
    return rows, sources


def run(out, panels, batch):
    torch.set_num_threads(1)
    readiness()
    if digest(CHECKPOINT) != LADDER_SHA256:
        raise ValueError('Checkpoint drift')
    model = load_live_rust_policy(CHECKPOINT, device='cpu', auto_expand_dex=False)
    _, pool = load_pools()
    rows, sources = extract_rows(pool)
    rows = [r for r in rows if r['panel'] in panels]
    out.mkdir(parents=True, exist_ok=False)
    plan = dict(checkpoint=LADDER_SHA256, team=digest(TEAM), pool=json_digest(pool),
                source=digest(Path(__file__)), panels=panels, batch=batch, sources=sources)
    save_json(out / 'plan.json', plan)
    start = time.monotonic()
    roots = replay_roots(model, rows, pool, TEAM.read_text().strip())
    save_json(out / 'predictions.json', dict(plan=plan, rows=rows))
    print(f'Replayed {len(rows)} verified pre-outcome observations in {time.monotonic()-start:.1f}s', flush=True)
    indices = [(i, j) for i, r in enumerate(rows) for j in range(len(r['raw_outcomes']))]
    for offset in range(0, len(indices), batch):
        sample_batch(model, rows, roots, indices[offset:offset+batch])
        if offset % (batch*8) == 0 or offset+batch >= len(indices):
            print(f'Completed {min(offset+batch,len(indices))}/{len(indices)} paired repeats', flush=True)
            save_json(out / 'progress.json', dict(plan=plan, rows=rows))
    save_json(out / 'results.json', dict(plan=plan, rows=rows, seconds=time.monotonic()-start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--panels', type=int, nargs='+', choices=SEEDS, default=list(SEEDS))
    parser.add_argument('--batch', type=int, default=64)
    args = parser.parse_args()
    run(args.out, args.panels, args.batch)


if __name__ == '__main__':
    main()
