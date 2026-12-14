"""Audit same-Trick-Room evidence against Tailwind states on archived development logs."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from offline.evaluate_md_waves import CHAMP, digest
from offline.md_order_probe import labels
from offline.order_diagnosis import ROOT, load
from offline.order_readout import _ROOM
from offline.order_skip_probe import relative_order
from vgc.rl.order_policy import prior_order
from selfplay import v5_rollouts
from vgc.rl.public_history import PublicHistory, _effect


class WindAudit(PublicHistory):
    """Keep separate comparison records for each visible Tailwind combination."""

    def __init__(self):
        super().__init__()
        self.wind = set()
        self.last = {}
        self.by_wind = {}
        self.at_move = {}

    def _observe(self, parts):
        if (
            len(parts) >= 4
            and parts[1] in ("-sidestart", "-sideend")
            and _effect(parts[3]) == "tailwind"
        ):
            side = parts[2].partition(":")[0]
            if parts[1] == "-sidestart":
                self.wind.add(side)
            else:
                self.wind.discard(side)
        super()._observe(parts)

    def _record_action(self, kind, pos, args):
        actor = self._active[pos]
        fresh = actor not in self._turn_moves
        super()._record_action(kind, pos, args)
        if not fresh or actor not in self._turn_moves:
            return
        wind = frozenset(self.wind)
        self.at_move[actor] = wind
        side, priority, epoch = self._turn_moves[actor]
        room = "trickroom" in self._field_conditions
        for other, (other_side, p, e) in self._turn_moves.items():
            if side == other_side or (priority, epoch) != (p, e):
                continue
            own, foe = (actor, other) if side == "p1" else (other, actor)
            key = own, foe, room
            # A field change between these two actions makes the comparison ambiguous.
            self.last[key] = None
            if self.at_move[other] == wind:
                self.last[key] = wind
                self.by_wind[key, wind] = own.order[foe, room]

    def evidence(self, a, b):
        own = self._active.get("p1" + "ab"[a])
        foe = self._active.get("p2" + "ab"[b])
        room = "trickroom" in self._field_conditions
        if own is None or foe is None or (foe, room) not in own.order:
            return None
        key = own, foe, room
        at = self.last[key]
        if at is None:
            return None
        raw = own.order[foe, room]
        if self.by_wind[key, at] != raw:
            raise ValueError("Disagreement with the original public history")
        now = frozenset(self.wind)
        return at == now, int(raw > 0), self.by_wind.get((key, now))


@torch.no_grad()
def audit():
    v5_rollouts.readiness()
    torch.set_num_threads(1)
    model, sha = load(ROOT, "C", 8192)
    probe = json.loads((ROOT / "skip_probe.json").read_text())
    if probe["checkpoint"] != sha:
        raise ValueError("Probe mismatch")
    weights = torch.tensor(probe["same_and_other_room_weights"])
    comparisons = []
    folder = v5_rollouts.ROOT
    meta = json.loads((folder / "rollouts.json").read_text())
    if meta["model"] != digest(CHAMP) or meta["manifest"] != digest(v5_rollouts.MANIFEST):
        raise ValueError("Unexpected development archive")
    groups = defaultdict(Counter)
    games = defaultdict(set)
    paths = []
    for k in range(meta["test"]):
        path = folder / f"test_{k:04}.npz"
        paths.append(digest(path))
        trackers = defaultdict(WindAudit)
        after_turn = set()
        prior_obs = {}
        with np.load(path) as rows:
            lines = rows["lines"]
            ids = rows["game"]
            obs = rows["obs"]
            for i in np.flatnonzero(rows["side"] == 0):
                log = lines[i].splitlines()
                g = int(ids[i])
                history = trackers[g]
                if g in after_turn:
                    for a, b, y in labels(log, 0):
                        evidence = history.evidence(a, b)
                        if evidence is None:
                            continue
                        same, pred, old = evidence
                        subset = "same" if same else "changed"
                        comparisons.append((prior_obs[g], a, b, y, pred, subset))
                        group = groups[subset]
                        games[subset].add((k, g))
                        group["n"] += 1
                        group["correct"] += int(pred == y)
                        if old is not None:
                            group["context_available"] += 1
                            group["context_correct"] += int((old > 0) == y)
                            group["raw_on_context"] += int(pred == y)
                history.observe(log)
                after_turn.discard(g)
                if log and log[-1].startswith("|turn|"):
                    after_turn.add(g)
                    prior_obs[g] = history.encode(obs[i], 0)
    for offset in range(0, len(comparisons), 256):
        chunk = comparisons[offset : offset + 256]
        x = torch.from_numpy(np.stack([r[0] for r in chunk]))
        order = prior_order(x)
        raw = model.order_logits(model.encode_board(x))
        direct = raw + relative_order(order, x[:, _ROOM, None, None].bool()) @ weights
        for i, (_, a, b, y, pred, subset) in enumerate(chunk):
            if order[i, a, b, int(bool(x[i, _ROOM]))] != 2 * pred - 1:
                raise ValueError("Archived pair did not reach the prediction input")
            group = groups[subset]
            for name, logits in (("model", raw), ("direct", direct)):
                probability = float(logits[i, a, b].sigmoid())
                group[name + "_correct"] += int((probability >= 0.5) == y)
                group[name + "_squared_error_sum"] += (probability - y) ** 2
    for group in groups.values():
        for name in ("model", "direct"):
            group[name + "_brier"] = group.pop(name + "_squared_error_sum") / group["n"]
    result = dict(
        games=meta["test"] * meta["batch"],
        archive=paths,
        checkpoint=sha,
        probe=digest(ROOT / "skip_probe.json"),
        source=digest(Path(__file__)),
        groups={k: dict(v, games=len(games[k])) for k, v in groups.items()},
    )
    (ROOT / "wind_audit.json").write_text(json.dumps(result, indent=2))
    print(result["groups"])


if __name__ == "__main__":
    audit()
