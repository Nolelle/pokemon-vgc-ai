"""Check matched schedules, group repeated roster draws and report reply coverage."""

from collections import defaultdict
import json
from statistics import NormalDist
import numpy as np
from offline.v5_ablation import ROOT, base, settings, SEED


def read(path):
    return json.loads(path.read_text())


def paired():
    ref = None
    report = {}
    modes = ("width", "depth", "combined")
    z = NormalDist().inv_cdf(1 - 0.025 / len(modes))
    for name in modes:
        d = ROOT / name
        plan = read(d / "plan.json")
        summary = read(d / "summary.json")
        if (
            plan["seed"] != SEED
            or plan["treatments"][name] != settings(name)
            or summary["plan_sha256"] != base.json_digest(plan)
            or not all(base.digest(p) == h for p, h in plan["sources"].items())
        ):
            raise ValueError("Changed inputs")
        shared = {k: v for k, v in plan.items() if k not in ("challenger", "treatments")}
        if ref is not None and ref != shared:
            raise ValueError("Unmatched inputs")
        ref = shared
        clusters = defaultdict(list)
        previews = []
        for spec, score in zip(plan["schedule"], summary["pair_scores"], strict=True):
            pair = base.load_pair(base.pair_path(d, spec["pair"]), spec, summary["plan_sha256"])
            previews.append(pair["legs"][0]["preview"])
            points = (
                sum(
                    0.5 if w is None else float(w == seat) for seat, w in enumerate(pair["winners"])
                )
                / 2
            )
            if score != points:
                raise ValueError("Score mismatch")
            clusters[spec["opponent"]].append(points)
        if name == "width":
            shared_previews = previews
        elif shared_previews != previews:
            raise ValueError("Mismatched team preview")
        if len(clusters) != 48 or any(len(x) != 2 for x in clusters.values()):
            raise ValueError("Unbalanced panel")
        means = np.array([np.mean(x) for x in clusters.values()])
        margin = float(z * means.std(ddof=1) / np.sqrt(len(means)))
        score = summary["score"]
        assert score == means.mean()
        report[name] = dict(
            score=score,
            adjusted=[score - margin, score + margin],
            wins=summary["wins"],
            losses=summary["losses"],
            draws=summary["draws"],
            challenger=summary["counters"]["selective"],
            fixed_team=summary["ladder_team_scores"],
        )
    return report


def coverage():
    report = {}
    for source in ("rated", "simulated"):
        games = read(ROOT / "replies" / (source + ".json"))["results"]
        result = {}
        for phase, lo, hi in (
            ("all", 1, 1000),
            ("opening", 1, 1),
            ("middle", 2, 5),
            ("late", 6, 1000),
        ):
            slots = [
                slot
                for game in games
                for row in game["rows"]
                if lo <= row.get("turn", 0) <= hi
                for slot in row["slots"]
            ]
            result[phase] = {}
            for kind in ("move", "switch", "joint"):
                selected = [s for s in slots if s["kind"] == kind]
                if any(s["selected"] and not s["legal"] for s in selected):
                    raise ValueError("Illegal coverage")
                result[phase][kind] = dict(
                    n=len(selected),
                    **{
                        key: sum(s[key] for s in selected)
                        for key in ("legal", "fetched", "selected")
                    },
                )
        report[source] = result
    return report


if __name__ == "__main__":
    result = dict(games=paired(), openings=read(ROOT / "openings/summary.json"), replies=coverage())
    base.save_json(ROOT / "report.json", result)
