"""Compare preferred choices across two matched random streams on saved decisions."""

import argparse
import json
from pathlib import Path
import numpy as np


def read(path):
    with path.open() as stream:
        header = json.loads(next(stream))
        rows = {}
        for row in map(json.loads, stream):
            key = row["battle_tag"], row["decision_sequence"]
            if key in rows or row["status"] != "ok" or not row["search"]["top_wire"]:
                raise ValueError(f"Duplicate, failed or unmapped position {key}")
            rows[key] = row
    return header, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("runs/md_decisions.jsonl"))
    args = parser.parse_args()
    baseline, all_rows = read(args.baseline)
    results = {}
    samples = {}
    keys = None
    for n in (4, 6, 8):
        if n == 4:
            streams = [(baseline, all_rows), read(args.directory / "repeatbase.jsonl")]
        else:
            streams = [read(args.directory / f"s{n}_{seed}.jsonl") for seed in (1000, 19102)]
        if keys is None:
            keys = streams[1][1].keys()
        for index, (header, rows) in enumerate(streams):
            if header is not baseline and rows.keys() != keys:
                raise ValueError("Different decision sample")
            expected = (1000, 19102)[index]
            if (header["source"].get("simulation_seed") or header["settings"]["seed"]) != expected:
                raise ValueError("Different random stream")
            if header["checkpoint_sha256"] != baseline["checkpoint_sha256"]:
                raise ValueError("Different checkpoint")
            for k, v in baseline["settings"].items():
                if k != "coverage_only" and header["settings"][k] != (n if k == "seeds" else v):
                    raise ValueError(f"Different setting {k}")
        samples[n] = [rows for _, rows in streams]
        elapsed = []
        changes = 0
        for key in keys:
            a, b = (s[1][key]["search"] for s in streams)
            for s in (a, b):
                if [r["wire"] for r in s["actions"]] != [
                    r["wire"] for r in all_rows[key]["search"]["actions"]
                ]:
                    raise ValueError("Different own candidates")
            changes += a["top_wire"] != b["top_wire"]
            elapsed.extend([a["elapsed_ms"], b["elapsed_ms"]])
        results[n] = dict(
            n=len(keys),
            changed=changes,
            median_p95_max_ms=np.percentile(elapsed, [50, 95, 100]).tolist(),
        )
    # Retrospective stopping rule. With fixed prefixes the first four draws are
    # identical across widths. This estimates sample counts, not live runtimes.
    used = []
    changed = 0
    for key in keys:
        choices = []
        for stream in range(2):
            p4, p6, p8 = [samples[n][stream][key]["search"]["top_wire"] for n in (4, 6, 8)]
            choices.append(p6 if p4 == p6 else p8)
            used.append(6 if p4 == p6 else 8)
        changed += choices[0] != choices[1]
    results["extend_on_disagreement"] = dict(
        n=len(keys), changed=changed, mean_samples=float(np.mean(used)), extended=used.count(8)
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
