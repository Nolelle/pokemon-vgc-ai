"""Join immutable pre/post-refresh campaign logs in their original order."""

import csv
import json
from ladder.v5_calibration_blocks import ROOT, campaign, schedule, runner, verify
from offline.v5_calibration_live import analyze
from offline.v5_calibration_choices import analyze as choices


def main():
    second = ROOT.parent / "v5_calibration/synced/runs/ladder-v5-calibration"
    records = []
    with campaign():
        full = schedule()
        for folder, start, end in ((ROOT, 0, 54), (second, 54, 80)):
            manifest = json.loads((folder / "manifest.json").read_text())
            runner.SCHEDULE = full[start:end]
            if manifest["schedule"] != list(full[start:]):
                raise ValueError("Changed schedule")
            part = runner.previous.read_log(folder / "ladder.jsonl")
            verify(part, folder, folder.parent, manifest)
            records.extend(part)
            if len(part) != (end - start) * runner.BLOCK_SIZE:
                raise ValueError("Incomplete segment")
        runner.SCHEDULE = full
        rows, stats = analyze(records, full)
        stats["segments"] = [270, len(records) - 270]
        stats["choices"] = choices(records)
    (ROOT / "combined.json").write_text(json.dumps(stats, indent=2) + "\n")
    with (ROOT / "combined.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(stats["games"], stats["segments"], stats["gaps"], stats["choices"])


if __name__ == "__main__":
    main()
