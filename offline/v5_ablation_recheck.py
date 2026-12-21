"""Repeat the same depth panels with only one worker each to reduce deadline contention."""

import argparse
import sys
from unittest.mock import patch
from offline import v5_ablation as trial


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("depth", "combined"))
    a = p.parse_args()
    root = trial.ROOT / "recheck"
    with patch.object(trial, "ROOT", root):
        for flags in (["--shard", "0"], ["--shard", "1"], ["--verify"]):
            with patch.object(sys, "argv", [__file__, a.mode, *flags]):
                trial.main()
    new = root / a.mode
    if (new / "plan.json").read_bytes() != (trial.ROOT / a.mode / "plan.json").read_bytes():
        raise ValueError("Unmatched repetition")


if __name__ == "__main__":
    main()
