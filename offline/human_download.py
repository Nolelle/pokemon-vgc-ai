"""Fetch public replays newer than the saved ones that show at least one possible person.

Uses the normal downloader with a neutral client name and its own folder, so the older, already
counted collection does not change. Ratings are judged later, side by side.
"""

from __future__ import annotations

import json
import sys

from offline.human_accounts import OUT, REPLAYS
from tools import download_replays as dl

NEW = OUT / "replays"


def main():
    accounts = json.loads((OUT / "accounts.json").read_text())
    aside = {k for k, a in accounts.items() if a["why"]}
    dl.USER_AGENT = "replay-research/0.1"
    keep, saved = dl.should_download, {p.stem for p in REPLAYS.glob("*.json")}

    def wanted(entry, floor, existing, excluded):
        names = {dl.player_id(n) for n in entry.get("players") or ()}
        if names and all(n in aside or "bot" in n for n in names):
            return False
        return keep(entry, floor, existing | saved, excluded)

    dl.should_download = wanted
    sys.argv = ["", "--out", str(NEW), "--min-rating", "1300", *sys.argv[1:]]
    return dl.main()


if __name__ == "__main__":
    raise SystemExit(main())
