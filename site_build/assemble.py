"""
Merge the per-part indexes into site_out/index/<season>.json (games newest
first) and site_out/index/seasons.json; fail when any season lost more than
`--max-failed` games (a feed that cannot be fetched or parsed). Then site_out/scenes.json (scenes.py).

  python -m site_build.assemble --out site_out --seasons 2022 2023 2024 2025 2026
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from site_build import scenes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seasons", type=int, nargs="+", required=True)
    ap.add_argument("--max-failed", type=int, default=20)
    a = ap.parse_args()
    idx = Path(a.out, "index")
    summary, bad = {}, []
    for s in a.seasons:
        built, failed = [], []
        for p in sorted(idx.glob(f"{s}_*.json")):
            d = json.loads(p.read_text())
            built += d["built"]
            failed += d["failed"]
            p.unlink()
        built.sort(key=lambda g: (g["date"], g["pk"]), reverse=True)
        Path(idx, f"{s}.json").write_text(json.dumps(built, ensure_ascii=False, separators=(",", ":")))
        summary[s] = {"games": len(built), "failed": len(failed),
                      "failed_list": [{k: f.get(k) for k in ("pk", "date", "why")} for f in failed]}
        if len(failed) > a.max_failed:
            bad.append(s)
    Path(idx, "seasons.json").write_text(json.dumps({"seasons": sorted(a.seasons, reverse=True),
                                                     "games": {s: v["games"] for s, v in summary.items()}}))
    Path(a.out, "build_report.json").write_text(json.dumps(summary, indent=1))
    for s, v in summary.items():
        print(s, v["games"], "games,", v["failed"], "failed")
    if bad:
        raise SystemExit(f"too many failed games in {bad}")
    print(len(scenes.build(Path(a.out))), "scenes")


if __name__ == "__main__":
    main()
