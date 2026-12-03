"""
Write the notes file the app reads from the main raw log, an optional retry log and a fix for a
repeated team name. No API call.

  python research/game_notes/merge_notes.py --inputs IN.jsonl --raw RAW.jsonl [--retry RETRY.jsonl] \
      --out research/game_notes/published/notes_2025.json

- A game's note comes from the main log if `check_notes.verdict` keeps it, else from the retry log if
  that note is kept (the retry log holds one more call for games whose first note was rejected).
- Repeated team name: some notes open with "<A> が <final> で…" where <final> = "<A> a - b <B>", i.e.
  "<A> が <A> a - b <B> で勝ちました". `fix_dup` rewrites that span to "<A> が <B> に a 対 b で" (or, when
  followed by "の", "<A> が <B> との a 対 b の"). Only names and numbers of the input's final score are
  used; the fixed note must still pass `verdict`, otherwise the run stops.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_notes import verdict  # noqa: E402


def fix_dup(text: str, final: str) -> str:
    """Rewrite '<A> が <A> a - b <B> で|の' (A = first team of the final score)."""
    m = re.match(r"^(.+?) (\d+) - (\d+) (.+)$", final)
    if not m:
        return text
    a_name, a, b, b_name = m.groups()
    pat = re.compile(re.escape(a_name) + r" ?が ?" + re.escape(final) + r" ?(で|の)")

    def rep(x: re.Match) -> str:
        if x.group(1) == "で":
            return f"{a_name} が {b_name} に {a} 対 {b} で"
        return f"{a_name} が {b_name} との {a} 対 {b} の"
    return pat.sub(rep, text)


def has_dup(text: str, obj: dict) -> bool:
    return any(re.search(re.escape(t) + r"\s*(が|は|と|の|、)?\s*" + re.escape(t), text) for t in (obj["home"], obj["away"]))


def load(p: Path | None) -> list[dict]:
    if p is None or not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--retry", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    inp = {json.loads(l)["game_pk"]: json.loads(l) for l in a.inputs.read_text().splitlines() if l.strip()}
    main_c, retry_c = Counter(), Counter()
    keep: dict[str, str] = {}
    for r in load(a.raw):
        v = verdict(inp[r["game_pk"]], r)
        main_c[v] += 1
        if v == "ok":
            keep[str(r["game_pk"])] = r["text"].strip()
    for r in load(a.retry):
        v = verdict(inp[r["game_pk"]], r)
        retry_c[v] += 1
        if v == "ok" and str(r["game_pk"]) not in keep:
            keep[str(r["game_pk"])] = r["text"].strip()
    fixed = 0
    for g, t in keep.items():
        obj = inp[int(g)]
        t2 = fix_dup(t, obj["final"])
        if t2 != t:
            if verdict(obj, {"stop_reason": "end_turn", "text": t2}) != "ok":
                sys.exit(f"fixed note fails the check: {g}: {t2[:200]}")
            keep[g] = t2
            fixed += 1
    left = [g for g, t in keep.items() if has_dup(t, inp[int(g)])]
    if left:
        sys.exit(f"repeated team name left in {len(left)} notes, e.g. {left[0]}: {keep[left[0]][:200]}")
    recs = load(a.raw)
    out = {"model": recs[0]["model"] if recs else "", "season": int(a.out.stem.split("_")[-1]),
           "checked": dict(main_c), "retry_checked": dict(retry_c), "dup_name_fixed": fixed,
           "notes": dict(sorted(keep.items(), key=lambda kv: int(kv[0])))}
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=0))
    print(a.out.name, "main", dict(main_c), "retry", dict(retry_c), "fixed", fixed, "notes", len(keep), "of", len(inp))


if __name__ == "__main__":
    main()
