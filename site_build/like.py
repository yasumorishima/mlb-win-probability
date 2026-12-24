"""How often the home team really won from each situation: site/like.json ("the same situation in the past").

    python -m site_build.like <dir with pa_2021.parquet ... pa_2026.parquet (release states-v1)>

Counts only, no model: every plate appearance of the regular seasons 2021-2026 scheduled for nine innings.
Key: inning (10 = extra innings, all with the runner placed on second), half, outs, runners, home minus away.
`s` is one string per (inning, half, outs, runners): "difference:n:home wins" joined by spaces. Tie games have no winner and are left out."""
import json
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "site/like.json"
SEASONS = range(2021, 2027)


def table(src: Path) -> dict:
    cols = ["game_pk", "season", "scheduled_innings", "inning", "half", "outs", "on_1b", "on_2b", "on_3b", "home_score", "away_score", "home_won"]
    d = pd.concat([pd.read_parquet(src / f"pa_{y}.parquet", columns=cols) for y in SEASONS])
    d = d[(d.scheduled_innings == 9) & d.home_won.notna() & (d.outs < 3)]
    rc = d.on_1b.notna().astype(int) + 2 * d.on_2b.notna().astype(int) + 4 * d.on_3b.notna().astype(int)
    k = pd.DataFrame({"i": d.inning.clip(upper=10), "h": (d.half == "bottom").astype(int), "o": d.outs, "r": rc, "d": d.home_score - d.away_score, "w": d.home_won.astype(int)})
    g = k.groupby(["i", "h", "o", "r", "d"]).w.agg(["size", "sum"]).reset_index()
    s = {}
    for (i, h, o, r), q in g.groupby(["i", "h", "o", "r"]):
        s[f"{i}.{h}.{o}.{r}"] = " ".join(f"{int(x.d)}:{int(x.size_)}:{int(x.sum_)}" for x in q.rename(columns={"size": "size_", "sum": "sum_"}).itertuples())
    return {"seasons": [SEASONS[0], SEASONS[-1]], "games": int(d.game_pk.nunique()), "n": len(d), "s": s}


if __name__ == "__main__":
    t = table(Path(sys.argv[1]))
    OUT.write_text(json.dumps(t, separators=(",", ":")) + "\n")
    print(t["games"], "games,", t["n"], "plate appearances,", len(t["s"]), "rows,", OUT.stat().st_size, "bytes")
