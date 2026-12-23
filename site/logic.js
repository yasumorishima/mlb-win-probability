/* What the look-back says about a game, computed from the per-game JSON (no DOM; tests/test_site_front.py runs it in Node).
 * g.wp[k] is the home team's win probability before plate appearance k; the last entry is the result. */
"use strict";
(function (root) {
  const other = s => (s === "home" ? "away" : "home");
  const wpOf = (g, side, i) => (side === "home" ? g.wp[i] : 1 - g.wp[i]);
  const winner = g => (g.meta.hs > g.meta.as ? "home" : g.meta.as > g.meta.hs ? "away" : null);
  // the swing of plate appearance k, told from the side it helped
  function swing(g, k) {
    if (k < 0 || k + 1 >= g.wp.length) return null;
    const side = g.wp[k + 1] >= g.wp[k] ? "home" : "away";
    return { k, side, from: wpOf(g, side, k), to: wpOf(g, side, k + 1), size: Math.abs(g.wp[k + 1] - g.wp[k]) };
  }
  // the n plate appearances that moved the win probability most, in the order they happened
  function scenes(g, n = 3) {
    return g.tl.map((_, k) => swing(g, k)).filter(s => s && s.size > 0)
      .sort((a, b) => b.size - a.size || a.k - b.k).slice(0, n).sort((a, b) => a.k - b.k);
  }
  // the winner's lowest point before the result
  function story(g) {
    const w = winner(g), top = scenes(g, 1)[0] || null;
    if (!w) return { winner: null, top, low: null };
    let k = 0;
    for (let i = 1; i < g.tl.length; i++) if (wpOf(g, w, i) < wpOf(g, w, k)) k = i;
    return { winner: w, top, low: { k, p: wpOf(g, w, k) } };
  }
  // whole percent; a game that is not over is never shown as 0% or 100%
  function pct(p, final = false) {
    const v = Math.round(100 * p);
    return final ? v : Math.min(99, Math.max(1, v));
  }
  const scoreBefore = (g, k) => (k ? { home: g.tl[k - 1].hs, away: g.tl[k - 1].as } : { home: 0, away: 0 });
  function runs(g, k) { const b = scoreBefore(g, k), t = g.tl[k]; return { home: t.hs - b.home, away: t.as - b.away }; }
  // first plate appearance of every half inning
  function halves(g) {
    const out = [];
    g.tl.forEach((t, k) => { const p = out[out.length - 1]; if (!p || p.i !== t.i || p.h !== t.h) out.push({ i: t.i, h: t.h, k }); });
    return out;
  }
  // the pitcher who finished the plate appearance: the last pitching change in it wins over the one it started with
  function pitcher(t, started) {
    let now = started, was = null;
    for (const d of t.dec || []) {
      const m = d.t === "pitch_change" && /^Pitching Change: (.+?) replaces (.+?)(?:,|\.$|$)/.exec(d.x);
      if (m) { was = was || started || m[2]; now = m[1]; }
    }
    return { now, was };
  }
  function bestOption(rows, sign) { // the option that helps its own side most; null when doing nothing is best
    let b = null;
    for (const o of rows) if (o.k !== "none" && sign * o.d > 0 && (!b || sign * o.d > sign * b.d)) b = o;
    return b;
  }
  // the plays worth watching: every run, and every swing of `min` or more
  const moments = (g, min = 0.1) => { const top = new Set(scenes(g).map(s => s.k)); return g.tl.map((_, k) => k).filter(k => { const r = runs(g, k); return top.has(k) || r.home + r.away > 0 || swing(g, k).size >= min; }); };
  const api = { moments, other, wpOf, winner, swing, scenes, story, pct, scoreBefore, runs, halves, pitcher, bestOption };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.WPLogic = api;
})(typeof window !== "undefined" ? window : globalThis);
