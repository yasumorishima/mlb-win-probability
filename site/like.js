/* "The same situation in the past": counted games, no model (site/like.json, site_build/like.py). No DOM; tests run it in Node. */
"use strict";
(function (root) {
  const MIN = 400, FEW = 40;                                      // under MIN cases the innings next to it count too, under FEW nothing is shown.
  // 400: of 40, 100, 200, 400, 800 the best log loss on the season left out (site_build/like_min.py)
  const parse = s => new Map((s || "").split(" ").filter(Boolean).map(q => { const [d, n, w] = q.split(":").map(Number); return [d, [n, w]]; }));
  /* q: {i, h (0 top, 1 bottom), o, r (1 + 2 + 4), d (home minus away)}; mine: [{...q, w}] = this very game, taken out again.
   * -> {n, w (home wins), wide} or null */
  function find(T, q, mine = []) {
    const i = Math.min(10, q.i), near = [i - 1, i, i + 1].filter(k => k > 0 && k < 11 && !(q.h && i > 8 && k < 9)); // the bottom of the ninth and of extra innings end the same way
    const sum = is => {
      let n = 0, w = 0;
      for (const k of is) { const c = parse(T.s[`${k}.${q.h}.${q.o}.${q.r}`]).get(q.d); if (c) { n += c[0]; w += c[1]; } }
      for (const a of mine) if (is.includes(Math.min(10, a.i)) && a.h === q.h && a.o === q.o && a.r === q.r && a.d === q.d) { n--; w -= a.w; }
      return { n, w, wide: is.length > 1 };
    };
    const a = sum([i]); if (a.n >= MIN) return a;
    const b = sum(near); return b.n >= FEW ? b : null;
  }
  const code = r => (r[0] ? 1 : 0) + (r[1] ? 2 : 0) + (r[2] ? 4 : 0);
  /* the situation before plate appearance k of a game (k = the number of plate appearances: the end, null) */
  function at(g, k, before) {
    const t = g.tl[k]; if (!t) return null;
    const b = before(g, k); return { i: t.i, h: t.h === "b" ? 1 : 0, o: t.o, r: code(t.r), d: b.home - b.away };
  }
  const usable = m => m.sched === 9;                              // seven-inning games are not in the table
  const api = { MIN, FEW, find, at, code, usable };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.WPLike = api;
})(typeof window !== "undefined" ? window : globalThis);
