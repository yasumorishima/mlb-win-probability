/* A game as the MLB Stats API gives it (feed/live) -> the plate appearances the 3D view plays (play.js).
 * Read by the visitor's browser when a game is opened; no DOM (tests/site_feed_check.js). */
"use strict";
var Feed = (() => {
  const URL = pk => `https://statsapi.mlb.com/api/v1.1/game/${pk}/feed/live`;
  const BASE = { "1B": 1, "2B": 2, "3B": 3, score: 4 }, TRACK = ["x0", "z0", "vX0", "vY0", "vZ0", "aX", "aY", "aZ"];
  const PARK = [330, 375, 402, 375, 330];                                    // a usual ballpark, for the few without measures
  const r2 = v => Math.round(v * 100) / 100;
  // where a ball was fielded when the place is missing: about where that fielder stands
  const NEAR = { 1: [125, 174], 2: [125, 200], 3: [149, 161], 4: [140, 141], 5: [101, 161], 6: [110, 140], 7: [71, 98], 8: [125, 74], 9: [179, 98] };

  function field(feed) {
    const i = (feed.gameData.venue || {}).fieldInfo || {}, l = i.leftLine || PARK[0], c = i.center || PARK[2], r = i.rightLine || PARK[4];
    return [l, i.leftCenter || i.left || Math.round((l + c) / 2 + 8), c, i.rightCenter || i.right || Math.round((r + c) / 2 + 8), r];
  }
  /* Runners at the last event of the plate appearance: [id, base before (0 = batter), base after (4 = scored, 0 = out), base of the out].
   * on: who is on which base (id -> base), carried from play to play; the feed does not list runners who stay when an inning ends. */
  function runners(p, on) {
    const ev = p.playEvents || [], last = ev.length ? ev[ev.length - 1].index : 0, out = new Map();
    // steals, wild pitches, pinch runners ... before the last event, in their order
    const early = (p.runners || []).filter(r => r.details.playIndex < last).map(r => [r.details.playIndex, () => {
      const id = r.details.runner.id, m = r.movement;
      if (m.isOut || m.end === "score") on.delete(id); else if (BASE[m.end]) on.set(id, BASE[m.end]);
    }]);
    for (const e of ev) if (e.isSubstitution && e.position && e.position.abbreviation === "PR" && e.replacedPlayer)
      early.push([e.index - 0.5, () => { const b = on.get(e.replacedPlayer.id); if (b) { on.delete(e.replacedPlayer.id); on.set(e.player.id, b); } }]);
    early.sort((a, b) => a[0] - b[0]).forEach(e => e[1]());
    for (const r of p.runners || []) {
      if (r.details.playIndex !== last) continue;
      const id = r.details.runner.id, m = r.movement;
      if (!out.has(id)) out.set(id, [id, BASE[m.originBase] || 0, 0, 0]);
      const e = out.get(id);
      if (m.isOut) { e[2] = 0; e[3] = BASE[m.outBase] || 0; } else e[2] = BASE[m.end] || e[1];
    }
    for (const [k, b] of [["postOnFirst", 1], ["postOnSecond", 2], ["postOnThird", 3]]) { const q = p.matchup[k]; if (q && !out.has(q.id)) out.set(q.id, [q.id, b, b, 0]); }
    const held = new Set([...out.values()].map(e => e[1]));
    for (const [id, b] of on) if (!out.has(id) && !held.has(b)) out.set(id, [id, b, b, 0]);
    on.clear(); for (const e of out.values()) if (e[2] > 0 && e[2] < 4) on.set(e[0], e[2]);
    return [...out.values()].sort((a, b) => b[1] - a[1]);
  }
  function pitch(e, before) {
    const d = e.pitchData || {}, c = d.coordinates || {}, t = (e.details.type || {}).code || "UN";
    if (TRACK.some(k => c[k] == null) || !d.startSpeed || !(c.vY0 < -40)) return null;    // not tracked
    return [t, d.startSpeed, ...TRACK.map(k => r2(c[k])), r2(d.strikeZoneTop || 3.4), r2(d.strikeZoneBottom || 1.6), Math.round(10 * (d.extension || 6.2)) / 10, (e.details.call || {}).code || e.details.code || "B", ...before];
  }
  function hit(e) {
    const h = e.hitData; if (!h) return null;
    const l = String(h.location || "")[0], at = l >= "1" && l <= "9" ? Number(l) : 0, c = h.coordinates || {}, xy = c.coordX != null && c.coordY != null ? [c.coordX, c.coordY] : NEAR[at];
    if (!xy) return null;
    return [h.launchSpeed ?? null, h.launchAngle ?? null, h.totalDistance ?? null, xy[0], xy[1], h.trajectory || "line_drive", at || nearest(xy)];
  }
  const nearest = ([x, y]) => Number(Object.keys(NEAR).sort((a, b) => Math.hypot(NEAR[a][0] - x, NEAR[a][1] - y) - Math.hypot(NEAR[b][0] - x, NEAR[b][1] - y))[0]);

  /* {f: fence, p: plays by atBatIndex, n: names by id}. A pitch without a track is left out and counted in `lost`. */
  function read(feed) {
    const p = [], n = {}; let score = [0, 0], half = ""; const on = new Map();
    for (const q of Object.values(feed.gameData.players || {})) n[q.id] = q.fullName;
    for (const a of feed.liveData.plays.allPlays) {
      if (!a.about.isComplete) continue;
      const ps = [], ev = a.playEvents || []; let h = null, count = [0, 0], lost = 0;
      for (const e of ev) {
        if (e.isPitch) { const q = pitch(e, count); if (q) ps.push(q); else lost++; if (e.details.isInPlay) h = hit(e); }
        if (e.count) count = [e.count.balls, e.count.strikes];
      }
      const now = `${a.about.inning}${a.about.halfInning}`; if (now !== half) { half = now; on.clear(); const f = ev.find(e => (e.details || {}).eventType === "runner_placed"); if (f && f.player) on.set(f.player.id, f.base || 2); }
      const r = runners(a, on), gone = r.filter(x => x[2] === 0).length, s = [a.result.awayScore, a.result.homeScore], end = ev.length ? ev[ev.length - 1] : null;
      // the last pitch has no track: nothing is thrown, the result is told only
      const blind = !!(end && end.isPitch && (!ps.length || !pitch(end, [0, 0])));
      p[a.about.atBatIndex] = { i: a.about.inning, b: a.about.isTopInning ? 0 : 1, o: Math.max(0, a.count.outs - gone), bt: a.matchup.batter.id, p: a.matchup.pitcher.id, bs: a.matchup.batSide.code, ph: a.matchup.pitchHand.code, e: a.result.eventType || "", s, s0: score, r, ps, h, lost, blind, ...(/inside-the-park/i.test(a.result.description || "") ? { ip: 1 } : {}) };
      score = s;
    }
    return { f: field(feed), p, n };
  }
  /* The same with the ballpark the game was played in (parks.js); the roof as the game's weather says. */
  async function get(pk) { const r = await fetch(URL(pk)); if (!r.ok) throw new Error(`game ${pk}: HTTP ${r.status}`); const j = await r.json(), d = read(j), g = j.gameData, w = (g.weather || {}).condition || "", f = await Parks.get((g.venue || {}).id, Number((g.game || {}).season) || 9999, /dome|roof closed/i.test(w)); if (f) d.f = f; return d; }
  return { get, read };
})();
if (typeof module !== "undefined") module.exports = Feed;
