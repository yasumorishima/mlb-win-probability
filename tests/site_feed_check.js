// The plays the 3D view shows, made from a small feed in the shape of the MLB Stats API (no recorded data); tests/test_site_front.py runs it.
"use strict";
const assert = require("assert"), Play = global.Play = require("../site/play.js"), Story = require("../site/story.js"), Feed = require("../site/feed.js");
const P = id => ({ id, fullName: `Player ${id}` }), track = { x0: -1.5, z0: 6, vX0: 4, vY0: -136, vZ0: -5, aX: -8, aY: 28, aZ: -16 };
const pitch = (index, code, count, extra) => ({ index, isPitch: true, details: { type: { code: "FF" }, call: { code }, isInPlay: "XDE".includes(code) }, pitchData: { startSpeed: 95, strikeZoneTop: 3.4, strikeZoneBottom: 1.6, extension: 6.4, coordinates: { ...track } }, count, ...extra });
const run = (id, playIndex, from, to, out) => ({ details: { runner: P(id), playIndex }, movement: { originBase: from, start: from, end: out ? null : to, outBase: out || null, isOut: !!out } });
const pa = (n, inning, top, bat, type, outs, score, events, runners, post) => ({ about: { atBatIndex: n, inning, isTopInning: top, halfInning: top ? "top" : "bottom", isComplete: true }, result: { eventType: type, awayScore: score[0], homeScore: score[1] }, count: { outs },
  matchup: { batter: P(bat), pitcher: P(99), batSide: { code: "R" }, pitchHand: { code: "R" }, ...post }, playEvents: events, runners });
const fly = { launchSpeed: 90, launchAngle: 35, totalDistance: 300, trajectory: "fly_ball", location: "8", coordinates: { coordX: 125, coordY: 80 } };
const feed = { gameData: { venue: { fieldInfo: { leftLine: 330, leftCenter: 375, center: 400, rightCenter: 375, rightLine: 325 } }, players: Object.fromEntries([1, 2, 3, 4, 5, 6, 7, 99].map(i => [`ID${i}`, P(i)])) }, liveData: { plays: { allPlays: [
  pa(0, 9, false, 1, "walk", 0, [1, 0], [pitch(0, "B", { balls: 1, strikes: 0 })], [run(1, 0, null, "1B")], { postOnFirst: P(1) }),
  // a steal, then a pinch runner for the man on 2nd, then a strikeout; the feed lists only the batter for the last event
  pa(1, 9, false, 2, "strikeout", 1, [1, 0], [pitch(0, "C", { balls: 0, strikes: 1 }), { index: 1, isPitch: false, details: { eventType: "stolen_base_2b" }, count: { balls: 0, strikes: 1 } },
    { index: 2, isPitch: false, isSubstitution: true, position: { abbreviation: "PR" }, player: { id: 5 }, replacedPlayer: { id: 1 }, details: {} }, pitch(3, "S", { balls: 0, strikes: 3 })], [run(1, 1, "1B", "2B"), run(2, 3, null, null, "1B")], { postOnSecond: P(5) }),
  pa(2, 9, false, 3, "strikeout", 2, [1, 0], [pitch(0, "S", { balls: 0, strikes: 3 })], [run(3, 0, null, null, "1B")], { postOnSecond: P(5) }),
  // the third out: the feed says nothing about the runner who is left on 2nd
  pa(3, 9, false, 4, "field_out", 3, [1, 0], [pitch(0, "X", { balls: 0, strikes: 0 }, { hitData: fly })], [run(4, 0, null, null, "1B")], {}),
  // extra innings: the runner placed on 2nd scores on a home run whose place is missing
  pa(4, 10, true, 6, "home_run", 0, [3, 0], [{ index: 0, isPitch: false, details: { eventType: "runner_placed" }, player: { id: 7 }, base: 2 }, { index: 1, isPitch: true, details: { type: { code: "SL" }, call: { code: "B" } }, pitchData: { coordinates: {} }, count: { balls: 1, strikes: 0 } },
    pitch(2, "E", { balls: 1, strikes: 0 }, { hitData: { launchSpeed: 108, launchAngle: 28, totalDistance: 420, trajectory: "fly_ball", location: "7", coordinates: {} } })], [run(7, 2, "2B", "score"), run(6, 2, null, "score")], {}),
] } } };
const { f, p, n } = Feed.read(feed), say = (pl, ja) => Story.of(pl, { ja, team: "A", other: "B", player: id => n[id], pitchName: c => c });
assert.deepStrictEqual(f, [330, 375, 400, 375, 325]);
assert.deepStrictEqual(p.map(q => q.o), [0, 0, 1, 2, 0]);                                    // outs before the plate appearance
assert.deepStrictEqual(p[1].r, [[5, 2, 2, 0], [2, 0, 0, 1]]);                                // the pinch runner stands on the stolen base
assert.deepStrictEqual(p[3].r.find(r => r[0] === 5), [5, 2, 2, 0]);                          // left on base at the third out
assert.ok(say(p[3], true).bases.includes("二塁") && say(p[3], false).bases.includes("second"));
assert.deepStrictEqual(p[4].r, [[7, 2, 4, 0], [6, 0, 4, 0]]);                                // a new half starts clean, with the placed runner
assert.strictEqual(p[4].lost, 1); assert.strictEqual(p[4].ps.length, 1); assert.deepStrictEqual(p[4].ps[0].slice(-2), [1, 0]);   // the pitch without a track is left out, its ball counts
assert.deepStrictEqual([p[4].s0, p[4].s, Play.runsIn(p[4])], [[1, 0], [3, 0], 2]);
for (const q of p) { const F = Play.field(q, f); assert.ok(F.T > 0.3 && F.T < 18); if (q.h) { const e = F.ball.pts[F.ball.pts.length - 1], r = Math.hypot(e[1], e[2]); assert.ok(q.e === "home_run" ? r > F.ball.wall : r < F.ball.wall); } for (const ja of [true, false]) assert.ok(!/undefined|null|NaN/.test(JSON.stringify(Object.values(say(q, ja)).filter(v => typeof v === "string")))); }
console.log("ok");
