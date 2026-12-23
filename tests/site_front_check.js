// Prints what site/logic.js says about the games in a JSON file ([{name: game}]); tests/test_site_front.py checks it.
const L = require("../site/logic.js");
const games = JSON.parse(require("fs").readFileSync(process.argv[2], "utf8")), out = {};
for (const [n, g] of Object.entries(games)) out[n] = { moments: L.moments(g), scenes: L.scenes(g), story: L.story(g), halves: L.halves(g), runs: g.tl.map((_, k) => L.runs(g, k)) };
out.pct = [[0, false], [0.004, false], [0.9996, false], [1, true], [0, true], [0.2937, false]].map(([p, f]) => L.pct(p, f));
const o = [{ k: "none", d: 0 }, { k: "a", d: 0.01 }, { k: "b", d: 0.03 }, { k: "c", d: -0.02 }];
out.best = [L.bestOption(o, 1), L.bestOption(o, -1), L.bestOption(o.slice(0, 1), 1), L.bestOption([o[0], o[3]], 1)].map(b => b && b.k);
const pc = x => ({ t: "pitch_change", x });
out.pitcher = [L.pitcher({ dec: [] }, "A B"), L.pitcher({ dec: [pc("Pitching Change: Jose Corniell replaces Luis Curvelo.")] }, "Luis Curvelo"),
  L.pitcher({ dec: [pc("Pitching Change: C. D. Jr. replaces A B, batting 9th, replacing X Y."), pc("Pitching Change: E F replaces C. D. Jr..")] }, "A B")];
console.log(JSON.stringify(out));
