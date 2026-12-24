// When this site's win probability and the counted share of the same situation (site/like.js) are 5 points or more apart,
// which one is closer to what happened? Every 6th regular-season game of 2024-2026 from the published data -> site/like_gap.json.
// node site_build/like_gap.js      (about 15 s; the team the site rates higher than the count is always the one looked at)
"use strict";
const zlib = require("zlib"), fs = require("fs"), path = require("path"), site = path.join(__dirname, "../site/");
const K = require(site + "like.js"), L = require(site + "logic.js"), T = JSON.parse(fs.readFileSync(site + "like.json")), B = "https://yasumorishima.github.io/mlb-win-probability/data/";
const get = async u => {
  for (let i = 0; ; i++) try { const r = await fetch(B + u); if (!r.ok) throw new Error(`${r.status} ${u}`); let b = Buffer.from(await r.arrayBuffer()); if (b[0] === 31) b = zlib.gunzipSync(b); return JSON.parse(b); } catch (e) { if (i === 3) throw e; await new Promise(r => setTimeout(r, 1000)); }
};
(async () => {
  const s = { games: 0, moments: 0, apart: 0, count: 0, site: 0, won: 0, brier: [0, 0] };
  for (const y of [2024, 2025, 2026]) {
    const ix = (await get(`index/${y}.json`)).filter(g => g.type === "R").filter((_, i) => i % 6 === 0); let j = 0;
    await Promise.all(Array.from({ length: 8 }, async () => {
      while (j < ix.length) {
        const g = await get(`games/${y}/${ix[j++].pk}.json.gz`); if (g.meta.sched !== 9 || !L.winner(g)) continue;
        const w = L.winner(g) === "home" ? 1 : 0, mine = g.tl.map((_, k) => ({ ...K.at(g, k, L.scoreBefore), w })); s.games++;
        g.tl.forEach((_, k) => {
          const c = K.find(T, K.at(g, k, L.scoreBefore), mine); if (!c) return;
          const a = c.w / c.n, b = g.wp[k]; s.moments++; s.brier[0] += (a - w) ** 2; s.brier[1] += (b - w) ** 2;
          if (Math.abs(b - a) >= .05) { const up = b > a; s.apart++; s.count += up ? a : 1 - a; s.site += up ? b : 1 - b; s.won += up ? w : 1 - w; }
        });
      }
    }));
  }
  for (const k of ["count", "site", "won"]) s[k] = +(s[k] / s.apart).toFixed(3);
  s.brier = s.brier.map(v => +(v / s.moments).toFixed(5)); // [counted share, this site], lower = better
  fs.writeFileSync(site + "like_gap.json", JSON.stringify(s) + "\n"); console.log(s);
})();
