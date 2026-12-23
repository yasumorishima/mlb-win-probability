/* Pictures of the plays on the first page, drawn by the site's own 3D view:
 * NODE_PATH=$(npm root -g) node docs/scene_shots.js <url of a built site> [day]   -> site/shots/[day/]<pk>-<k>.jpg */
"use strict";
const { chromium } = require("playwright"), fs = require("fs"), path = require("path"), out = path.join(__dirname, "..", "site", "shots", process.argv[3] === "day" ? "day" : "");
(async () => {
  const U = process.argv[2], b = await chromium.launch(), D = await (await fetch(U + "data/scenes.json")).json(); fs.mkdirSync(out, { recursive: true });
  const work = D.slice(), one = async () => {
    const p = await b.newPage({ viewport: { width: 1280, height: 900 }, reducedMotion: "reduce", colorScheme: process.argv[3] === "day" ? "light" : "dark" });
    for (let s; (s = work.shift());) {
      await p.goto(`${U}?${s.pk}-${s.k}#review/${s.pk}/${s.k}`); await p.waitForSelector("#auto:not([hidden])", { timeout: 60000 });
      const url = await p.evaluate(async () => {
        const S = (await import("./replay.js")).debug(); S.after = null; const w = S.host; w.style.cssText = "width:960px;height:540px;aspect-ratio:auto"; S.r.setPixelRatio(1); S.size(); const b = S.F.ball, a = b ? S.tc + b.T * (b.how === "hr" ? 0.93 : 0.8) : S.seg[S.seg.length - 1].hit - 0.12;
        for (let t = 0; t <= a; t += 0.05) S.at(t); S.at(a); S.cut = true;
        if (b) { const e = b.pos(b.T), side = e[0] > 0 ? -1 : 1; S.camera = () => { S.eye.set(side * 46, 40, 74); S.look.set(e[0] * 0.45, 30, -e[1] * 0.5); S.fov = 46; }; } S.draw(1); S.draw(1);
        const u = S.el.toDataURL("image/jpeg", 0.82); delete S.camera; return u;
      });
      fs.writeFileSync(path.join(out, `${s.pk}-${s.k}.jpg`), Buffer.from(url.split(",")[1], "base64"));
    }
  };
  await Promise.all([one(), one()]); await b.close();
})();
