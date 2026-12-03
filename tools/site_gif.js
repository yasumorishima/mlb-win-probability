// Frames for docs/images/site_review.gif: opens the public site, taps each key-moment button, then the game summary.
// node tools/site_gif.js <dir>; then PIL: resize to 900 px wide, 128 colours, 1.6 s per frame, last frame 4 s.
const { chromium } = require('playwright');
(async () => {
  const out = process.argv[2];
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1280, height: 1140 }, deviceScaleFactor: 1 });
  const base = 'https://yasumorishima.github.io/mlb-win-probability/';
  await p.goto(base + '#review'); await p.waitForSelector('.wpbig', { timeout: 30000 }); await p.waitForTimeout(2000);
  let i = 0;
  await p.screenshot({ path: `${out}/f${i++}.png` });
  const n = (await p.$$('.keys button')).length;
  for (let k = 0; k < n; k++) {
    await p.click(`.keys button >> nth=${k}`); await p.waitForTimeout(1800);
    await p.screenshot({ path: `${out}/f${i++}.png` });
  }
  await p.click('#gamebox .seg button >> nth=1'); await p.waitForTimeout(2000);
  await p.screenshot({ path: `${out}/f${i++}.png` });
  console.log('frames', i, await p.evaluate(() => location.hash));
  await b.close();
})();
