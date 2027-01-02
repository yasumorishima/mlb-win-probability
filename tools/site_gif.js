// Pictures of the site for the README: node tools/site_gif.js <dir> [url]; then python tools/site_gif.py <dir>.
// The 3D play is drawn frame by frame (12 per second of the play), so a slow machine gives the same film.
const { chromium } = require('playwright');
(async () => {
  const out = process.argv[2], U = process.argv[3] || 'https://yasumorishima.github.io/mlb-win-probability/', R3 = '#auto:not([hidden])';
  const b = await chromium.launch(), open = async (o, h) => { const p = await b.newPage(o); await p.emulateMedia({ reducedMotion: 'reduce' }); await p.goto(U + h); await p.waitForSelector(R3); return p; };
  const film = async () => {
    const p = await open({ viewport: { width: 1240, height: 860 } }, '#review/775300'); await p.evaluate(() => { document.querySelector('header.res').scrollIntoView(); document.querySelector('.go').style.display = 'none'; });
    const D = await p.evaluate(async () => { const S = (await import('./replay.js')).debug(); return S.D; }); let i = 0;
    for (let t = 0; t <= D + 0.05; t += 1 / 8) { await p.evaluate(async v => { const S = (await import('./replay.js')).debug(); S.at(v); S.draw(1 / 8); }, Math.min(t, D)); await p.screenshot({ path: `${out}/f${String(i++).padStart(3, '0')}.jpg`, type: 'jpeg', quality: 92 }); }
  };
  const phone = async () => {
    const o = { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 }, f = await b.newPage(o); await f.goto(U + '#home'); await f.waitForSelector('#stage canvas'); await f.waitForTimeout(500); await f.screenshot({ path: `${out}/p0.png` });
    const g = await open(o, '#review/775300'); await g.locator('.ctl input').fill('960'); await g.waitForTimeout(1600); await g.evaluate(() => { document.activeElement.blur(); document.querySelector('#stage').scrollIntoView(); }); await g.screenshot({ path: `${out}/p1.png` });
    await g.evaluate(() => document.querySelector('#line').closest('.card').scrollIntoView()); await g.screenshot({ path: `${out}/p2.png` });
  };
  await Promise.all([film(), phone()]); await b.close();
})();
