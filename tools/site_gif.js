// Pictures of the site for the README: node tools/site_gif.js <dir> [url]; then python tools/site_gif.py <dir>.
const { chromium } = require('playwright');
(async () => {
  const out = process.argv[2], U = (process.argv[3] || 'https://yasumorishima.github.io/mlb-win-probability/') + '#review/776147';
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1000, height: 800 }, deviceScaleFactor: 2 });
  await p.goto(U); await p.waitForSelector('#more > *'); await p.screenshot({ path: `${out}/f0.png` });
  await p.click('.scenes button >> nth=1'); await p.waitForTimeout(900); await p.screenshot({ path: `${out}/f1.png` });
  await p.click('details[data-k=opt] summary'); await p.evaluate(() => document.querySelector('details[data-k=opt]').scrollIntoView({ block: 'center' })); await p.waitForTimeout(500); await p.screenshot({ path: `${out}/f2.png` });
  await p.click('#tab button >> nth=1'); await p.evaluate(() => document.querySelector('.tabs').scrollIntoView()); await p.screenshot({ path: `${out}/f3.png` });
  const f = await b.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 });
  await f.goto(U); await f.waitForSelector('#more > *'); await f.screenshot({ path: `${out}/p0.png` });
  await f.click('.scenes button >> nth=1'); await f.waitForTimeout(900); await f.screenshot({ path: `${out}/p1.png` });
  await f.click('#tab button >> nth=1'); await f.evaluate(() => document.querySelector('.tabs').scrollIntoView()); await f.screenshot({ path: `${out}/p2.png` });
  await b.close();
})();
