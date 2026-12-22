// Drives every control of the site in Chromium (not run by CI; needs the data of the public site or a local copy).
// NODE_PATH=$(npm root -g) node tests/site_browser_check.js [url]   default: https://yasumorishima.github.io/mlb-win-probability/
const { chromium } = require('playwright'); const U = process.argv[2] || 'https://yasumorishima.github.io/mlb-win-probability/';
let bad = 0, n = 0; const ok = (c, m) => { n++; if (!c) { bad++; console.log('NG', m); } };
(async () => {
  const b = await chromium.launch(), c = await b.newContext({ viewport: { width: 1280, height: 800 } }), p = await c.newPage();
  p.on('console', m => { if (m.type() === 'error') { bad++; console.log('console', m.text()); } }); p.on('pageerror', e => { bad++; console.log('ERR', e.message); });
  const T = s => p.locator(s).first().innerText(), ready = () => p.waitForSelector('#more > *'), open = async h => { await p.goto(U + h); await p.reload(); await ready(); };
  const seen = s => p.evaluate(q => { const r = document.querySelector(q).getBoundingClientRect(); return r.top >= -5 && r.top < innerHeight - 200; }, s);
  // the conclusion is on the first screen, on a desktop and on a phone
  await p.goto(U); await ready();
  ok(await p.evaluate(() => document.querySelector('.scenes').getBoundingClientRect().bottom <= innerHeight), 'first screen');
  ok((await p.locator('.scenes li').count()) === 3 && (await p.locator('.mk').count()) === 3, 'three scenes');
  const newest = await T('.res h1');
  // a game known from the record: 2025-09-28 TEX 8 - 9 CLE, walk-off home run in the 10th
  await open('#review/776147');
  ok((await T('.tm.away b')) === '8' && (await T('.tm.home b')) === '9' && (await T('.lead')).includes('ガーディアンズの勝ち'), 'score'); ok((await T('.lead')).includes('10回表に6%'), 'lowest');
  ok((await T('.scenes li:nth-child(3)')).includes('29% → 100%') && (await T('.scenes li:nth-child(3)')).includes('最大の山場'), 'walk-off'); ok((await T('.mh')).startsWith('10回裏'), 'opens on the biggest swing');
  // numbers, cards and the line lead to the moment
  await p.click('.mk >> nth=0'); ok((await T('.mh')).includes('2回表') && p.url().endsWith('/' + await p.locator('.mk').first().getAttribute('data-k')), 'mark'); await p.waitForTimeout(700); ok(await seen('#more'), 'scrolled');
  await p.locator('.mk').nth(1).focus(); await p.keyboard.press('Enter'); ok((await T('.mh')).includes('10回表'), 'keyboard');
  await p.click('.scenes button >> nth=0'); ok((await p.locator('.scenes button.on').count()) === 1 && (await T('.ev')).includes('二塁打（2点）'), 'card');
  const bx = await p.locator('#line').boundingBox(); await p.mouse.move(bx.x + bx.width / 2, bx.y + 120); ok(await p.locator('.tip').isVisible(), 'tip');
  const tip = await T('.tip'); await p.mouse.click(bx.x + bx.width / 2, bx.y + 120); ok(tip.startsWith((await T('.mh')).split('　')[0]), 'line click = tip');
  const k0 = +p.url().split('/').pop(); await p.click('#next'); await p.click('#next'); await p.click('#prev'); ok(+p.url().split('/').pop() === k0 + 1, 'steps'); ok(await p.evaluate(() => document.activeElement.id === 'prev'), 'focus kept');
  // every moment: consistent and complete
  await open('#review/776147/0'); const seenBad = [];
  for (let k = 0; k < 87; k++) { const t = await p.locator('#more').innerText(); if (/NaN|undefined|null|\bInfinity/.test(t) || !/\d+% → \d+%/.test(t)) seenBad.push(k); if (k < 86) await p.click('#next'); }
  ok(!seenBad.length, 'moments ' + seenBad); ok(await p.locator('#next').isDisabled(), 'last');
  // groups stay open, call picker, tabs
  await open('#review/776147/70'); await p.click('details[data-k=opt] summary'); await p.click('#next'); ok(await p.locator('details[data-k=opt]').evaluate(d => d.open), 'stays open');
  await open('#review/776147/70'); ok((await T('.sit')).includes('投手：Jose Corniell'), 'pitcher after the change');
  await p.selectOption('#dec', { index: 2 }); ok((await p.locator('.calls li').count()) > 0, 'call picker');
  await p.click('#tab button >> nth=1'); ok(p.url().endsWith('/s') && (await p.locator('.rev li').count()) === 25, 'calls tab'); await p.reload(); await ready(); ok((await p.locator('.tot').count()) === 2, 'tab in address');
  ok(!(await p.locator('#more').innerText()).includes('（ '), 'no empty runner'); await p.click('.rev button >> nth=3'); ok((await T('.mh')).startsWith('5回表') && await seen('#more'), 'row to moment'); ok(!p.url().endsWith('/s'), 'tab left');
  await p.click('#replay'); await p.waitForTimeout(300);
  // finding a game
  await open(''); const d0 = await p.locator('#date').inputValue(); await p.click('#older'); await ready(); ok((await p.locator('#date').inputValue()) < d0 && await p.evaluate(() => document.activeElement.id === 'older'), 'older'); await p.goBack(); await p.waitForFunction(d => document.querySelector('#date').value === d, d0); ok(true, 'back');
  await p.click('#how'); ok((await p.locator('#team option').count()) === 30, 'teams'); await p.selectOption('#game', { index: 1 }); await p.waitForTimeout(400); await ready(); ok((await T('.res h1')) !== newest, 'team game');
  await open('#review/1/2'); ok((await T('.alert')).includes('見つかりません') && (await T('.res h1')) === newest, 'unknown game'); await open('#review/776147/9999'); ok((await T('.mh')).startsWith('10回裏'), 'k too large');
  // English has no Japanese left (except the language button)
  await p.click('.lang [data-lang=EN]'); await p.waitForFunction(() => document.documentElement.lang === 'en'); await ready();
  for (const h of ['#review/776147/70', '#review/776147/70/s', '#calc']) { await p.goto(U + h); await p.reload(); await p.waitForSelector(h === '#calc' ? '.big' : '#more > *'); await p.evaluate(() => document.querySelectorAll('details:not([data-k=note])').forEach(d => { d.open = true; })); const m = (await p.locator('main').innerText()).match(/[ぁ-んァ-ヶ一-龠]+/); ok(!m, 'jp in en ' + h + m); ok(!/new P|\bPH /.test(await p.locator('main').innerText()), 'short names ' + h); }
  await p.click('.lang [data-lang=JA]'); await p.waitForSelector('.big');
  // calculator
  await open2('#calc'); async function open2(h) { await p.goto(U + h); await p.reload(); await p.waitForSelector('.big'); }
  const w = async () => parseFloat((await T('.big .home b'))); const w0 = await w();
  await p.click('#c-outs button >> nth=2'); await p.waitForTimeout(100); ok((await w()) < w0, 'two outs is worse for the side at bat'); await p.click('#c-r button >> nth=2'); await p.waitForTimeout(100); ok(p.url().includes('9.1.2.5.-1'), 'address');
  await p.reload(); await p.waitForSelector('.big'); ok((await p.locator('#c-r button.on').count()) === 2, 'address kept'); await p.locator('#diff').fill('3'); await p.waitForTimeout(150); ok((await T('#calcout')).includes('試合が終わって'), 'game over');
  for (let i = 0; i < await p.locator('[data-p]').count(); i++) { const t = await T(`[data-p] >> nth=${i}`); await p.click(`[data-p] >> nth=${i}`); await p.waitForSelector('.big'); await p.waitForTimeout(120); ok(!/NaN|undefined/.test(await T('.calc')), t); }
  for (const h of ['#calc/99.1.1.1.1.1.1.9.1', '#calc/x', '#zzz', '#review/abc/x']) { await p.goto(U + h); await p.reload(); await p.waitForSelector('h1'); ok(true, h); }
  // a failed load says so and can be tried again
  const q = await c.newPage(); let fail = true; await q.route('**/games/**', r => (fail ? r.fulfill({ status: 500, body: '' }) : r.continue())); await q.goto(U); await q.waitForSelector('.alert button'); fail = false; await q.click('.alert button'); await q.waitForSelector('.scenes'); ok(true, 'retry');
  // phone
  const f = await (await b.newContext({ viewport: { width: 360, height: 740 }, hasTouch: true, isMobile: true })).newPage();
  for (const h of ['#review/776147/70', '#review/776147/70/s', '#calc']) { await f.goto(U + h); await f.reload(); await f.waitForSelector(h === '#calc' ? '.big' : '#more > *'); await f.evaluate(() => document.querySelectorAll('details').forEach(d => { d.open = true; })); ok(await f.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'phone width ' + h); }
  await f.goto(U + '#review/776147'); await f.reload(); await f.waitForSelector('#line svg'); await f.tap('.mk >> nth=1'); ok((await f.locator('.mh').innerText()).includes('10回表'), 'tap');
  console.log(n, 'checks,', bad, 'bad'); await b.close();
})().catch(e => { console.log('STOP', e.message.slice(0, 500)); process.exit(1); });
