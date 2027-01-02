// Drives every control of the site in Chromium (not run by CI; needs the data of the public site or a local copy).
// NODE_PATH=$(npm root -g) node tests/site_browser_check.js [url] [home|game|find|other|parks]   default: https://yasumorishima.github.io/mlb-win-probability/ and all parts
const { chromium } = require('playwright'); const U = process.argv[2] || 'https://yasumorishima.github.io/mlb-win-probability/', PART = process.argv[3];
let bad = 0, n = 0; const ok = (c, m) => { n++; if (!c) { bad++; console.log('NG', m); } };
const R3 = '#auto:not([hidden])';                                 // the 3D player of a game page is ready
(async () => {
  const b = await chromium.launch(), page = async (o = {}, init) => {
    const c = await b.newContext({ viewport: { width: 1280, height: 900 }, ...o }), p = await c.newPage(); if (init) await p.addInitScript(init); let quiet = false; p.hush = () => { quiet = true; };
    p.on('console', m => { if (m.type() === 'error' && !quiet) { bad++; console.log('console', m.text()); } }); p.on('pageerror', e => { bad++; console.log('ERR', e.message); });
    p.T = s => p.locator(s).first().innerText(); p.open = async (h, w = R3) => { await p.goto(`${U}?${Math.random()}${h}`); await p.waitForSelector(w, { timeout: 60000 }); };
    p.seek = async v => { await p.locator('.ctl input').fill(String(v)); await p.waitForTimeout(250); }; p.wide = () => p.evaluate(() => document.documentElement.scrollWidth <= innerWidth); return p;
  };
  const clean = t => !/NaN|undefined|null|\bInfinity|\[object/.test(t), JP = /[ぁ-んァ-ヶ一-龠]+/;
  const parts = {
    async home() {
      const p = await page(); await p.open('', '#stage canvas');
      ok((await p.locator('.shots a').count()) === 12 && (await p.locator('.wall button').count()) === 30, 'tiles and teams'); ok(clean(await p.T('main')), 'words');
      ok(await p.evaluate(() => { const r = document.querySelector('.go').getBoundingClientRect(); return r.bottom < innerHeight && r.height > 60; }), 'play button on the first screen');
      ok(await p.evaluate(async () => (await Promise.all([...document.images].map(i => { i.loading = 'eager'; return i.decode().then(() => i.naturalWidth > 0, () => false); }))).every(Boolean)), 'pictures');
      await p.click('.go'); await p.waitForTimeout(1500); ok(await p.locator('.poster').count() === 0 && (await p.T('.bd')).includes('29%'), 'plays'); ok((await p.T('.cap')).length > 5, 'caption');
      await p.seek(1000); ok((await p.T('.bd')).includes('100%') && (await p.T('.cap')).includes('ホームラン') && (await p.T('.sb')).includes('6'), 'end of the play');
      // every tile opens its moment with the same numbers, and it starts by itself
      const tiles = await p.locator('.shots a').evaluateAll(a => a.map(e => [e.getAttribute('href'), e.querySelector('.chg').innerText]));
      const q = await page(); for (const [h, t] of tiles) { await q.open(h); ok((await q.T('#now')).includes(t.replace(/\s+/g, ' ').trim()), `tile ${h} ${t}`); ok(q.url().endsWith(h) && (await q.T('.pp')) === '⏸', 'starts ' + h); }
      await p.click('.wall button >> nth=11'); await p.waitForSelector('#cal'); const tn = await p.locator('#team').evaluate(s => s.selectedOptions[0].text); ok((await p.locator('#team option').count()) === 31 && (await p.T('#games')).includes(tn) && (await p.locator('#games a').count()) < 3 && (await p.locator('#teamgames a').count()) > 0, 'team');
      await p.click('#games a'); await p.waitForSelector(R3); ok((await p.locator('#team option').count()) === 30 && (await p.T('header.res h1')).includes(tn) && (await p.locator('#team').evaluate(s => s.selectedOptions[0].text)) === tn, 'team game'); await p.goBack(); await p.waitForSelector('#cal');
      await p.goBack(); await p.waitForSelector('.wall'); await p.click('#newest'); await p.waitForSelector(R3); ok((await p.locator('#date').count()) === 1, 'newest'); await p.click('#nav-home'); await p.waitForSelector('.shots'); await p.click('#byday'); await p.waitForSelector('#cal'); await p.click('#nav-home'); await p.waitForSelector('.shots'); ok(p.url().endsWith('#home'), 'home again');
    },
    async game() {
      const p = await page(), T = p.T; // a game known from the record: 2025-09-28 TEX 8 - 9 CLE, walk-off home run in the 10th
      await p.open('#review/776147');
      ok((await T('header.res .away b')) === '8' && (await T('header.res .home b')) === '9' && (await T('.lead')).includes('ガーディアンズの勝ち'), 'score'); ok((await T('.lead')).includes('10回表に6%'), 'lowest');
      ok((await p.locator('.mk').count()) === 3 && (await p.locator('.no').count()) === 3, 'three marks'); ok((await T('#now')).includes('10回裏') && (await T('#now')).includes('29% → 100%') && (await T('.plays .on')).includes('最大の山場'), 'opens on the biggest swing');
      ok((await T('.pp')) === '▶', 'waits for the reader'); { await p.waitForSelector('.tags .b', { state: 'attached' }); const t = await p.evaluate(() => [...document.querySelectorAll('.tags span')].map(e => e.offsetHeight)); ok(Math.max(...t) < 30, `height of the names ${t}`); } // labels, not buttons (44 px)
      const same = async m => { const k = +p.url().split('/').pop(), on = await p.locator('.plays .on').getAttribute('data-k').catch(() => null); ok(on == null || +on === k, 'list = address ' + m); const now = await T('#now b'); ok((await T('.plays .on b')) === now, 'list = line ' + m); return k; };
      // the line, the marks, the list and the player lead to one another
      await p.click('.mk >> nth=0'); ok((await T('#now')).includes('2回表') && (await T('.pp')) === '⏸', 'mark'); ok((await same('mark')) === +(await p.locator('.mk').first().getAttribute('data-k')), 'mark k');
      await p.locator('.mk').nth(1).focus(); await p.keyboard.press('Enter'); ok((await T('#now')).includes('10回表'), 'keyboard');
      await p.click('.plays button >> nth=2'); await same('list'); const nm = await T('.sb .inn b'); ok((await T('#now')).startsWith(nm), 'scoreboard = line'); const k1 = +p.url().split('/').pop();
      await p.click('[data-c=next]'); const k2 = await same('next'); ok(k2 > k1, 'player next'); await p.click('[data-c=prev]'); ok((await same('prev')) === k1, 'player back');
      await p.locator('#line').scrollIntoViewIfNeeded(); const bx = await p.locator('#line').boundingBox(); await p.mouse.move(bx.x + bx.width / 2, bx.y + 120); ok(await p.locator('.tip').isVisible(), 'tip'); const tip = await T('.tip'); await p.mouse.click(bx.x + bx.width / 2, bx.y + 120); ok((await T('#now')).startsWith(tip.split('\n')[0].trim().split('　')[0]), 'line click = tip');
      // every moment: the 3D, the words and the numbers agree
      await p.click('#which [data-v=all]'); const N = await p.locator('.plays button').count(); ok(N === 87, 'all plays ' + N);
      const wrong = await p.evaluate(async () => { const out = [], $ = s => document.querySelector(s), tick = () => new Promise(r => setTimeout(r, 0)); for (const b of [...document.querySelectorAll('.plays button')].map(e => e.dataset.k)) { document.querySelector(`.plays [data-k="${b}"]`).click(); const pp = $('.pp'); if (pp.textContent === '⏸') pp.click(); const s = $('.ctl input'); s.value = 1000; s.dispatchEvent(new Event('input')); await tick();
        const now = $('#now').innerText, bd = $('.bd').innerText.replace(/\s+/g, ' '), m = /(\d+%) → (\d+%)/.exec(now), sb = [...document.querySelectorAll('.sb .tm strong')].map(e => e.textContent).join('-'); if (!m || !bd.includes(`${m[1]} → ${m[2]}`) || !now.startsWith($('.sb .inn b').textContent) || /NaN|undefined|null/.test(now + bd + $('.cap').innerText + $('#more').textContent) || !$('.cap').innerText) out.push([b, now, bd, sb]); } return out; });
      ok(!wrong.length, 'moments ' + JSON.stringify(wrong.slice(0, 3))); ok((await T('.sb .tm span:nth-child(1) strong')) === '8' && (await T('.sb .tm span:nth-child(2) strong')) === '9', 'final score in 3D');
      // one after another
      await p.click('#which [data-v=big]'); await p.click('.plays button >> nth=0'); await p.click('#auto'); ok((await T('#auto')).includes('止める'), 'auto'); const a0 = p.url(); await p.locator('.ctl input').fill('985'); await p.click('.pp'); await p.waitForFunction(u => location.href !== u, a0, { timeout: 20000 }); ok(true, 'goes on'); await p.click('#auto'); ok((await T('#auto')).startsWith('▶'), 'auto off');
      for (const c of ['batter', 'catcher', 'top', 'auto']) { await p.click(`[data-cam=${c}]`); ok((await p.locator(`[data-cam=${c}]`).getAttribute('aria-pressed')) === 'true', 'view ' + c); }
      // the managers' calls and the numbers
      await p.open('#review/776147/70'); ok(!(await p.locator('#more').isVisible()), 'details closed'); await p.click('.deep > summary'); ok((await T('.sit')).includes('投手：Jose Corniell'), 'pitcher after the change');
      await p.click('details[data-k=opt] summary'); await p.click('#next'); ok(await p.locator('details[data-k=opt]').evaluate(d => d.open), 'stays open'); ok(p.url().endsWith('/71') && await p.evaluate(() => document.activeElement.id === 'next'), 'step');
      await p.selectOption('#dec', { index: 2 }); ok((await p.locator('.calls li').count()) > 0, 'call picker');
      await p.click('#tab button >> nth=1'); ok(p.url().endsWith('/s') && (await p.locator('.rev li').count()) === 25, 'calls tab'); await p.reload(); await p.waitForSelector(R3); ok((await p.locator('.tot').count()) === 2 && await p.locator('.tot').first().isVisible(), 'tab in address');
      ok(!(await T('#more')).includes('（ '), 'no empty runner'); await p.click('.rev button >> nth=3'); ok((await T('#now')).startsWith('5回表') && !p.url().endsWith('/s'), 'row to moment');
    },
    async find() {
      const p = await page(), T = p.T; // the calendar: a day lists its games, with the numbers of the data
      await p.open('#review', '#cal'); const day = () => p.locator('.days .on').getAttribute('data-d'), first = await day(), ix = await p.evaluate(async () => { const y = (await (await fetch('data/index/seasons.json')).json()).seasons; return { y, now: await (await fetch(`data/index/${y[0]}.json`)).json(), old: await (await fetch(`data/index/${y[1]}.json`)).json() }; });
      ok(first === ix.now[0].date, 'newest day'); const same = async (m, only) => { const d = await day(), want = [...ix.now, ...ix.old].filter(g => g.date === d && (!only || g.hid === only || g.aid === only)).map(g => `${g.pk} ${g.as}-${g.hs}`).sort(), got = (await p.locator('#games a').evaluateAll(a => a.map(e => `${e.getAttribute('href').split('/').pop()} ${[...e.querySelectorAll('b')].map(b => b.textContent).join('-')}`))).sort(); ok(want.length > 0 && JSON.stringify(want) === JSON.stringify(got), `games of the day ${m} ${d}`); return d; };
      await same('newest'); await p.click('#prevm'); await p.waitForFunction(d => document.querySelector('.days .on').dataset.d !== d, first); const mon = await same('month before'); ok(mon.slice(0, 7) < first.slice(0, 7) && await p.evaluate(() => document.activeElement.id === 'prevm'), 'month before');
      const marked = await p.locator('.days button').evaluateAll(a => a.map(e => e.dataset.d)), truth = [...new Set(ix.now.map(g => g.date))].filter(d => d.startsWith(mon.slice(0, 7))).sort(); ok(JSON.stringify(marked) === JSON.stringify(truth), 'coloured days = days with games');
      await p.click('.days button >> nth=0'); await p.waitForFunction(d => document.querySelector('.days .on').dataset.d === d, marked[0]); await same('pressed'); ok(p.url().endsWith(`#review/${marked[0]}`), 'day in the address'); await p.reload(); await p.waitForSelector('#cal'); ok((await day()) === marked[0], 'day kept'); await p.goBack(); await p.waitForFunction(d => document.querySelector('.days .on').dataset.d === d, mon); ok(true, 'back to the day before');
      await p.selectOption('#season', String(ix.y[1])); await p.waitForFunction(y => document.querySelector('.days .on').dataset.d.startsWith(y), String(ix.y[1])); await same('other season'); await p.selectOption('#team', '119'); await p.waitForSelector('#teamgames'); await same('one team', 119); ok((await T('.cal > p')).includes('ドジャース'), 'says which days');
      await p.selectOption('#team', '0'); await p.waitForSelector('#teamgames', { state: 'detached' }); const g1 = await p.locator('#games a').first().getAttribute('href'), d1 = await day(); await p.click('#games a'); await p.waitForSelector(R3); ok(p.url().includes(g1), 'opens the game'); await p.click('.back a'); await p.waitForSelector('#cal'); ok((await day()) === d1, 'back to the list');
      // the bar over a game: neighbouring days, and a team's games
      await p.goto(U + '#home'); await p.waitForSelector('#newest'); await p.click('#newest'); await p.waitForSelector(R3); const newest = await T('header.res h1');
      const d0 = await p.locator('#date').inputValue(); await p.click('#older'); await p.waitForFunction(d => document.querySelector('#date').value !== d, d0); await p.waitForSelector(R3); ok((await p.locator('#date').inputValue()) < d0 && await p.evaluate(() => document.activeElement.id === 'older'), 'older'); await p.goBack(); await p.waitForFunction(d => document.querySelector('#date') && document.querySelector('#date').value === d, d0); ok(true, 'back');
      await p.click('#how'); await p.waitForSelector('#team'); ok((await p.locator('#team option').count()) === 30, 'teams'); const g0 = p.url(); await p.selectOption('#game', { index: 1 }); await p.waitForFunction(u => location.href !== u, g0); await p.waitForSelector(R3); ok((await T('header.res h1')) !== newest, 'team game');
      await p.open('#review/1/2', '#cal'); ok((await T('.alert')).includes('見つかりません') && (await day()) === first, 'unknown game'); await p.open('#review/776147/9999'); ok((await T('#now')).startsWith('10回裏'), 'k too large');
      for (const h of ['#calc/99.1.1.1.1.1.1.9.1', '#calc/x', '#zzz', '#review/abc/x', '#review/2026-13-45', '#review/1999-01-01', '#review/2026-07-01/7']) { await p.goto(`${U}?${Math.random()}${h}`); await p.waitForSelector('h1'); ok(true, h); }
      // a failed load says so and can be tried again
      const q = await page(); q.hush(); let fail = true; await q.route('**/games/**', r => (fail ? r.fulfill({ status: 500, body: '' }) : r.continue())); await q.goto(U + '#review/776147'); await q.waitForSelector('.alert button'); fail = false; await q.click('.alert button'); await q.waitForSelector('.plays button'); ok(true, 'retry');
      // without the record of the plays, and without WebGL, the page still works
      const f = await page(); f.hush(); await f.route('**/statsapi.mlb.com/**', r => r.abort()); await f.goto(U + '#review/776147'); await f.waitForSelector('#stage .alert'); await f.click('.plays button >> nth=0'); ok((await f.T('#now b')) === (await f.T('.plays .on b')) && await f.locator('#auto').isHidden(), 'no feed');
      const w = await page({}, () => { const g = HTMLCanvasElement.prototype.getContext; HTMLCanvasElement.prototype.getContext = function (t, ...a) { return /webgl/.test(t) ? null : g.call(this, t, ...a); }; }); w.hush(); await w.goto(U + '#review/776147'); await w.waitForSelector('.flat p'); await w.click('.plays button >> nth=0'); ok((await w.T('.flat')).startsWith((await w.T('#now')).slice(0, 3)), 'no WebGL');
    },
    async other() {
      const p = await page({}, () => localStorage.setItem('wp_lang', 'EN')), T = p.T;   // English has no Japanese left (except the language button)
      for (const [h, w] of [['#home', '#stage canvas'], ['#review', '#cal'], ['#review/2025-09-28/114', '#cal'], ['#review/776147/70', R3], ['#review/776147/70/s', R3], ['#calc', '.big']]) { await p.open(h, w); await p.evaluate(() => document.querySelectorAll('details:not([data-k=note])').forEach(d => { d.open = true; })); const t = await T('main'), m = t.match(JP); ok(!m, 'jp in en ' + h + m); ok(!/new P|\bPH /.test(t) && clean(t), 'short names ' + h); if (h[1] !== 'c' && w !== '#cal') { await p.seek(1000); ok(!JP.test(await T('.hud')) && (await T('.cap')).length > 5, 'english 3D ' + h); } }
      await p.click('.lang [data-lang=JA]'); await p.waitForFunction(() => document.documentElement.lang === 'ja'); await p.waitForSelector('.big');
      const w = async () => parseFloat((await T('.big .home b'))), q = await page(); await q.open('#calc', '.big'); const T2 = q.T, w2 = async () => parseFloat(await T2('.big .home b')); const w0 = await w2(); ok(w0 === await w(), 'same start');
      await q.click('#c-outs button >> nth=2'); await q.waitForTimeout(100); ok((await w2()) < w0, 'two outs is worse for the side at bat'); await q.click('#c-r button >> nth=2'); await q.waitForTimeout(100); ok(q.url().includes('9.1.2.5.-1'), 'address');
      await q.reload(); await q.waitForSelector('.big'); ok((await q.locator('#c-r button.on').count()) === 2, 'address kept'); await q.locator('#diff').fill('3'); await q.waitForTimeout(150); ok((await T2('#calcout')).includes('試合が終わって'), 'game over');
      for (let i = 0; i < await q.locator('[data-p]').count(); i++) { const t = await T2(`[data-p] >> nth=${i}`); await q.click(`[data-p] >> nth=${i}`); await q.waitForSelector('.big'); await q.waitForTimeout(120); ok(clean(await T2('.calc')), t); }
      const f = await page({ viewport: { width: 360, height: 740 }, hasTouch: true, isMobile: true });
      for (const [h, s] of [['#home', '#stage canvas'], ['#review', '#cal'], ['#review/2025-09-28/114', '#cal'], ['#review/776147/70', R3], ['#review/776147/70/s', R3], ['#calc', '.big']]) { await f.open(h, s); await f.evaluate(() => document.querySelectorAll('details').forEach(d => { d.open = true; })); ok(await f.wide(), 'phone width ' + h); }
      await f.open('#review/2025-09-28', '#cal'); await f.tap('.days button >> nth=0'); await f.waitForTimeout(900); ok(await f.evaluate(() => { const r = document.querySelector('#games a').getBoundingClientRect(); return r.top > 0 && r.bottom < innerHeight; }), 'a pressed day shows its games'); ok(await f.evaluate(() => [...document.querySelectorAll('.gt > span')].every(e => e.scrollWidth <= e.clientWidth + 1)), 'team names in full');
      await f.open('#review/776147'); await f.tap('.plays button >> nth=1'); await f.waitForTimeout(900); ok(await f.evaluate(() => { const r = document.querySelector('.view').getBoundingClientRect(); return r.top > -5 && r.top < 80; }), 'tap goes to the 3D'); await f.tap('.mk >> nth=1'); ok((await f.T('#now')).includes('10回表'), 'tap');
      ok(await f.evaluate(() => { const a = document.querySelector('.sb').getBoundingClientRect(), b = document.querySelector('.bd').getBoundingClientRect(); return a.right <= b.left && a.width > 120 && document.querySelector('.bso').scrollWidth <= document.querySelector('.bso').clientWidth; }), 'boxes apart on a phone');
    },
    // every ballpark is drawn, roof open and closed, now and before its fence was moved; a game is played in its own one
    async parks() {
      const p = await page(); await p.open('', '#stage canvas'); const ids = require('fs').readdirSync(require('path').join(__dirname, '..', 'site', 'parks')).map(f => parseInt(f, 10));
      ok(ids.length === 42, 'ballparks ' + ids.length);
      const got = await p.evaluate(async ids => {
        const S = (await import('./replay.js')).debug(), out = []; S.after = null;
        for (const i of ids) for (const [y, shut] of [[2026, false], [2026, true], [2022, false]]) { const f = await Parks.get(i, y, shut); try { S.build(f); S.draw(1); let bad = 0; S.park.traverse(o => { const a = o.geometry && o.geometry.attributes.position; if (a && !a.array.every(Number.isFinite)) bad++; }); out.push([f.n, y, shut, S.r.info.render.triangles, bad, !!S.ceiling]); } catch (e) { out.push([i, y, shut, 0, e.message]); } }
        return out;
      }, ids);
      for (const [nm, y, shut, tri, broken, roof] of got) ok(tri > 2500 && broken === 0, `${nm} ${y} ${shut ? 'closed' : 'open'}: ${tri} ${broken}`);
      const roofs = new Set(got.filter(g => g[2] && g[5]).map(g => g[0])); ok(['Chase Field', 'Rogers Centre', 'Tropicana Field', 'Tokyo Dome', 'Daikin Park', 'loanDepot park', 'American Family Field', 'Globe Life Field'].every(k => roofs.has(k)) && !roofs.has('Fenway Park') && !roofs.has('Wrigley Field'), 'roofs ' + [...roofs]);
      const f = await page(); await f.open('#review/776147'); ok((await f.evaluate(async () => (await import('./replay.js')).debug().f.id)) === 5, 'game in its ballpark'); await f.click('.plays button >> nth=1'); await f.waitForTimeout(400); ok((await f.T('.cap')).includes('プログレッシブ・フィールド'), 'name of the ballpark');
      const g = await page(); g.hush(); await g.route('**/parks/*.json', r => r.abort()); await g.open('#review/776147'); await g.click('.plays button >> nth=1'); await g.waitForTimeout(600); ok((await g.T('.cap')).length > 5 && await g.evaluate(async () => (await import('./replay.js')).debug().f.length) === 5, 'plays without the ballpark file');
    },
  };
  for (const [k, run] of Object.entries(parts)) if (!PART || PART === k) { const t = Date.now(); await run(); console.log(k, n, 'checks,', bad, 'bad,', Math.round((Date.now() - t) / 1000), 's'); }
  await b.close(); process.exit(bad ? 1 : 0);
})().catch(e => { console.log('STOP', e.message.slice(0, 500)); process.exit(1); });
