// docs/images/ballparks.png, the ballparks from behind the plate: NODE_PATH=$(npm root -g) node docs/ballparks_shot.js <url of a built site>
const { chromium } = require('playwright'), path = require('path'), ids = [3, 17, 31, 2680, 2395, 22, 19, 2392, 14, 2889, 2394, 2397];
(async () => {
  const b = await chromium.launch(), p = await b.newPage({ viewport: { width: 1440, height: 1090 }, colorScheme: 'light' }); await p.goto(process.argv[2] + '#home'); await p.waitForSelector('#stage canvas');
  await p.evaluate(async ids => {
    const { Stadium } = await import('./scene.js'), h = document.createElement('div'), out = document.createElement('div'); h.style.cssText = 'position:fixed;left:0;top:0;width:960px;height:540px'; document.body.replaceChildren(h);
    const S = new Stadium(h); S.ro.disconnect(); S.r.setPixelRatio(1); out.id = 'sheet'; out.style.cssText = 'position:fixed;inset:0;display:grid;grid-template-columns:repeat(3,1fr);gap:4px;background:#fff;z-index:9';
    for (const id of ids) {
      const f = await Parks.get(id, 2026, id === 2397); S.build(f); S.light(); for (const m of Object.values(S.men)) m.g.visible = false; S.batter.g.visible = S.bat.visible = false; S.runners.forEach(r => { r.g.visible = false; }); S.ball.visible = S.halo.visible = S.drop.visible = false; S.mode = 'x'; S.now = {}; S.camera = () => { S.eye.set(0, 30, 60); S.look.set(0, 28, -300); S.fov = 62; }; S.draw(1); S.draw(1);
      const c = document.createElement('canvas'), e = document.createElement('div'), n = document.createElement('b'); c.width = 960; c.height = 540; c.getContext('2d').drawImage(S.r.domElement, 0, 0, 960, 540); c.style.cssText = 'width:100%;display:block'; e.style.position = 'relative'; n.textContent = f.ja; n.style.cssText = 'position:absolute;left:8px;top:8px;background:#0a101dd0;color:#fff;border-radius:8px;padding:3px 10px;font-size:15px'; e.append(c, n); out.append(e);
    }
    document.body.append(out);
  }, ids);
  await p.locator('#sheet').screenshot({ path: path.join(__dirname, 'images', 'ballparks.png') }); await b.close();
})();
