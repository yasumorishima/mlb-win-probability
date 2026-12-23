/* The ballpark in 3D: draws one plate appearance (or many paths at once) from the numbers of play.js.
 * Pitches follow the tracked path; people are simple figures. three.js r170 (MIT) is in vendor/. */
import * as T from "./vendor/three.module.min.js";
const Q = window.Play, v3 = (x, y, z) => new T.Vector3(x, z, -y);          // feet (x, y, z up) -> scene
const DOWN = new T.Vector3(0, -1, 0), clamp = (v, a, b) => Math.max(a, Math.min(b, v)), ease = u => u * u * (3 - 2 * u);
export const COLORS = { FF: "#ff5d5d", FA: "#ff5d5d", SI: "#ff9f43", FT: "#ff9f43", FC: "#ffd166", SL: "#54c7ff", ST: "#8fa8ff", SV: "#8fa8ff", CU: "#b388ff", KC: "#b388ff", CS: "#b388ff", CH: "#5be29a", FS: "#2ad1c1" };

function canvas(w, h, draw) { const c = document.createElement("canvas"); c.width = w; c.height = h; draw(c.getContext("2d"), w, h); const t = new T.CanvasTexture(c); t.colorSpace = T.SRGBColorSpace; t.anisotropy = 8; return t; }
const rnd = (s => () => (s = (s * 16807) % 2147483647) / 2147483647)(20260318);
const mat = (color, o) => new T.MeshLambertMaterial({ color, ...o });

function figure(shirt, pants, cap) {
  const g = new T.Group(), skin = mat("#d9a47c"), S = mat(shirt), P = mat(pants), C = mat(cap), limb = (r, l, m, x, y) => { const p = new T.Group(), q = new T.Mesh(new T.CapsuleGeometry(r, l, 4, 8), m); q.position.y = -l / 2 - r * 0.4; p.position.set(x, y, 0); p.add(q); g.add(p); return p; };
  const body = new T.Mesh(new T.CapsuleGeometry(0.72, 1.25, 4, 12), S); body.position.y = 4; body.scale.z = 0.72; g.add(body);
  const head = new T.Group(); head.position.y = 5.75; head.add(new T.Mesh(new T.SphereGeometry(0.47, 16, 12), skin)); const hat = new T.Mesh(new T.SphereGeometry(0.52, 16, 8, 0, Math.PI * 2, 0, Math.PI / 2), C); hat.position.y = 0.08; head.add(hat); const brim = new T.Mesh(new T.CylinderGeometry(0.42, 0.42, 0.06, 12), C); brim.position.set(0, 0.12, 0.45); head.add(brim); g.add(head);
  const glove = new T.Mesh(new T.SphereGeometry(0.4, 12, 10), mat("#7a4a22")); glove.position.y = -2.05; glove.scale.z = 0.6;
  const f = { g, body, head, glove, legL: limb(0.32, 2.1, P, 0.4, 3), legR: limb(0.32, 2.1, P, -0.4, 3), armL: limb(0.22, 1.55, S, 0.88, 4.85), armR: limb(0.22, 1.55, S, -0.88, 4.85) };
  const sh = new T.Mesh(new T.CircleGeometry(1.5, 20), new T.MeshBasicMaterial({ color: "#000", transparent: true, opacity: 0.32, depthWrite: false })); sh.rotation.x = -Math.PI / 2; sh.position.y = 0.09; g.add(sh);
  /* An arm to a point in space (feet), long enough to get there. */
  f.reach = (arm, x, y, z) => { g.updateMatrixWorld(); const q = g.worldToLocal(v3(x, y, z)).sub(arm.position), l = q.length(); arm.quaternion.setFromUnitVectors(DOWN, q.divideScalar(l)); arm.scale.y = clamp(l / 2, 0.55, 1.25); };
  f.catches = left => { (left ? f.armL : f.armR).add(glove); };
  f.paint = (a, b, c) => { S.color.set(a); P.color.set(b); C.color.set(c); };
  f.run = (t, on) => { f.armL.scale.y = f.armR.scale.y = 1; f.armL.rotation.set(0, 0, 0); f.armR.rotation.set(0, 0, 0); const s = on ? Math.sin(t * 13) : 0; f.legL.rotation.x = s * 0.9; f.legR.rotation.x = -s * 0.9; f.armL.rotation.x = -s * 0.9; f.armR.rotation.x = s * 0.9; g.position.y = on ? Math.abs(s) * 0.25 : 0; };
  f.put = (x, y) => { g.position.x = x; g.position.z = -y; };
  f.face = (x, y) => { const dx = x - g.position.x, dz = -y - g.position.z; if (Math.hypot(dx, dz) > 0.05) g.rotation.y = Math.atan2(dx, dz); };
  f.set = s => { g.scale.setScalar(s); return f; };
  return f;
}
function tube(pts, r, color, o = {}) {
  const c = new T.CatmullRomCurve3(pts, false, "centripetal"), n = Math.max(12, Math.min(160, pts.length)), g = new T.TubeGeometry(new T.CatmullRomCurve3(c.getPoints(n)), n, r, 6), m = new T.Mesh(g, new T.MeshBasicMaterial({ color, transparent: true, opacity: o.opacity || 0.85, depthWrite: false }));
  m.userData.cut = u => g.setDrawRange(0, Math.floor(clamp(u, 0, 1) * n) * 36); return m;
}

const sky = (a, b, c0, m) => canvas(4, 256, (c, w, h) => { const g = c.createLinearGradient(0, 0, 0, h); g.addColorStop(0, a); g.addColorStop(m, b); g.addColorStop(1, c0); c.fillStyle = g; c.fillRect(0, 0, w, h); });
// the ballpark follows the page: night game on the dark page, day game on the light one
const day = () => document.documentElement.dataset.theme === "light";
export class Stadium {
  constructor(host) {
    this.host = host; this.r = new T.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.r.setPixelRatio(Math.min(devicePixelRatio || 1, 2)); this.el = this.r.domElement; host.prepend(this.el);
    const s = this.s = new T.Scene(); this.cam = new T.PerspectiveCamera(40, 1.6, 0.4, 2500);
    this.dusk = sky("#050a18", "#10234a", "#2b4a7a", 0.55); this.noon = sky("#2f7fd2", "#6fb0ea", "#b9dcf4", 0.55); this.tint = [];
    this.up = new T.HemisphereLight("#dfe9ff", "#4d6b45", 2.1); s.add(this.up); const sun = this.sun = new T.DirectionalLight("#fff6e0", 1.7); sun.position.set(120, 260, 160); s.add(sun); this.light(); addEventListener("themechange", () => { this.light(); this.draw(0); });
    this.park = new T.Group(); this.live = new T.Group(); s.add(this.park, this.live); this.f = null; this.view = "auto"; this.yaw = this.pitch = 0; this.zoom = 1; this.look = new T.Vector3(); this.eye = new T.Vector3(0, 9, 12); this.fov = 40;
    this.men = {}; for (let i = 1; i <= 9; i++) { this.men[i] = figure("#fff", "#ddd", "#333").set(i <= 2 ? 1 : 1.25); this.men[i].catches(true); s.add(this.men[i].g); }
    this.batter = figure("#fff", "#ddd", "#333"); s.add(this.batter.g);
    this.bat = new T.Group(); const w = new T.Mesh(new T.CylinderGeometry(0.115, 0.05, 2.8, 10), mat("#d8a25e")); w.position.y = 1.4; this.bat.add(w); s.add(this.bat);
    this.runners = [0, 1, 2].map(() => { const f = figure("#fff", "#ddd", "#333").set(1.25); s.add(f.g); return f; });
    this.ball = new T.Mesh(new T.SphereGeometry(0.125, 16, 12), new T.MeshBasicMaterial({ color: "#fff" })); s.add(this.ball);
    this.halo = new T.Sprite(new T.SpriteMaterial({ map: canvas(64, 64, c => { const g = c.createRadialGradient(32, 32, 2, 32, 32, 32); g.addColorStop(0, "rgba(255,255,255,1)"); g.addColorStop(0.25, "rgba(255,240,190,.75)"); g.addColorStop(1, "rgba(255,220,120,0)"); c.fillStyle = g; c.fillRect(0, 0, 64, 64); }), transparent: true, depthWrite: false })); s.add(this.halo);
    this.drop = new T.Mesh(new T.CircleGeometry(1, 20), new T.MeshBasicMaterial({ color: "#000", transparent: true, opacity: 0.4, depthWrite: false })); this.drop.rotation.x = -Math.PI / 2; s.add(this.drop);
    this.zone = new T.Group(); s.add(this.zone); this.drag(); this.size();
    this.ro = new ResizeObserver(() => { this.size(); this.draw(); }); this.ro.observe(host);
  }
  /* The same ballpark in another place of the page. */
  move(host) { this.ro.disconnect(); this.host = host; host.prepend(this.el); this.ro.observe(host); this.size(); this.draw(); }
  size() { const w = this.host.clientWidth || 640, h = this.host.clientHeight || 400; this.r.setSize(w, h, false); this.cam.aspect = w / h; this.cam.updateProjectionMatrix(); }
  drag() {
    let p = null; const el = this.el; el.style.touchAction = "pan-y";
    el.addEventListener("pointerdown", e => { p = [e.clientX, e.clientY]; el.setPointerCapture(e.pointerId); });
    el.addEventListener("pointermove", e => { if (!p) return; this.yaw -= (e.clientX - p[0]) * 0.006; if (e.pointerType === "mouse") this.pitch = clamp(this.pitch + (e.clientY - p[1]) * 0.004, -0.5, 1.1); p = [e.clientX, e.clientY]; this.draw(); });
    for (const k of ["pointerup", "pointercancel"]) el.addEventListener(k, () => { p = null; });
  }
  turn(d) { this.yaw += d; this.draw(); }
  closer(k) { this.zoom = clamp(this.zoom * k, 0.4, 1.8); this.draw(); }
  /* Ground, fence and stands of a ballpark with these outfield distances. */
  build(f) {
    if (this.f && this.f.join() === f.join()) return; this.f = f; const g = this.park; g.traverse(o => { if (o.geometry) o.geometry.dispose(); }); g.clear();
    const N = 180, R = a => Q.fence(f, a), A = i => -Math.PI + 2 * Math.PI * i / N, W = 1100, K = 2048 / W, px = (x, y) => [1024 + x * K, 1400 - y * K];
    const tex = canvas(2048, 2048, c => {
      const path = k => { c.beginPath(); for (let i = 0; i <= N; i++) { const a = A(i), r = R(a) + k, [x, y] = px(r * Math.sin(a), r * Math.cos(a)); if (i) c.lineTo(x, y); else c.moveTo(x, y); } c.closePath(); };
      c.fillStyle = "#1b2433"; c.fillRect(0, 0, 2048, 2048); path(0); c.fillStyle = "#a8683f"; c.fill(); c.save(); path(-14); c.clip(); c.fillStyle = "#3f9347"; c.fillRect(0, 0, 2048, 2048);
      c.fillStyle = "#378640"; for (let i = 0; i < 30; i += 2) { const y = px(0, i * 24 - 100)[1]; c.fillRect(0, y - 24 * K, 2048, 24 * K); } c.restore();
      const [hx, hy] = px(0, 0), [mx, my] = px(0, 60.5), dirt = "#b5764a", disc = (x, y, r, k) => { c.beginPath(); c.arc(x, y, r * K, 0, 7); c.fillStyle = k; c.fill(); };
      c.save(); c.beginPath(); c.moveTo(...px(0, -6)); c.lineTo(...px(170, 164)); c.lineTo(...px(0, 400)); c.lineTo(...px(-170, 164)); c.closePath(); c.clip(); disc(mx, my, 95, dirt); c.restore();
      c.save(); c.translate(...px(0, 63.64)); c.rotate(Math.PI / 4); c.fillStyle = "#439a4b"; const q = 41 * K; c.fillRect(-q, -q, 2 * q, 2 * q); c.restore();
      disc(hx, hy, 13, dirt); disc(mx, my, 9, dirt); for (const [x, y] of Q.BASES.slice(1, 4)) disc(...px(x, y), 8, dirt);
    });
    const ground = new T.Mesh(new T.PlaneGeometry(W, W), mat("#fff", { map: tex })); ground.rotation.x = -Math.PI / 2; ground.position.z = (1024 - 1400) / K; g.add(ground);
    const flat = (w, h, x, y, a, z = 0.06, c = "#fff") => { const m = new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshBasicMaterial({ color: c })); m.rotation.set(-Math.PI / 2, 0, a); m.position.copy(v3(x, y, z)); g.add(m); return m; };
    for (const s of [-1, 1]) { const l = s < 0 ? f[0] : f[4]; flat(0.5, l, s * l / 2 * Math.SQRT1_2, l / 2 * Math.SQRT1_2, -s * Math.PI / 4); for (const x of [2.2, 6.2]) flat(0.25, 6, s * x, 0, 0); for (const y of [-3, 3]) flat(4, 0.25, s * 4.2, y, 0); const pole = new T.Mesh(new T.CylinderGeometry(0.5, 0.5, 45, 8), new T.MeshBasicMaterial({ color: "#ffd23f" })); pole.position.copy(v3(s * l * Math.SQRT1_2, l * Math.SQRT1_2, 22)); g.add(pole); }
    for (const [x, y] of Q.BASES.slice(1, 4)) { const b = new T.Mesh(new T.BoxGeometry(2.2, 0.35, 2.2), mat("#fff")); b.position.copy(v3(x, y, 0.18)); b.rotation.y = Math.PI / 4; g.add(b); }
    const home = new T.Shape(); home.moveTo(-0.71, 0.71); home.lineTo(0.71, 0.71); home.lineTo(0.71, 0); home.lineTo(0, -0.71); home.lineTo(-0.71, 0); const hp = new T.Mesh(new T.ShapeGeometry(home), new T.MeshBasicMaterial({ color: "#fff" })); hp.rotation.x = -Math.PI / 2; hp.position.copy(v3(0, 0.71, 0.08)); g.add(hp);
    const mound = new T.Mesh(new T.SphereGeometry(18, 32, 10, 0, 7, 0, 0.5), mat("#b5764a")); mound.scale.y = 0.38; mound.position.copy(v3(0, 60.5, -6)); g.add(mound); flat(2, 0.5, 0, 60.5, 0, 0.98);
    const ring = (prof, m, rep) => { const pos = [], uv = [], ix = []; for (let i = 0; i <= N; i++) { const a = A(i), r = R(a); prof.forEach(([d, z], j) => { pos.push((r + d) * Math.sin(a), z, -(r + d) * Math.cos(a)); uv.push(i / N * rep, j / (prof.length - 1)); }); } const k = prof.length; for (let i = 0; i < N; i++) for (let j = 0; j < k - 1; j++) { const o = i * k + j; ix.push(o, o + 1, o + k, o + k, o + 1, o + k + 1); } const e = new T.BufferGeometry(); e.setAttribute("position", new T.Float32BufferAttribute(pos, 3)); e.setAttribute("uv", new T.Float32BufferAttribute(uv, 2)); e.setIndex(ix); e.computeVertexNormals(); g.add(new T.Mesh(e, m)); };
    const stands = base => { const x = canvas(1024, 512, (c, w, h) => { c.fillStyle = base; c.fillRect(0, 0, w, h); const k = ["#e9e4da", "#c9d3e6", "#d4574c", "#3f6fc4", "#f0c14b", "#8d99b3", "#5b6780", "#b9864f", "#f5f5f5"]; for (let y = 6; y < h; y += 15) for (let x = 3; x < w; x += 9) { if (rnd() < 0.13 || x % 256 < 12) continue; c.fillStyle = "#c79a78"; c.fillRect(x + 2, y - 1, 4, 4); c.fillStyle = k[Math.floor(rnd() * k.length)]; c.fillRect(x, y + 3, 8, 8); } }); x.wrapS = x.wrapT = T.RepeatWrapping; return x; }, crowd = this.crowd || (this.crowd = stands("#1a2234")), noon = this.noonCrowd || (this.noonCrowd = stands("#8b97ad"));
    ring([[0, 0], [0, Q.WALL]], mat("#15406b", { side: T.DoubleSide }), 1); ring([[-0.2, Q.WALL], [1.5, Q.WALL + 0.3]], new T.MeshBasicMaterial({ color: "#ffd23f", side: T.DoubleSide }), 1);
    const seats = new T.MeshBasicMaterial({ map: crowd, color: "#77819a", side: T.DoubleSide }); ring([[1.5, Q.WALL], [120, 74]], seats, 14); ring([[120, 74], [120, 92]], new T.MeshBasicMaterial({ color: "#22345a", side: T.DoubleSide }), 1); ring([[112, 92], [205, 160]], new T.MeshBasicMaterial({ map: crowd, color: "#4e5873", side: T.DoubleSide }), 18); ring([[205, 160], [205, 176], [150, 186]], new T.MeshBasicMaterial({ color: "#0d1629", side: T.DoubleSide }), 1);
    this.tint = [[seats, "#77819a", "#e6e9f0", noon, crowd]]; g.traverse(o => { const c = o.material && o.material !== seats && o.material.color && `#${o.material.color.getHexString()}`, d = { "#22345a": "#5b7fb0", "#4e5873": "#c9d0dd", "#0d1629": "#4a6690", "#15406b": "#1f5f9e" }[c]; if (d) this.tint.push([o.material, c, d, o.material.map && noon, crowd]); }); this.light();
    const lamp = new T.MeshBasicMaterial({ color: "#fffbe8" }); for (let i = 0; i < 10; i++) { const a = -Math.PI + (i + 0.5) * Math.PI / 5, r = R(a) + 195, m = new T.Mesh(new T.BoxGeometry(52, 9, 2), lamp); m.position.set(r * Math.sin(a), 200, -r * Math.cos(a)); m.lookAt(0, 0, 0); g.add(m); }
  }
  light() { const d = day(); this.s.background = d ? this.noon : this.dusk; this.up.intensity = d ? 2.6 : 2.1; this.sun.intensity = d ? 2.3 : 1.7; this.tint.forEach(([m, a, b, x, y]) => { m.color.set(d ? b : a); if (x) m.map = d ? x : y; }); }
  clear() { this.live.traverse(o => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); }); this.live.clear(); }
  strike(top, bot) {
    this.zone.traverse(o => o.geometry && o.geometry.dispose()); this.zone.clear(); const m = this.zm || (this.zm = new T.MeshBasicMaterial({ color: "#fff", transparent: true, opacity: 0.9 })), fill = this.zf || (this.zf = new T.MeshBasicMaterial({ color: "#fff", transparent: true, opacity: 0.12, side: T.DoubleSide, depthWrite: false })), h = top - bot, bar = (w, k, x, z) => { const b = new T.Mesh(new T.BoxGeometry(w, k, 0.035), m); b.position.copy(v3(x, Q_PLATE, z)); this.zone.add(b); };
    bar(1.45, 0.045, 0, top); bar(1.45, 0.045, 0, bot); bar(0.045, h, -0.71, (top + bot) / 2); bar(0.045, h, 0.71, (top + bot) / 2); const p = new T.Mesh(new T.PlaneGeometry(1.42, h), fill); p.position.copy(v3(0, Q_PLATE, (top + bot) / 2)); this.zone.add(p);
  }
  /* Gets a plate appearance ready. col = {bat: [shirt, pants, cap], field: [...]}; from = first pitch shown. */
  load(pl, f, col, from) {
    this.mode = "play"; this.build(f); this.clear(); this.pl = pl; this.F = Q.field(pl, f); this.men[1].catches(pl.ph !== "L"); this.ps = pl.ps.slice(from); this.t = 0; this.hold = false;
    for (let i = 1; i <= 9; i++) { this.men[i].paint(...col.field); this.men[i].g.visible = true; } this.batter.paint(...col.bat); this.runners.forEach(r => r.paint(...col.bat));
    this.seg = []; let t = this.lead = 3.2; const WIND = 1.15, SLOW = 2.7;   // first the whole field, then the pitch, 2.7 times slower than it was
    this.ps.forEach((p, i) => { const q = Q.pitch(p), end = i === this.ps.length - 1; const s = { p, q, a: t, rel: t + WIND, hit: t + WIND + q.T * SLOW, k: SLOW, end: 0 }; s.end = s.hit + (end ? 0 : 1.15); t = s.end; const n = 26; s.tube = tube(Array.from({ length: n + 1 }, (_, j) => v3(...q.pos(q.T * j / n))), 0.075, COLORS[p[0]] || "#fff"); this.live.add(s.tube); this.seg.push(s); });
    this.tc = t; this.D = t + this.F.T + 0.2; const b = this.F.ball;
    if (b) { this.way = tube(b.pts.filter((_, i) => i % 3 === 0 || i === b.pts.length - 1).map(p => v3(p[1], p[2], Math.max(0.3, p[3]))), 0.42, pl.e === "home_run" ? "#ffd23f" : "#fff0b8", { opacity: 0.7 }); this.live.add(this.way); } else this.way = null;
    const q = this.ps[this.ps.length - 1]; if (q) this.strike(q[Q.P.top], q[Q.P.bot]); this.side = pl.bs === "L" ? 1 : -1; this.mark = null; this.cut = true; this.yaw = this.pitch = 0; this.zoom = 1; this.at(0);
  }
  /* Many paths at once: pitches [[p, color]] or batted balls [[ball, color]]. */
  paths(kind, list, f, side) {
    this.mode = kind; this.build(f); this.clear(); this.side = side || -1; this.pl = null; this.D = 0; this.t = 0; for (let i = 1; i <= 9; i++) this.men[i].g.visible = false; this.runners.forEach(r => { r.g.visible = false; }); this.batter.g.visible = this.bat.visible = false; this.ball.visible = this.halo.visible = this.drop.visible = false; this.zone.visible = kind === "pitches"; this.yaw = this.pitch = 0; this.zoom = 1;
    for (const [o, c] of list) if (kind === "pitches") { const q = Q.pitch(o), n = 24, e = q.pos(q.T); this.live.add(tube(Array.from({ length: n + 1 }, (_, j) => v3(...q.pos(q.T * j / n))), list.length > 40 ? 0.022 : 0.04, c, { opacity: list.length > 40 ? 0.4 : 0.65 })); const m = new T.Mesh(new T.SphereGeometry(list.length > 40 ? 0.085 : 0.12, 10, 8), new T.MeshBasicMaterial({ color: c })); m.position.copy(v3(...e)); this.live.add(m); } else { const p = o.pts.filter((_, i) => i % 4 === 0 || i === o.pts.length - 1).map(a => v3(a[1], a[2], Math.max(0.4, a[3]))); this.live.add(tube(p, 0.7, c)); const m = new T.Mesh(new T.SphereGeometry(2.6, 10, 8), new T.MeshBasicMaterial({ color: c })); m.position.copy(p[p.length - 1]); this.live.add(m); }
    if (kind === "pitches" && list.length) { const m = k => list.reduce((a, [p]) => a + p[k], 0) / list.length; this.strike(m(Q.P.top), m(Q.P.bot)); }
    this.cut = true; this.camera(0); this.draw();
  }
  /* The state at time t of the plate appearance. */
  at(t) {
    if (this.mode !== "play") return; this.t = clamp(t, 0, this.D); t = this.t; const { pl, F, men, seg } = this, Lb = this.side, s = seg.find(q => t < q.end) || seg[seg.length - 1], live = t >= this.tc, u = t - this.tc, S = Q.SPOT;
    this.batter.g.visible = this.bat.visible = true; this.zone.visible = !live || !F.ball;
    // pitcher and catcher
    const P = men[1], rh = pl.ph !== "L", arm = rh ? P.armR : P.armL, glove = rh ? P.armL : P.armR; P.put(0, 60.5 - (s && t > s.rel - 0.2 ? 3 * clamp((t - s.rel + 0.2) / 0.3, 0, 1) : 0)); P.run(0, false); P.g.position.y = 0.95; P.face(0, 0);
    if (s) { const w = clamp((t - s.a) / 0.75, 0, 1), k = clamp((t - s.rel + 0.35) / 0.42, 0, 1), lift = Math.sin(Math.PI * w) * (t < s.rel ? 1 : 0), leg = rh ? P.legL : P.legR; leg.rotation.x = -1.6 * lift - 0.45 * k * (t < s.end - 0.4 ? 1 : 0.3); arm.rotation.x = k ? -3.9 + 3.5 * ease(k) - 0.4 : -0.9 * w - 2.6 * w * w * (t > s.a + 0.4 ? 1 : 0.35); glove.rotation.x = -1.1 * (1 - k); }
    const C = men[2]; C.put(0, -5.2); C.face(0, 60); C.g.position.y = -1.35; C.legL.rotation.x = C.legR.rotation.x = -1.35; { const m = s ? (t > s.rel ? s.q.pos(9) : [0, 0, 2.4]) : [0, 0, 2.4]; C.reach(C.armL, clamp(m[0], -2, 2), -3.4, clamp(m[2], 1, 4.6)); C.armR.rotation.x = -0.6; }
    // batter
    const B = this.batter, sw = s && Q.swung(s.p), hitT = s ? s.hit : 0, k = sw ? clamp((t - hitT + 0.2) / 0.34, 0, 1) : 0, run0 = F.runs.find(r => r.from === 0), gone = live && run0 && u > run0.t;
    if (!gone) { B.put(Lb * 2.75, 0.4); B.run(0, false); B.g.rotation.y = Lb < 0 ? Math.PI / 2 : -Math.PI / 2; B.g.rotation.y += Lb * -0.9 * ease(k);
      // hands and bat: behind the shoulder, through the zone at contact, over the front shoulder
      const K = [[0, [-0.15, -0.95, 5.1], [-0.12, -0.45, 1]], [0.3, [0.2, -0.7, 4.4], [0.15, -1, 0.25]], [0.59, [0.95, 0.75, 3.35], [1, 0.12, -0.12]], [0.78, [0.5, 1.25, 4], [-0.1, 1, 0.25]], [1, [-0.35, 0.95, 5.1], [-0.8, -0.35, 0.7]]], i = Math.max(0, K.findIndex(q => q[0] >= k) - 1), u0 = clamp((k - K[i][0]) / (K[i + 1][0] - K[i][0]), 0, 1), mix = n => [0, 1, 2].map(j => K[i][n][j] + (K[i + 1][n][j] - K[i][n][j]) * u0), h = mix(1), d = mix(2), hx = Lb * 2.75 - Lb * h[0], hy = 0.4 + h[1];
      this.bat.position.copy(v3(hx, hy, h[2])); this.bat.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), v3(-Lb * d[0], d[1], d[2]).normalize()); B.reach(B.armL, hx, hy, h[2] + (Lb < 0 ? -0.05 : 0.15)); B.reach(B.armR, hx, hy, h[2] + (Lb < 0 ? 0.15 : -0.05)); B.legL.rotation.z = 0.16; B.legR.rotation.z = -0.16; }
    else { this.bat.position.set(0, -50, 0); B.legL.rotation.z = B.legR.rotation.z = 0; }
    // fielders
    const b = F.ball; for (let i = 3; i <= 9; i++) { const m = men[i]; let [x, y] = S[i], on = false; if (live && b) { if (i === F.who) { const e = b.pts[b.pts.length - 1], back = b.how === "hr" ? 1 - 8 / Math.hypot(e[1], e[2]) * (Math.hypot(e[1], e[2]) - b.wall + 8) / 8 : 1, w = clamp(u / Math.max(0.6, b.T * (b.how === "hr" ? 0.8 : 1)), 0, 1); x += (e[1] * back - x) * w; y += (e[2] * back - y) * w; on = w < 1; } else { const th = F.throws.find(q => q.at === i); if (th) { const w = clamp(u / Math.max(0.8, th.t), 0, 1); x += (th.to[0] - x) * w; y += (th.to[1] - y) * w; on = w < 1; } } }
      const px = m.g.position.x, pz = m.g.position.z; m.put(x, y); m.run(t + i, on); if (on && Math.hypot(m.g.position.x - px, m.g.position.z - pz) > 0.01) m.g.rotation.y = Math.atan2(m.g.position.x - px, m.g.position.z - pz); else { const c = this.ball.position; m.face(live ? c.x : 0, live ? -c.z : 0); } }
    if (live && b && F.who === 1) { const e = b.pts[b.pts.length - 1], w = clamp(u / Math.max(0.5, b.T), 0, 1); P.put(e[1] * w, 60.5 + (e[2] - 60.5) * w); P.run(t, w < 1); }
    if (live && b && F.who === 2) { const e = b.pts[b.pts.length - 1], w = clamp(u / Math.max(0.5, b.T), 0, 1); C.run(t, w < 1); C.put(e[1] * w, -5 + (e[2] + 5) * w); }
    // runners
    this.who = [{ id: pl.bt, o: B, on: true }]; let j = 0; const rest = pl.r.filter(r => r[1] > 0);
    rest.forEach(r => { const o = this.runners[j++], q = F.runs.find(e => e.id === r[0]); o.g.visible = true; let at = r[1], on = false; if (live && q && u > q.t && q.T > 0.1) { const w = clamp((u - q.t) / q.T, 0, 1); at = q.from + (q.to - q.from) * w; on = w < 1; if (w >= 1 && (q.to === 4 || q.out) && u > q.t + q.T + 0.7) o.g.visible = false; } this.step(o, at, on, t + j); this.who.push({ id: r[0], o, on: o.g.visible, r: true }); });
    for (; j < 3; j++) this.runners[j].g.visible = false;
    if (gone) { const w = clamp((u - run0.t) / run0.T, 0, 1), stop = run0.out && run0.stop && u > run0.stop + 0.6; this.step(B, run0.from + (run0.to - run0.from) * w, w < 1 && !(run0.stop && u > run0.stop), t); B.g.visible = !stop; }
    // ball
    let at = null; seg.forEach(q => q.tube.userData.cut(q === s || t >= q.end ? (t - q.rel) / (q.hit - q.rel) : 0)); seg.forEach(q => { q.tube.material.opacity = live && b ? 0.35 : q === s ? 0.95 : 0.4; });
    if (s && !live) at = t < s.rel ? (t > s.rel - 0.25 ? s.q.pos(0) : [0.3, 59.4, 4.6]) : s.q.pos((t - s.rel) / s.k); else if (b) { at = b.pos(u); for (const q of F.throws) if (u > q.t) { const w = clamp((u - q.t) / q.T, 0, 1); at = [0, 1, 2].map(i => q.from[i] + (q.to[i] - q.from[i]) * w); at[2] += Math.sin(Math.PI * w) * q.hop; } if (b.how === "field" && u > b.T && !F.throws.some(q => u > q.t)) at[2] = 4; } else if (s) { at = s.q.pos(9); if (live) for (const q of F.throws) if (u > q.t) { const w = clamp((u - q.t) / q.T, 0, 1); at = [0, 1, 2].map(i => q.from[i] + (q.to[i] - q.from[i]) * w); at[2] += Math.sin(Math.PI * w) * q.hop; } }
    if (this.way) this.way.userData.cut(live ? u / b.T : 0);
    this.ball.visible = this.halo.visible = this.drop.visible = !!at; if (at) { this.ball.position.copy(v3(...at)); this.halo.position.copy(this.ball.position); const d = this.eye.distanceTo(this.ball.position), z = live && b ? Math.max(1, d / 55) : 1; this.ball.scale.setScalar(z); this.halo.scale.setScalar(live && b ? Math.max(2, d / 22) : t >= (s ? s.rel : 0) ? 0.9 : 0.3); this.drop.position.copy(v3(at[0], at[1], 0.12)); this.drop.scale.setScalar(live && b ? Math.max(0.4, d / 130) : 0.16); this.drop.visible = !(b && live && Math.hypot(at[0], at[1]) > b.wall); }
    this.now = { s, live, u, count: s ? [s.p[Q.P.b], s.p[Q.P.s]] : [0, 0], n: s ? seg.indexOf(s) : 0, thrown: !!s && t >= s.rel, crossed: !!s && t >= s.hit, over: t >= this.D - 0.01 };
  }
  step(o, at, on, t) { const [x, y] = Q.along(clamp(at, 0, 4)), out = clamp(at % 1, 0, 1), bow = at >= 1 && at < 4 ? Math.sin(Math.PI * out) * 5 : 0, n = Math.hypot(x, y - 63.64) || 1; const px = o.g.position.x, pz = o.g.position.z; o.put(x + x / n * bow, y + (y - 63.64) / n * bow); if (on) { const dx = o.g.position.x - px, dz = o.g.position.z - pz; if (Math.hypot(dx, dz) > 1e-3) o.g.rotation.y = Math.atan2(dx, dz); } else o.face(0, 60); o.run(t, on); if (!on) o.g.position.y = 0.2; o.g.visible = true; }
  /* Where the camera wants to be. */
  camera(dt) {
    const eye = new T.Vector3(), look = new T.Vector3(); let fov = 40, tall = this.cam.aspect < 1.1; const n = this.now, m = this.mode, b = this.F && this.F.ball, v = this.view, inPlay = m === "play" && n.live && b, bp = this.ball.position;
    if (m === "pitches") { if (v === "catcher") { eye.set(0, 4.6, 14); look.set(0, 3.2, -30); fov = tall ? 38 : 30; } else if (v === "top") { eye.set(0, 62, -22); look.set(0, 2, -30); fov = tall ? 62 : 52; } else if (v === "side") { eye.set(56, 9, -29); look.set(0, 3.6, -29); fov = tall ? 72 : 48; } else { eye.set(this.side * 3, 5.8, 6); look.set(0, 3, -34); fov = tall ? 58 : 46; } }
    else if (m === "balls") { if (v === "top") { eye.set(0, 640, -130); look.set(0, 0, -170); fov = tall ? 62 : 44; } else { eye.set(0, 150, 215); look.set(0, 10, -170); fov = tall ? 66 : 48; } }
    else if (v === "top") { eye.set(0, 250, 105); look.set(0, 0, -120); fov = tall ? 72 : 52; if (inPlay && Math.hypot(bp.x, bp.z) > 200) { eye.set(0, 420, 130); look.set(0, 0, -190); } }
    else if (v === "batter") { eye.set(this.side * 2.1, 5.5, 2.4); look.set(0, 4.6, -54); fov = tall ? 58 : 46; if (inPlay) look.copy(bp).lerp(new T.Vector3(0, 6, -120), 0.25); }
    else if (v === "catcher" || (v === "auto" && !inPlay && !(n && n.live && this.F.runs.length))) { if (v === "auto") { if (this.t < this.lead - 0.35) { const w = ease(this.t / this.lead); eye.set(-26 + 10 * w, 34 - 6 * w, 62 - 4 * w); look.set(tall ? 2 : 4, 0, -52); fov = tall ? 74 : 50; } else { eye.set(this.side * -4.4, 6.6, 19); look.set(tall ? this.side * 2.2 : 0, 3.5, tall ? -20 : -34); fov = tall ? 42 : 27; } } else { eye.set(0, 3.3, 7.4); look.set(0, 3.6, -50); fov = tall ? 50 : 40; if (inPlay) { look.copy(bp).lerp(new T.Vector3(0, 6, -120), 0.25); fov += 8; } } }
    else if (inPlay) { const far = clamp(Math.hypot(bp.x, bp.z) / 330, 0, 1), hr = n.u > b.T + (b.how === "hr" ? 0.25 : 0.1) && this.F.T - b.T > 0.7, w = clamp(n.u / 0.9, 0, 1); if (hr) { eye.set(-58, 62, 92); look.set(4, 0, -46); fov = tall ? 72 : 50; } else { eye.set(-bp.x * 0.12, 16 + 34 * w + 16 * far, 40 + 38 * w); look.copy(bp).multiplyScalar(0.86).add(new T.Vector3(0, 0, -10 * (1 - far))); look.y = bp.y * 0.72; fov = (tall ? 56 : 46) - 15 * far; } }
    else { eye.set(-34, 34, 60); look.set(8, 0, -45); fov = tall ? 62 : 46; }
    if (this.yaw || this.pitch) { const o = eye.clone().sub(look), s = new T.Spherical().setFromVector3(o); s.theta += this.yaw; s.phi = clamp(s.phi - this.pitch, 0.08, 1.54); eye.copy(look).add(o.setFromSpherical(s)); if (eye.y < 1) eye.y = 1; }
    const key = `${m}${v}${inPlay ? (v === "auto" && eye.x === -58 ? 2 : 1) : 0}${m === "play" && v === "auto" && this.t < this.lead - 0.35 ? 1 : 0}`, k = this.cut || key !== this.key ? 1 : 1 - Math.exp(-dt * 5); this.key = key; this.cut = false; this.eye.lerp(eye, k); this.look.lerp(look, k); this.fov += (fov * this.zoom - this.fov) * k;
  }
  draw(dt = 1) { if (!this.mode) return; this.camera(dt); const c = this.cam, e = this.eye, d = Math.hypot(e.x, e.z), w = Q.fence(this.f, Math.atan2(e.x, -e.z)); if (d > w - 2) e.y = Math.max(e.y, Q.WALL + 9 + (d - w) * (d - w > 105 ? 0.78 : 0.55)); c.position.copy(e); c.fov = clamp(this.fov, 8, 95); c.lookAt(this.look); c.updateProjectionMatrix(); const bat = this.bat.visible, near = Math.hypot(this.eye.x - this.batter.g.position.x, this.eye.z - this.batter.g.position.z) < 3.4; const vis = this.batter.g.visible; if (near && this.mode === "play") { this.batter.g.visible = false; this.bat.visible = false; } const cat = this.men[2].g.visible; if (this.view === "catcher" && this.mode === "play" && !(this.now.live && this.F.ball)) this.men[2].g.visible = false; this.r.render(this.s, c); this.batter.g.visible = vis; this.bat.visible = bat; this.men[2].g.visible = cat; if (this.after) this.after(); }
  /* Screen place of a point above a figure, or null when it is behind the camera. */
  spot(o, up = 7.6) { const p = o.g.position.clone(); p.y += up * o.g.scale.x; const d = this.eye.distanceTo(p); p.project(this.cam); return p.z > 1 || Math.abs(p.x) > 1.05 || Math.abs(p.y) > 1.05 ? null : [(p.x + 1) / 2 * this.host.clientWidth, (1 - p.y) / 2 * this.host.clientHeight, d]; }
}
const Q_PLATE = 17 / 12;
