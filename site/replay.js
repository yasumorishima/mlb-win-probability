/* The 3D player: a ballpark with scoreboard, names and captions, and the buttons under it. One WebGL canvas serves every page. */
import { Stadium, COLORS } from "./scene.js";
const esc = s => window.Charts.esc(s), BLUE = "#dfe6f2";
let S = null, stop = () => {};
export { COLORS };

function stadium(host) { if (S) S.move(host); else S = new Stadium(host); return S; }
export function close() { stop(); stop = () => {}; }

/* Buttons for where to look from; dragging turns the view, too. */
function cameras(box, opts, x, set) {
  box.innerHTML = `<span>${esc(x.cam)}</span>${opts.map(([k, t], i) => `<button type="button" data-cam="${k}" class="${i ? "" : "on"}" aria-pressed="${!i}">${esc(t)}</button>`).join("")}<button type="button" data-zoom="0.8" aria-label="${esc(x.zin)}">＋</button><button type="button" data-zoom="1.25" aria-label="${esc(x.zout)}">－</button>`;
  box.addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; if (b.dataset.zoom) return S.closer(Number(b.dataset.zoom)); box.querySelectorAll("[data-cam]").forEach(q => { q.classList.toggle("on", q === b); q.setAttribute("aria-pressed", q === b); }); S.view = b.dataset.cam; S.yaw = S.pitch = 0; S.zoom = 1; set(); });
}

/* o: {badge(box, i, over): something of the site's own on the picture, told when the play is decided; plays, field, list (indexes), at, x (texts), names(pl), colors(pl), short(id), flag(team), game, auto, all, onScene(i), say(pl)} */
export function mount(host, o) {
  close(); const { x } = o;
  host.innerHTML = `<div class="view">${o.poster ? `<img class="poster" src="${esc(o.poster)}" alt="">` : ""}<div class="hud"><div class="sb"></div>${o.badge ? `<div class="bd"></div>` : ""}<div class="tags" aria-hidden="true"></div><div class="cap"></div><button type="button" class="go" aria-label="${esc(x.play)}"><i></i></button></div></div>
    <div class="ctl"><button type="button" data-c="prev" aria-label="${esc(x.prev)}">⏮</button><button type="button" data-c="play" class="pp"></button><button type="button" data-c="next" aria-label="${esc(x.next)}">⏭</button><input type="range" min="0" max="1000" value="0" aria-label="${esc(x.seek)}"><button type="button" data-c="slow" aria-pressed="false">${esc(x.slow)}</button><button type="button" data-c="all" aria-pressed="false">${esc(x.allp)}</button></div><div class="cams"></div>`;
  const $ = s => host.querySelector(s), view = $(".view"), cap = $(".cap"), sb = $(".sb"), tags = $(".tags"), go = $(".go"), bar = $("input"), pp = $(".pp");
  let i = o.at, on = false, slow = false, all = !!o.all, auto = !!o.auto, raf = 0, prev = 0, wait = 0, seen = true, dead = false, pl, st, capKey = "", sbKey = "", ms = 16, frames = 0;
  try { stadium(view); } catch (e) { host.classList.add("no3d"); view.innerHTML = `<div class="flat"></div>`; $(".ctl").remove(); $(".cams").remove(); const show = k => { const p = o.plays[k], s = o.say(p); view.firstChild.innerHTML = `${window.Charts.mini(p, o.field)}<div><p>${esc(s.when)} ${esc(s.bases)}</p><p><b>${esc(s.result)}</b></p><p>${esc(s.score)}</p><p>${esc(s.ball)}</p><p class="small muted">${esc(x.no3d)}</p></div>`; o.onScene(k, true); }; show(i); return { show, auto() {}, list() {}, at: () => i }; }
  S.view = "auto";
  const lamp = (n, k, c) => Array.from({ length: k }, (_, j) => `<i class="${j < n ? c : ""}"></i>`).join("");
  function board() {
    const n = S.now, over = n.live && n.u >= (S.F.ball ? Math.max(0.3, ...S.F.runs.filter(r => r.to === 4 && !r.out).map(r => Math.min(r.t + r.T, S.F.T - 0.5))) : 0.6), s = over ? pl.s : st.now, on1 = over ? pl.r.map(r => r[2]) : pl.r.map(r => r[1]), out = pl.o + (over ? pl.r.filter(r => r[2] === 0).length : 0), k = [s, on1, out, n.count, over].join("|"); if (k === sbKey) return; sbKey = k; if (o.badge) o.badge($(".bd"), i, over);
    const b = q => `<path class="${on1.includes(q) ? "on" : ""}" d="${{ 1: "M27 16l6 6-6 6-6-6z", 2: "M18 7l6 6-6 6-6-6z", 3: "M9 16l6 6-6 6-6-6z" }[q]}"/>`;
    sb.innerHTML = `<div class="tm">${[o.game.away, o.game.home].map((t, j) => `<span class="${j === pl.b ? "bat" : ""}">${o.flag(t)}<b>${esc(o.team(t))}</b><strong>${s[j]}</strong></span>`).join("")}</div><div class="inn"><b>${esc(Story.inning(pl, x.ja))}</b><svg viewBox="0 0 36 32" role="img" aria-label="${esc(Story.bases(on1.filter(q => q > 0 && q < 4).sort(), x.ja))}">${b(1)}${b(2)}${b(3)}</svg></div><div class="bso"><span>${esc(x.b)}${lamp(over ? 0 : n.count[0], 3, "g")}</span><span>${esc(x.s)}${lamp(over ? 0 : n.count[1], 2, "y")}</span><span>${esc(x.o)}${lamp(Math.min(3, out), out > 2 ? 3 : 2, "r")}</span></div>`;
  }
  function caption() {
    const n = S.now, p = n.s && n.s.p, scored = pl.s0.join() !== pl.s.join(), k = !S.ps.length ? "e" : S.t < S.lead - 0.35 && !n.over ? "a" : n.live ? (n.over || n.u > S.F.T * 0.55 ? "e" : "d") : n.crossed && n.n < S.seg.length - 1 ? `c${n.n}` : `b${n.n}${n.thrown ? 1 : 0}`;
    if (k === capKey) return; capKey = k; const c = p && COLORS[p[0]];
    cap.innerHTML = k === "a" ? `<b>${esc(st.when)}　${esc(st.bases)}</b><span>${esc(st.chance)}</span>${o.field.n ? `<small class="at">📍 ${esc(x.ja ? o.field.ja : o.field.n)}</small>` : ""}` : k === "d" ? `<b class="res">${esc(st.result)}</b><span>${esc(st.ball)}</span>` : k === "e" ? `<b class="res">${esc(st.result)}</b>${scored ? `<strong>${esc(st.score)}</strong>` : ""}${n.over ? `<small>${esc(st.term)}</small>` : `<span>${esc(st.ball)}</span>`}` : k[0] === "c" ? `<b>${esc(st.call(p))}</b><span>${esc(st.pitch(p))}</span>` : n.thrown ? `<b><i class="dot" style="background:${c}"></i>${esc(st.pitch(p))}</b>` : `<span>${esc(st.duel)}</span>`;
  }
  function label() {
    const n = S.now, wide = S.t < S.lead - 0.35 || n.live, out = [];
    if (wide && (S.view === "auto" || S.view === "top")) { for (const w of S.who || []) if (w.on && w.o.g.visible) out.push([w.o, `${w.r ? x.run : x.bat} ${o.short(w.id)}`, w.r ? "r" : "b"]); if (!n.live) out.push([S.men[1], `${x.pit} ${o.short(pl.p)}`, "p"]); if (n.live && S.F.ball && S.F.who > 1) out.push([S.men[S.F.who], x.pos[S.F.who], "f"]); }
    const used = []; tags.innerHTML = out.map(([f, t, c]) => { const q = S.spot(f); if (!q) return ""; let y = q[1]; while (used.some(u => Math.abs(u[0] - q[0]) < 90 && Math.abs(u[1] - y) < 20)) y -= 21; used.push([q[0], y]); return `<span class="${c}" style="transform:translate(-50%,-100%) translate(${q[0].toFixed(1)}px,${y.toFixed(1)}px)">${esc(t)}</span>`; }).join("");
  }
  S.after = () => { board(); caption(); label(); };
  const ui = () => { pp.textContent = on ? "⏸" : "▶"; pp.setAttribute("aria-label", on ? x.pause : x.play); go.hidden = on || S.t > 0.05; host.classList.toggle("on", on); };
  function load(k, start) { i = k; pl = o.plays[k]; st = o.say(pl); capKey = sbKey = ""; const from = all ? 0 : Math.max(0, pl.ps.length - 1); S.load(pl, o.field, o.colors(pl), from); wait = 0; S.draw(1); bar.value = 0; const im = $(".poster"); if (im && start) im.remove(); host.querySelector('[data-c="all"]').hidden = pl.ps.length < 2; host.querySelector('[data-c="prev"]').disabled = o.list.indexOf(k) <= 0; host.querySelector('[data-c="next"]').disabled = o.list.indexOf(k) >= o.list.length - 1 && o.list.includes(k); o.onScene(k, start); run(start); }
  const step = d => { const j = o.list.indexOf(i), k = j < 0 ? o.list.find(q => (d > 0 ? q > i : true)) : o.list[j + d]; if (k != null) load(k, true); };
  function tick(now) {
    raf = 0; if (dead || !on) return; const dt = Math.min(0.1, (now - prev) / 1000 || 0); prev = now;
    if (seen) { const im = $(".poster"); if (im) im.remove(); S.at(S.t + dt * (slow ? 0.35 : 1)); S.draw(dt); bar.value = Math.round(1000 * S.t / S.D);
      // a slow device gets fewer pixels
      ms += (dt * 1000 - ms) * 0.05; if (++frames === 90 && ms > 40 && S.r.getPixelRatio() > 1) { S.r.setPixelRatio(1); S.size(); }
      if (S.t >= S.D) { wait += dt; const more = o.list.indexOf(i) < o.list.length - 1; if (!auto || !more) { run(false); return; } if (wait > 3.4) { step(1); return; } } }
    raf = requestAnimationFrame(tick);
  }
  function run(v) { on = v; prev = performance.now(); if (on && S.t >= S.D) { S.at(0); S.cut = true; wait = 0; capKey = ""; } ui(); if (on && !raf) raf = requestAnimationFrame(tick); }
  host.querySelector(".ctl").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; const c = b.dataset.c; if (c === "play") run(!on); else if (c === "prev") step(-1); else if (c === "next") step(1); else if (c === "slow") { slow = !slow; b.classList.toggle("on", slow); b.setAttribute("aria-pressed", slow); } else { all = !all; b.classList.toggle("on", all); b.setAttribute("aria-pressed", all); load(i, true); } });
  go.addEventListener("click", () => run(true)); bar.addEventListener("input", () => { run(false); S.at(bar.value / 1000 * S.D); S.cut = true; S.draw(1); const im = $(".poster"); if (im) im.remove(); ui(); });
  cameras($(".cams"), [["auto", x.c_auto], ["batter", x.c_bat], ["catcher", x.c_cat], ["top", x.c_top]], x, () => { S.cut = true; S.draw(1); });
  const io = new IntersectionObserver(e => { seen = e[0].isIntersecting; }, { threshold: 0.15 }); io.observe(view);
  stop = () => { dead = true; on = false; cancelAnimationFrame(raf); io.disconnect(); if (S) S.after = null; };
  load(i, !!o.play);
  return { show: (k, v) => load(k, v !== false), auto: v => { auto = v; }, list: l => { o.list = l; load(i, on); }, at: () => i, playing: () => on };
}

/* Many paths at once. o: {kind: "pitches" | "balls", list, field, side, x, cams} */
export function paths(host, o) {
  close(); host.innerHTML = `<div class="view"></div><div class="cams"></div>`;
  try { stadium(host.firstChild); } catch (e) { host.innerHTML = ""; return null; }
  S.after = null; S.view = o.cams[0][0]; cameras(host.lastChild, o.cams, o.x, () => { S.cut = true; S.draw(1); }); S.paths(o.kind, o.list, o.field, o.side); stop = () => {};
  return { set: list => { S.paths(o.kind, list, o.field, o.side); } };
}
export const debug = () => S;
