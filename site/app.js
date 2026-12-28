/* MLB win probability — static site (GitHub Pages).
 * Every number is computed ahead of time by site_build/ (Python; tests/test_site_data.py) and only looked up here.
 * Data: data/scenes.json, data/index/*.json, data/games/<season>/<pk>.json.gz, data/calc/*.json.gz.
 * 3D: replay.js (player) and scene.js (ballpark), loaded when a page needs them; the plays come from the MLB Stats API (feed.js).
 * Address: #home, #review[/<date>[/<team id>]] (calendar and the games of that day), #review/<pk>/<plate appearance>[/s] and #calc/<inning.half.outs.runners.diff.balls.strikes.length.extra>. */
"use strict";
const { esc, sg } = WPCharts, L = WPLogic;
let LANG = "JA";
const shotAt = f => `shots/${document.documentElement.dataset.theme === "light" ? "day/" : ""}${f}.jpg`; // the pictures follow the page: day game on the light one
addEventListener("themechange", () => document.querySelectorAll('img[src^="shots/"]').forEach(i => { i.src = shotAt(i.getAttribute("src").split("/").pop().replace(".jpg", "")); }));
try { LANG = localStorage.getItem("wp_lang") === "EN" ? "EN" : "JA"; } catch (e) { /* storage blocked */ }
const JA = () => LANG === "JA", X = () => TXT[LANG];
const $ = s => document.querySelector(s);
function el(html) { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; }
const pc = (p, final) => `${L.pct(p, final)}%`;       // a game's win probability (never 0% or 100% before the end)
const pr = p => `${Math.round(100 * p)}%`;            // any other probability
const nick = n => /(White Sox|Red Sox|Blue Jays|\S+)$/.exec(n)[0];
const tname = (id, name) => (JA() ? TEAM_JA[id] || name : nick(name));
const pname = n => (JA() && PLAYER_JA[n]) || n || X().unknown;
const NAMES = new RegExp(Object.keys(PLAYER_JA).sort((a, b) => b.length - a.length).join("|"), "g");
const jn = s => (JA() ? String(s).replace(NAMES, n => PLAYER_JA[n]) : String(s));
const decName = d => (JA() ? DEC_JA : DEC_EN)[d] || d;
function evName(e) {
  if (!e) return "";
  if (!JA()) return EVENT_EN[e] || e;
  if (EVENT_JA[e]) return EVENT_JA[e];
  for (const [k, v] of [["Caught Stealing", "盗塁死"], ["Pickoff", "牽制死"], ["Stolen Base", "盗塁"], ["Wild Pitch", "暴投"], ["Passed Ball", "捕逸"]]) if (e.includes(k)) return v;
  return e;
}
const innText = (i, h) => (JA() ? `${i}回${h === "t" ? "表" : "裏"}` : `${h === "t" ? "top" : "bottom"} of the ${ord(i)}`);
const innShort = (i, h) => (JA() ? `${i}回${h === "t" ? "表" : "裏"}` : `${h === "t" ? "Top" : "Bottom"} ${i}`);
const ord = n => n + (n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th");
function baseText(r) {
  const on = [0, 1, 2].filter(j => r[j]);
  if (JA()) return !on.length ? "走者なし" : on.length === 3 ? "満塁" : on.map(j => "一二三"[j]).join("") + "塁";
  return !on.length ? "bases empty" : on.length === 3 ? "bases loaded" : `runner${on.length > 1 ? "s" : ""} on ${on.map(j => ["1st", "2nd", "3rd"][j]).join(" and ")}`;
}
const outText = o => (JA() ? (o ? `${o}死` : "無死") : `${o} out`);
const sitText = t => `${outText(t.o)}${JA() ? "" : ", "}${baseText(t.r)}`;
function dateText(s, year) {
  const d = new Date(`${s}T00:00:00Z`);
  return JA() ? `${year ? `${d.getUTCFullYear()}年` : ""}${d.getUTCMonth() + 1}月${d.getUTCDate()}日（${"日月火水木金土"[d.getUTCDay()]}）`
    : d.toLocaleDateString("en-US", Object.assign({ timeZone: "UTC", weekday: "short", month: "short", day: "numeric" }, year ? { year: "numeric" } : {}));
}

// ---------- data ----------
const cache = new Map();
function getJSON(url) {
  if (cache.has(url)) return cache.get(url);
  const p = (async () => {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    const buf = new Uint8Array(await r.arrayBuffer());
    if (buf[0] !== 0x1f || buf[1] !== 0x8b) return JSON.parse(new TextDecoder().decode(buf));   // the server already decoded it
    return JSON.parse(await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).text());
  })();
  cache.set(url, p);
  p.catch(() => cache.delete(url));
  return p;
}

// ---------- state and address ----------
const S = { view: "home", find: "date", list: "big", ask: false, first: false, only: null, top: null, season: null, date: null, team: null, pk: null, k: null, tab: 0, game: null, lost: false, open: new Set() };
const CS = { inning: 9, half: 1, outs: 1, r: [1, 0, 0], diff: -1, balls: 0, strikes: 0, sched: 9, xr: 1 };
function hash() {
  if (S.view === "calc") return "#calc/" + [CS.inning, CS.half, CS.outs, CS.r[0] + 2 * CS.r[1] + 4 * CS.r[2], CS.diff, CS.balls, CS.strikes, CS.sched, CS.xr].join(".");
  if (S.view === "home") return "#home";
  return S.pk ? `#review/${S.pk}/${S.k ?? ""}${S.tab ? "/s" : ""}` : listHash();
}
const listHash = () => (S.date && (S.only || S.date !== S.top) ? `#review/${S.date}${S.only ? `/${S.only}` : ""}` : "#review");   // the calendar; the newest day needs no date
function keep(push) { const h = hash(); if (location.hash !== h) history[push ? "pushState" : "replaceState"](null, "", h); }
function readHash() {
  const p = location.hash.replace(/^#/, "").split("/");
  S.view = p[0] === "calc" || p[0] === "review" ? p[0] : "home";
  if (S.view === "home") return;
  if (S.view === "review") {
    S.first = false;
    if (!/^\d+$/.test(p[1] || "")) {                               // a day (and one team), or the newest day
      const d = /^(\d{4})-\d\d-\d\d$/.exec(p[1] || "");
      Object.assign(S, { pk: null, k: null, tab: 0, ask: false, season: d ? +d[1] : null, date: d ? d[0] : null, only: d && /^\d+$/.test(p[2] || "") ? +p[2] : null });
      return;
    }
    S.pk = /^\d+$/.test(p[1] || "") ? +p[1] : null; S.k = /^\d+$/.test(p[2] || "") ? +p[2] : null; S.tab = p[3] === "s" ? 1 : 0; S.ask = S.k != null && !S.tab;   // a moment asked for starts by itself
    return;
  }
  const v = (p[1] || "").split(".").map(Number), lim = [[1, 20], [0, 1], [0, 2], [0, 7], [-10, 10], [0, 3], [0, 2], [7, 9], [0, 1]];
  if (v.length === 9 && v.every((n, j) => Number.isInteger(n) && n >= lim[j][0] && n <= lim[j][1]) && v[7] !== 8)
    Object.assign(CS, { inning: v[0], half: v[1], outs: v[2], r: [v[3] & 1, v[3] >> 1 & 1, v[3] >> 2 & 1], diff: v[4], balls: v[5], strikes: v[6], sched: v[7], xr: v[8] });
}

function chrome() {
  const x = X();
  document.documentElement.lang = JA() ? "ja" : "en";
  document.title = x.title;
  $("#title").textContent = x.title;
  for (const v of ["home", "review", "calc"]) {
    const a = $(`#nav-${v}`); a.textContent = x[`nav_${v}`]; a.classList.toggle("on", S.view === v);
    if (S.view === v) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
  document.querySelectorAll(".lang button").forEach(b => { b.classList.toggle("on", b.dataset.lang === LANG); b.hidden = b.dataset.lang === LANG; });   // one button: the other language
  $("#footer").innerHTML = `<b>${esc(x.title)}</b> ${esc(x.tag)}<br>${x.footer}`;
}
let turn = 0;
async function render(push = false) {
  if (CLOSE) CLOSE();
  PLAYER = null; AUTO = false;
  const me = ++turn, f = document.activeElement && document.activeElement.id;
  chrome();
  try {
    await { calc: renderCalc, review: renderReview, home: renderHome }[S.view](me);
    if (me !== turn) return;
    keep(push);
    if (f && document.getElementById(f)) document.getElementById(f).focus({ preventScroll: true });
  } catch (e) {
    if (me !== turn) return;
    console.warn(e);
    const b = el(`<div class="alert"><p>${esc(X().failed)}</p><button type="button" class="b">${esc(X().retry)}</button></div>`);
    b.querySelector("button").onclick = () => render();
    $("#app").replaceChildren(b);
  }
}
const seg = (id, names, on, label) => `<span class="seg" id="${id}" role="group" aria-label="${esc(label)}">${names.map((n, i) => `<button type="button" data-i="${i}" class="${i === on ? "on" : ""}" aria-pressed="${i === on}">${esc(n)}</button>`).join("")}</span>`;
const options = (rows, cur) => rows.map(([v, n]) => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(n)}</option>`).join("");

// ---------- 3D ----------
let CLOSE = null, PLAYER = null, AUTO = false;                    // the player of this page; playing one moment after another
const FEEDS = new Map();
function feed(pk) { if (!FEEDS.has(pk)) { const p = Feed.get(pk); FEEDS.set(pk, p); p.catch(() => FEEDS.delete(pk)); } return FEEDS.get(pk); }
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const last = n => { const a = n.split(JA() ? /[・ ]/ : " "); return a.length > 1 && /^(Jr\.?|II|III)$/.test(a[a.length - 1]) ? a[a.length - 2] : a[a.length - 1]; };
/* o: pk, sides {away: {id, name}, home: ...}, wp(plate appearance) -> {side, a, b, from, to}; the rest goes to the player (replay.js) */
async function stage3d(host, me, o) {
  const [R, d] = await Promise.all([import("./replay.js"), feed(o.pk)]);
  if (me !== turn || !host.isConnected) return null;
  CLOSE = R.close;
  const s = ["away", "home"], nm = i => tname(o.sides[s[i]].id, o.sides[s[i]].name), who = id => pname(d.n[id]);
  const kit = i => { const c = KIT[o.sides[s[i]].id] || ["#6b7280", "#333", ""]; return i ? ["#f3f4f7", "#e6e8ed", c[1]] : [c[0], "#c9ccd3", c[1]]; };
  const badge = (box, i, over) => { const w = o.wp(i); if (!w) { box.innerHTML = ""; return; }
    const p = over ? w.to : w.from, key = `${i}`;
    if (box.dataset.i !== key) { box.dataset.i = key; box.innerHTML = `<span></span><b></b><i><i></i></i>`; box.className = `bd ${w.side}`; }
    box.children[0].textContent = JA() ? `${nm(w.side === "home" ? 1 : 0)}の勝率` : `${nm(w.side === "home" ? 1 : 0)} win`;
    box.children[1].innerHTML = over ? `<small>${w.a} →</small> ${w.b}` : w.a; box.children[2].firstChild.style.width = `${100 * p}%`; };
  return R.mount(host, { plays: d.p, field: d.f, game: { away: 0, home: 1 }, x: X().v, team: nm, flag: i => `<i class="sw ${s[i]}"></i>`, short: id => last(who(id)), colors: pl => ({ bat: kit(pl.b), field: kit(1 - pl.b) }), badge,
    say: pl => Story.of(pl, { ja: JA(), team: nm(pl.b), other: nm(1 - pl.b), player: who, pitchName: c => (PITCHES[c] || ["投球", "Pitch"])[JA() ? 0 : 1], event: o.event ? o.event(d.p.indexOf(pl)) : "" }), onScene: () => {}, ...o.player });
}

// ---------- first page ----------
const cap = (id, name) => { const c = KIT[id] || ["#6b7280", "#333", ""]; return `<span class="cap3" style="--c:${c[0]};--d:${c[1]}"><i>${esc(c[2])}</i></span><b>${esc(tname(id, name))}</b>`; };
async function renderHome(me) {
  const x = X(), app = $("#app"), k = JA() ? "ja" : "en";
  if (!app.firstElementChild) app.innerHTML = `<p class="muted">${esc(x.loading)}</p>`;
  const [sc, meta] = await Promise.all([getJSON("data/scenes.json"), getJSON("data/index/seasons.json")]), idx = await getJSON(`data/index/${meta.seasons[0]}.json`);
  if (me !== turn) return;
  const teams = new Map(); for (const g of idx) { teams.set(g.hid, g.hn); teams.set(g.aid, g.an); }
  const n = Object.values(meta.games).reduce((a, b) => a + b, 0), hero = sc[0], shot = s => shotAt(`${s.pk}-${s.k}`), href = s => `#review/${s.pk}/${s.k}`, tm = s => tname(s[s.side].id, s[s.side].name);
  const wp = s => ({ side: s.side, from: s.from, to: s.to, a: pc(s.from), b: pc(s.to, s.end) });
  app.replaceChildren(el(`<div class="home">
    <section class="hero"><p class="kick">${esc(x.hero_k)}</p><h1>${esc(x.hero_h)}</h1><p class="lead">${esc(x.hero_p)}</p>
      <div class="stage" id="stage"><div class="view"><img class="poster" src="${shot(hero)}" alt="${esc(hero[k])}"></div></div>
      <p class="what"><b>${esc(hero[k])}</b><span>${esc(hero[`${k}2`])}</span></p><p class="acts"><a class="b main" href="${href(hero)}">${esc(x.hero_go)}</a></p></section>
    <section class="card wp"><h2>${esc(x.wp_h)}</h2><p>${esc(x.wp_t)}</p></section>
    <section><h2>${esc(x.sc_h)}</h2><p class="ink2">${esc(x.sc_t)}</p><div class="shots">${sc.map(s => { const w = wp(s); return `<a href="${href(s)}"><span class="im"><img src="${shot(s)}" alt="" loading="lazy" width="640" height="360"><i></i></span><b>${esc(s[k])}</b><small>${esc(s[`${k}2`])}</small><span class="chg ${s.side}"><i><i style="left:${100 * s.from}%;width:${100 * (s.to - s.from)}%"></i></i><span>${x.tile(esc(tm(s)), w.a, w.b)}</span></span></a>`; }).join("")}</div></section>
    <section><h2>${esc(x.find_h)}</h2><p class="ink2">${esc(x.find_t(n.toLocaleString("en-US")))}</p><div class="wall">${[...teams].sort((a, b) => tname(...a).localeCompare(tname(...b), JA() ? "ja" : "en")).map(([id, nme]) => `<button type="button" data-team="${id}">${cap(id, nme)}</button>`).join("")}</div>
      <p class="acts"><button type="button" class="b main" id="newest">${esc(x.find_new)}</button><button type="button" class="b" id="byday">${esc(x.find_day)}</button></p></section>
    ${how3d()}</div>`));
  const go = o => { Object.assign(S, { view: "review", season: meta.seasons[0], date: null, pk: null, k: null, tab: 0, first: false, only: null }, o); render(true); scrollTo(0, 0); };
  app.querySelectorAll("[data-team]").forEach(b => b.onclick = () => go({ only: +b.dataset.team }));
  $("#newest").onclick = () => go({ find: "date", first: true });
  $("#byday").onclick = () => go({});
  stage3d($("#stage"), me, { pk: hero.pk, sides: hero, wp: () => wp(hero), player: { at: hero.ab, list: [hero.ab], poster: shot(hero) } }).catch(e => { console.warn(e); if (me === turn) $("#stage").append(el(`<p class="muted small">${esc(x.no_feed)}</p>`)); });
}
const how3d = () => `<details class="d3"><summary><b>${esc(X().d3h)}</b></summary><dl>${X().d3how.map(([t, d]) => `<dt>${esc(t)}</dt><dd>${esc(d)}</dd>`).join("")}</dl></details>`;

// ---------- look-back: finding a game ----------
async function renderReview(me) {
  const x = X(), app = $("#app");
  if (!app.querySelector("#gamebox, #cal")) app.innerHTML = `<p class="muted">${esc(x.loading)}</p>`;
  const all = (await getJSON("data/index/seasons.json")).seasons;
  if (!all.includes(S.season)) { S.season = all[0]; if (!S.pk) S.date = null; }
  let idx = await getJSON(`data/index/${S.season}.json`);
  if (S.pk && !idx.some(g => g.pk === S.pk)) {                    // a game from the address: find its season
    let hit = null;
    for (const s of all) { const ix = await getJSON(`data/index/${s}.json`); if (ix.some(g => g.pk === S.pk)) { hit = s; idx = ix; break; } }
    if (hit) S.season = hit; else { S.lost = true; S.pk = null; S.k = null; S.tab = 0; }
  }
  if (me !== turn) return;
  const teams = new Map();
  for (const g of idx) { teams.set(g.hid, g.hn); teams.set(g.aid, g.an); }
  if (S.season === all[0]) S.top = idx[0].date;
  if (!S.pk && !S.first) return drawFind(app, all, idx, teams);
  S.first = false;
  const cur = idx.find(g => g.pk === S.pk);
  if (cur) { S.date = cur.date; if (S.team !== cur.hid && S.team !== cur.aid) S.team = cur.hid; }
  const dates = [...new Set(idx.map(g => g.date))];               // newest first
  if (!dates.includes(S.date)) S.date = dates[0];
  if (!teams.has(S.team)) S.team = idx[0].hid;
  const pool = idx.filter(g => (S.find === "date" ? g.date === S.date : g.hid === S.team || g.aid === S.team));
  if (!pool.some(g => g.pk === S.pk)) { S.pk = pool[0].pk; S.k = null; S.tab = 0; }
  const sel = pool.find(g => g.pk === S.pk); S.date = sel.date; if (S.only !== sel.hid && S.only !== sel.aid) S.only = null;
  const di = dates.indexOf(S.date), byDate = S.find === "date";
  const label = g => {
    if (byDate) return `${tname(g.aid, g.an)} ${g.as} - ${g.hs} ${tname(g.hid, g.hn)}`;
    const h = g.hid === S.team, own = h ? g.hs : g.as, opp = h ? g.as : g.hs, o = h ? tname(g.aid, g.an) : tname(g.hid, g.hn);
    return `${dateText(g.date)} ${own > opp ? x.win : own < opp ? x.loss : x.draw} ${own} - ${opp} ${JA() ? "対" : h ? "vs " : "at "}${o}`;
  };
  const root = el(`<div>
    <p class="back"><a href="${listHash()}">‹ ${esc(x.f_back(dateText(S.date)))}</a></p>
    <div class="find">
      <select id="season" aria-label="${esc(x.season)}">${options(all.map(s => [s, x.year(s)]), S.season)}</select>
      ${byDate ? `<span class="step"><button type="button" class="b" id="older" aria-label="${esc(x.older)}" ${di < dates.length - 1 ? "" : "disabled"}>‹</button><select id="date" aria-label="${esc(x.date)}">${options(dates.map(d => [d, dateText(d)]), S.date)}</select><button type="button" class="b" id="newer" aria-label="${esc(x.newer)}" ${di > 0 ? "" : "disabled"}>›</button></span>`
        : `<select id="team" aria-label="${esc(x.team)}">${options([...teams].map(([id, n]) => [id, tname(id, n)]).sort((a, b) => a[1].localeCompare(b[1], JA() ? "ja" : "en")), S.team)}</select>`}
      <select id="game" aria-label="${esc(x.game)}">${options(pool.map(g => [g.pk, label(g)]), S.pk)}</select>
      <button type="button" class="linkb" id="how">${esc(byDate ? x.by_team : x.by_date)}</button>
    </div><div id="gamebox"><p class="muted">${esc(x.loading)}</p></div></div>`);
  const go = o => { Object.assign(S, { pk: null, k: null, tab: 0, list: "big", ask: false, first: true }, o); render(true); };
  const on = (id, f) => { const n = root.querySelector(id); if (n) n[n.tagName === "BUTTON" ? "onclick" : "onchange"] = () => f(n.value); };
  on("#season", v => go({ season: +v, date: null }));
  on("#date", v => go({ date: v }));
  on("#older", () => go({ date: dates[di + 1] }));
  on("#newer", () => go({ date: dates[di - 1] }));
  on("#team", v => go({ team: +v }));
  on("#game", v => go({ pk: +v }));
  on("#how", () => { S.find = byDate ? "team" : "date"; render(); });
  app.replaceChildren(root);
  const g = await getJSON(`data/games/${S.season}/${S.pk}.json.gz`);
  if (me !== turn) return;
  S.game = g;
  if (S.k == null || S.k >= g.tl.length) S.k = L.story(g).top ? L.story(g).top.k : 0;
  drawGame(root.querySelector("#gamebox"), idx.find(q => q.pk === S.pk).type);
}

// ---------- look-back: the calendar and the games of a day ----------
const sw = id => `<i class="sw" style="background:${(KIT[id] || ["#6b7280"])[0]}"></i>`;
function gameRow(g) {
  const w = g.hs > g.as ? "home" : g.hs < g.as ? "away" : "", side = (s, id, name, n) => { const t = tname(id, name);
    return `<span class="gt ${s} ${w && w !== s ? "l" : "w"}">${sw(id)}<span class="${JA() && t.length > 9 ? "long" : ""}">${esc(t)}</span><b>${n}</b></span>`; };
  return `<a class="gm" href="#review/${g.pk}">${side("away", g.aid, g.an, g.as)}<i class="ds">-</i>${side("home", g.hid, g.hn, g.hs)}</a>`;
}
function drawFind(app, all, idx, teams) {
  const x = X(), only = teams.has(S.only) ? S.only : (S.only = null), mine = only ? idx.filter(g => g.hid === only || g.aid === only) : idx;
  const days = [...new Set(mine.map(g => g.date))];                // newest first, like the index
  if (!days.includes(S.date)) S.date = (S.date && days.find(d => d <= S.date)) || (S.date ? days[days.length - 1] : days[0]);
  const ym = S.date.slice(0, 7), y = +ym.slice(0, 4), m = +ym.slice(5), months = [...new Set(days.map(d => d.slice(0, 7)))], mi = months.indexOf(ym), si = all.indexOf(S.season);
  const tn = only && tname(only, teams.get(only)), lead = new Date(Date.UTC(y, m - 1, 1)).getUTCDay(), len = new Date(Date.UTC(y, m, 0)).getUTCDate();
  const cells = Array.from({ length: len }, (_, i) => { const d = `${ym}-${String(i + 1).padStart(2, "0")}`;
    return days.includes(d) ? `<button type="button" id="d-${d}" data-d="${d}" aria-label="${esc(dateText(d))}" aria-pressed="${d === S.date}" class="${d === S.date ? "on" : ""}">${i + 1}</button>` : `<span class="nd">${i + 1}</span>`; }).join("");
  const pool = mine.filter(g => g.date === S.date), types = [...new Set(pool.map(g => TYPE[LANG][g.type] || ""))].filter(Boolean).join(JA() ? "・" : " / ");
  const arrow = d => `<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${d}"/></svg>`;
  const older = mi < months.length - 1 || si < all.length - 1, newer = mi > 0 || si > 0;
  const month = only ? mine.filter(g => g.date.startsWith(ym)) : [];
  const root = el(`<div class="finder"><div class="fl">
      ${S.lost ? `<div class="alert" role="alert">${esc(x.no_game)}</div>` : ""}
      <h1>${esc(x.f_h)}</h1><p class="ink2">${esc(x.f_p)}</p>
      <div class="cal" id="cal"><div class="cm"><button type="button" id="prevm" aria-label="${esc(x.f_prev)}" ${older ? "" : "disabled"}>${arrow("M15 6l-6 6 6 6")}</button>
          <span><select id="season" aria-label="${esc(x.season)}">${options(all.map(s => [s, x.year(s)]), S.season)}</select><select id="month" aria-label="${esc(x.month)}">${options(months.map(v => [v, x.f_m(+v.slice(5))]).reverse(), ym)}</select></span>
          <button type="button" id="nextm" aria-label="${esc(x.f_next)}" ${newer ? "" : "disabled"}>${arrow("M9 6l6 6-6 6")}</button></div>
        <div class="days">${x.f_wd.map((w, i) => `<span class="wd${i % 6 ? "" : i ? " sat" : " sun"}">${esc(w)}</span>`).join("")}${"<span></span>".repeat(lead)}${cells}</div>
        <p class="muted small">${esc(x.f_mark(tn))}</p></div>
      <label class="one">${esc(x.f_only)}<select id="team">${options([[0, x.f_all], ...[...teams].map(([id, n]) => [id, tname(id, n)]).sort((a, b) => a[1].localeCompare(b[1], JA() ? "ja" : "en"))], only || 0)}</select></label></div>
    <div class="fr"><div class="fh"><h2 id="day">${esc(dateText(S.date))}<span class="pcx">${esc(x.f_day[1])}</span></h2><p class="muted">${esc(x.f_n(types, pool.length))}<span class="pcx">${esc(x.f_press)}</span></p></div>
      <div class="gms" id="games">${pool.map(gameRow).join("")}</div><p class="ink2 small phx">${esc(x.f_press2)}</p>
      ${only ? `<h2 class="th2">${esc(x.f_team(tn, m, y))}</h2><div class="tms" id="teamgames">${month.map(g => { const h = g.hid === only, own = h ? g.hs : g.as, opp = h ? g.as : g.hs, o = h ? tname(g.aid, g.an) : tname(g.hid, g.hn);
        return `<a href="#review/${g.pk}"><span>${esc(dateText(g.date))}</span><b>${own > opp ? x.win : own < opp ? x.loss : x.draw} ${own}-${opp}</b><span>${JA() ? "対" : h ? "vs " : "at "}${esc(o)}</span></a>`; }).join("")}</div>` : ""}</div></div>`);
  S.lost = false;
  const go = o => { Object.assign(S, o); return render(true); };
  root.querySelectorAll("[data-d]").forEach(b => b.onclick = async () => { await go({ date: b.dataset.d }); showDay(); });
  const inMonth = v => days.find(d => d.startsWith(v)), end = s => `${s}-12-31`;   // a month opens on its last game day
  root.querySelector("#month").onchange = e => go({ date: inMonth(e.target.value) });
  root.querySelector("#season").onchange = e => go({ season: +e.target.value, date: `${e.target.value}-${ym.slice(5)}-31` });
  root.querySelector("#prevm").onclick = () => go(mi < months.length - 1 ? { date: inMonth(months[mi + 1]) } : { season: all[si + 1], date: end(all[si + 1]) });
  root.querySelector("#nextm").onclick = async () => { if (mi > 0) return go({ date: inMonth(months[mi - 1]) });
    const ix = await getJSON(`data/index/${all[si - 1]}.json`).catch(() => null), f = ix && ix[ix.length - 1].date.slice(0, 7);   // the first month of the next season
    return go({ season: all[si - 1], date: f ? `${f}-31` : null }); };
  root.querySelector("#team").onchange = e => go({ only: +e.target.value || null });
  root.querySelectorAll("a[href]").forEach(a => a.addEventListener("click", () => { S.find = only ? "team" : "date"; if (only) S.team = only; }));
  app.replaceChildren(root);
}
function showDay() {                                              // on a phone the games are under the calendar: bring the first ones into view
  const h = $("#day"), r = h && h.getBoundingClientRect(); if (r && r.top > innerHeight * .6) scrollBy({ top: r.top - innerHeight * .5, behavior: calm() ? "auto" : "smooth" });
}

// ---------- look-back: the game ----------
let LINE = null;
const team = s => { const m = S.game.meta[s]; return tname(m.id, m.name); };
function eventText(g, k) {
  const t = g.tl[k], r = L.runs(g, k), n = r.home + r.away;
  return `${evName(t.e) || (JA() ? "打席の途中で終了" : "ended mid at-bat")}${n > 0 ? (JA() ? `（${X().runs(n)}）` : ` (${X().runs(n)})`) : ""}`;
}
const swingEnds = (g, s) => [pc(s.from), pc(s.to, s.k + 2 === g.wp.length && L.winner(g))];
function drawGame(box, type) {
  const x = X(), g = S.game, m = g.meta, me = turn, st = L.story(g), sc = L.scenes(g), end = g.tl[g.tl.length - 1], big = L.moments(g);
  const kOf = new Map(g.tl.map((t, k) => [t.ab, k])), abs = () => (S.list === "big" ? big.map(k => g.tl[k].ab) : g.tl.map(t => t.ab));
  if (!big.includes(S.k)) S.list = "all";
  let line = "", F = null;
  if (st.winner) {
    const w = team(st.winner), t = g.tl[st.low.k];
    line = st.low.p < .4 ? x.low(w, innText(t.i, t.h), pc(st.low.p)) : x.never(w, pc(st.low.p));
  }
  const side = s => `<span class="tm ${s} ${st.winner === s ? "w" : ""}"><span>${esc(team(s))}</span><b>${s === "home" ? m.hs : m.as}</b></span>`;
  box.replaceChildren(el(`<article>
    <header class="res"><p class="ink2">${esc(dateText(m.date, true))}　${esc(TYPE[LANG][type] || "")}${end.i > m.sched ? `　${esc(x.extra(end.i))}` : ""}</p>
      <h1>${side("away")}<i>–</i>${side("home")}</h1>
      <p class="lead"><b>${esc(st.winner ? x.won(team(st.winner)) : x.tie)}${JA() ? "。" : "."}</b> ${esc(line)}</p></header>
    <div class="play"><div class="left"><div class="stage" id="stage"><div class="view"><p class="wait">${esc(x.load3d)}</p></div></div>
        <div class="now" id="now" aria-live="polite"></div>
        <section class="card like" id="like" hidden></section>
        <section class="card"><h2>${esc(x.line)}</h2><div id="line"></div><p class="muted small">${esc(x.line_hint)}</p></section></div>
      <div class="side"><div class="hl"><span class="seg" id="which" role="group">${[["big", x.big], ["all", x.every]].map(([v, t]) => `<button type="button" data-v="${v}">${esc(t)}</button>`).join("")}</span><button type="button" class="b" id="auto"></button></div>
        <p class="muted small">${esc(x.big_note)}</p><ol class="plays" id="plays"></ol></div></div>
    ${m.note ? `<details data-k="note"><summary>${esc(x.note_head)}</summary><div class="note"><p>${esc(m.note)}</p><p class="muted small">${esc(x.note_cap)}</p></div></details>` : ""}
    <details data-k="deep" class="deep"><summary><b>${esc(x.deep)}</b><span>${esc(x.deep_s)}</span></summary><div class="tabs">${seg("tab", x.tabs, S.tab, x.tabs.join(" / "))}</div><section id="more"></section></details>
    ${how3d()}</article>`));
  box.querySelector("#like").dataset.type = type;
  if (S.tab) S.open.add("deep");
  remember(box);
  LINE = WPCharts.wpLine($("#line"), { wp: g.wp, halves: L.halves(g), scenes: sc, sel: S.k, home: team("home"), away: team("away"), even: x.even,
    label: x.line_label(team("home"), team("away")), inn: h => (JA() ? `${h.i}回` : ord(h.i)),
    aria: j => { const t = g.tl[sc[j].k]; return `${j + 1}. ${innShort(t.i, t.h)} ${pname(t.b)} ${eventText(g, sc[j].k)}`; },
    tip: k => { const t = g.tl[k], s = L.swing(g, k), [a, b] = swingEnds(g, s); return `${esc(innShort(t.i, t.h))}　${esc(sitText(t))}<br><b>${esc(pname(t.b))}</b> ${esc(eventText(g, k))}<br>${x.scene_wp(esc(team(s.side)), a, b)}`; },
    onPick: k => pick(k) });
  /* the list of plays: a small drawing, what happened, and how far the win probability moved */
  const draw = () => {
    let half = "";
    $("#plays").innerHTML = (S.list === "big" ? big : g.tl.map((_, k) => k)).map(k => {
      const t = g.tl[k], s = L.swing(g, k), [a, b] = swingEnds(g, s), no = sc.findIndex(q => q.k === k), h = `${t.i}${t.h}`, pl = F && F.p[t.ab];
      const head = h !== half ? `<li class="in">${esc(innShort(t.i, t.h))}${JA() ? "　" : ", "}${esc(JA() ? `${team(t.h === "b" ? "home" : "away")}の攻撃` : `${team(t.h === "b" ? "home" : "away")} at bat`)}</li>` : ""; half = h;
      const w = s.size >= .005 ? `<span class="chg ${s.side}"><i><i style="left:${100 * s.from}%;width:${Math.max(1, 100 * (s.to - s.from))}%"></i></i><span>${esc(team(s.side))} ${a} → ${b}</span></span>` : "";
      return `${head}<li><button type="button" data-k="${k}" class="${s.side}"><span class="pic">${pl ? Charts.mini(pl, F.f) : `<span class="mini"></span>`}${no >= 0 ? `<i class="no">${no + 1}</i>` : ""}</span><span><b>${esc(pname(t.b))}${JA() ? "　" : ": "}${esc(eventText(g, k))}</b><small>${esc(sitText(t))}${st.top && k === st.top.k && sc.length > 1 ? `<em>${esc(x.most)}</em>` : ""}</small>${w}</span></button></li>`;
    }).join("");
    box.querySelectorAll("#which button").forEach(b => { b.classList.toggle("on", b.dataset.v === S.list); b.setAttribute("aria-pressed", b.dataset.v === S.list); });
    const a = $("#auto"); a.textContent = AUTO ? `■ ${x.stop}` : `▶ ${x.auto(big.length)}`; a.hidden = !PLAYER; mark();
  };
  const stop = () => { if (AUTO) { AUTO = false; PLAYER.auto(false); draw(); } };
  $("#plays").onclick = e => { const b = e.target.closest("button"); if (b) pick(+b.dataset.k); };
  $("#which").onclick = e => { const b = e.target.closest("button"); if (!b || b.dataset.v === S.list) return; S.list = b.dataset.v; AUTO = AUTO && S.list === "big"; if (PLAYER) { PLAYER.auto(AUTO); PLAYER.list(abs()); } draw(); };
  $("#auto").onclick = () => { AUTO = !AUTO; if (AUTO && S.list !== "big") { S.list = "big"; PLAYER.list(abs()); } PLAYER.auto(AUTO); if (AUTO) { const i = big.indexOf(S.k); PLAYER.show(g.tl[big[i > 0 && i < big.length - 1 ? i : 0]].ab, true); toStage(); } draw(); };
  box.querySelectorAll("#tab button").forEach(b => b.onclick = () => { S.tab = +b.dataset.i; drawMore(); keep(true); });
  PICK = stop; draw(); drawNow(); drawMore();
  const ask = S.ask && !calm(); S.ask = false;
  stage3d($("#stage"), me, { pk: S.pk, sides: m, event: i => evName((g.tl[kOf.get(i)] || {}).e),
    wp: i => { const k = kOf.get(i); if (k == null) return null; const s = L.swing(g, k), [a, b] = swingEnds(g, s); return { ...s, a, b }; },
    player: { at: g.tl[S.k].ab, list: abs(), play: false, onScene: i => { const k = kOf.get(i); if (k != null && k !== S.k) moveTo(k); } } }).then(async p => {
    if (!p || me !== turn) return;
    F = await feed(S.pk); PLAYER = p; draw(); PLAYER.show(g.tl[S.k].ab, ask);
  }).catch(e => { console.warn(e); if (me === turn) $("#stage").innerHTML = `<p class="alert">${esc(x.no_feed)}</p>`; });
}
let PICK = () => {};                                              // the reader chose a moment: stop playing one after another
function remember(box) {                                          // a group the reader opened stays open on the next moment
  box.querySelectorAll("details[data-k]").forEach(d => { d.open = S.open.has(d.dataset.k); d.ontoggle = () => S.open[d.open ? "add" : "delete"](d.dataset.k); });
}
function drawMore() {
  document.querySelectorAll("#tab button").forEach((b, i) => { b.classList.toggle("on", i === S.tab); b.setAttribute("aria-pressed", i === S.tab); });
  if (S.tab) drawSummary($("#more")); else drawMoment($("#more"));
}
/* The moment in one line: what happened and where the win probability went. */
function drawNow() {
  const g = S.game, k = S.k, t = g.tl[k], s = L.swing(g, k), [a, b] = swingEnds(g, s);
  $("#now").innerHTML = `<p><span class="ink2">${esc(innShort(t.i, t.h))}　${esc(sitText(t))}</span><b>${esc(pname(t.b))}${JA() ? "　" : ": "}${esc(eventText(g, k))}</b><span class="mv ${s.side}">${X().scene_wp(esc(team(s.side)), a, b)}</span></p>${wpBar(g.wp[k + 1], k + 1 === g.tl.length && L.winner(g))}`;
  drawLike();
}
/* The grounds for the number: how often the side really won from the same situation. Ten balls; the last one is filled in part. */
function tenBalls(p, side) {
  return `<i class="tb ${side}" aria-hidden="true">${Array.from({ length: 10 }, (_, i) => `<b style="--f:${Math.round(100 * Math.min(1, Math.max(0, 10 * p - i)))}%"></b>`).join("")}</i>`;
}
const likeRow = (label, c, side, wp) => { const z = X().like; if (!c) return `<div class="lr"><span>${esc(label)}</span><small>${esc(z.none)}</small></div>`; const w = side === "home" ? c.w : c.n - c.w;
  return `<div class="lr"><span>${esc(label)}</span>${tenBalls(w / c.n, side)}<strong>${esc(z.won(pr(w / c.n)))}</strong><small>${esc(z.of(c.n.toLocaleString(), w.toLocaleString(), c.wide))}${wp == null ? "" : ` · <b>${esc(z.site(pr(wp)))}</b>`}</small></div>`; };
async function drawLike() {
  const g = S.game, k = S.k, [T, gap] = await Promise.all(["like.json", "like_gap.json"].map(f => getJSON(f).catch(() => null))), box = $("#like"); if (!box || S.game !== g || S.k !== k) return;
  const z = X().like, s = L.swing(g, k), type = box.dataset.type, late = type !== "R" && Math.max(g.tl[k].i, (g.tl[k + 1] || g.tl[k]).i) > 9; // no runner is placed on second there
  box.hidden = !T || !WPLike.usable(g.meta) || !L.winner(g) || late || s.size < .005; if (box.hidden) { box.innerHTML = ""; return; }
  const w = L.winner(g) === "home" ? 1 : 0, mine = type === "R" ? g.tl.map((_, j) => ({ ...WPLike.at(g, j, L.scoreBefore), w })) : [], c = [k, k + 1].map(j => { const q = WPLike.at(g, j, L.scoreBefore); return q && WPLike.find(T, q, mine); });
  const end = k + 1 === g.tl.length, won = L.winner(g) === s.side;
  box.innerHTML = `<h2>${esc(z.h)}</h2><p class="ink2">${esc(z.lead(team(s.side)))}</p>${likeRow(z.before, c[0], s.side, s.from)}${end ? `<div class="lr"><span>${esc(z.after)}</span>${tenBalls(won ? 1 : 0, s.side)}<strong>${esc(z.over(won))}</strong><small>${esc(z.end)}</small></div>` : likeRow(z.after, c[1], s.side, s.to)}
    <p class="small ink2">${esc(z.note(T.seasons, T.games.toLocaleString()))}</p>${gap ? `<details class="lgap"><summary>${esc(z.gap_h)}</summary><p>${esc(z.gap_t)}</p>${[["gap_c", "count"], ["gap_s", "site"], ["gap_w", "won"]].map(([a, b]) => `<div class="lr"><span>${esc(z[a])}</span>${tenBalls(gap[b], s.side)}<strong>${esc(pr(gap[b]))}</strong></div>`).join("")}<p class="small ink2">${esc(z.gap_n(gap.games.toLocaleString(), gap.apart.toLocaleString()))}</p></details>` : ""}`;
}
function mark() {
  const box = $("#plays"), b = box.querySelector(`[data-k="${S.k}"]`);
  box.querySelectorAll(".on").forEach(e => { e.classList.remove("on"); e.removeAttribute("aria-current"); });
  if (!b) return;
  b.classList.add("on"); b.setAttribute("aria-current", "true");
  const y = b.offsetTop; if (y < box.scrollTop + 40 || y + b.offsetHeight > box.scrollTop + box.clientHeight) box.scrollTop = y - 60;
}
function moveTo(k) { S.k = k; S.tab = 0; LINE.select(k); mark(); drawNow(); drawMore(); keep(false); }
function toStage() {
  const h = $("#stage"), r = h.getBoundingClientRect();
  if (r.top < 0 || r.bottom > innerHeight + r.height * .35) h.scrollIntoView({ block: "start", behavior: calm() ? "auto" : "smooth" });
}
function pick(k) {
  PICK();
  moveTo(k);
  if (PLAYER) PLAYER.show(S.game.tl[k].ab, !calm());
  toStage();
}

function diamond(r, outs) {
  const b = [[116, 63, 127, 74], [64, 11, 75, 22], [12, 63, 23, 74]].map(([x, y, cx, cy], j) => `<rect x="${x}" y="${y}" width="22" height="22" rx="3" class="${r[j] ? "on" : ""}" transform="rotate(45 ${cx} ${cy})"/>`).join("");
  const o = [0, 1, 2].map(k => `<circle cx="${53 + 22 * k}" cy="142" r="7" class="${k < outs ? "out" : ""}"/>`).join("");
  return `<svg class="dia" viewBox="0 0 150 152" role="img" aria-label="${esc(`${outText(outs)} ${baseText(r)}`)}"><polygon points="75,22 128,75 75,128 22,75"/>${b}${o}</svg>`;
}
const liWord = li => X().li_words[li < .5 ? "Low" : li < 1.5 ? "Medium" : li < 3 ? "High" : "Very High"];
const wpBar = (p, final) => `<div class="wpb"><span class="away">${esc(team("away"))} <b>${final ? pc(1 - p, true) : `${100 - L.pct(p)}%`}</b></span><span class="home"><b>${pc(p, final)}</b> ${esc(team("home"))}</span><div><i style="width:${(100 * (1 - p)).toFixed(2)}%"></i></div></div>`;
const plain = (ja, en) => jn(JA() ? ja || "" : (en || "").replace(/^PH /, "Pinch-hit ").replace(/^PR /, "Pinch-run ").replace(/^new P /, "Bring in ").replace(/^sac bunt/, "Sacrifice bunt").replace(/^intentional/, "Intentional").replace(/^no move/, "Do nothing"));
function optText(o) {                                             // [label, small print]
  const x = X();
  if (o.k !== "steal") return [plain(o.lj, o.le), ""];
  return [stealText(JA() ? o.lj : o.le), x.steal_call(o.go ? x.go : x.hold, pr(o.psu), pr(o.be))];
}
function stealText(s) {                                           // the runner is missing in extra innings (placed on 2nd by rule)
  const third = /三盗|3b/.test(s), m = /[（(](.*?)\s*(?:成功見込み|est\.)/.exec(s), who = m && m[1] ? pname(m[1]) : X().miss_runner;
  return JA() ? `${third ? "三盗" : "二盗"}（${who}）` : `Steal ${third ? "3rd" : "2nd"} (${who})`;
}
function rateText(d, side) {
  const x = X(), r = d.r;
  if (!d.rated) return "";
  let s = x.model;
  if (!r) s += x.not_rated;
  else if (d.t === "steal") s += x.steal_call(r.call === "go" ? x.go : x.hold, pr(r.psu), pr(r.be));
  else s += x.gain(team(side), sg(r.g, 1)) + (r.rank == null ? "" : x.rank(r.n, r.rank));
  if (d.after) s += JA() ? `（${x.after_sub}）` : ` (${x.after_sub})`;
  if (d.u) s += `${JA() ? "。" : ". "}${d.u.same ? x.usage_same(d.u.rank, d.u.n) : x.usage(plain(d.u.j, d.u.e), d.u.rank, d.u.n)}`;
  return s;
}
const who = (t, d) => { const bat = t.h === "b" ? "home" : "away"; return ["pitch_change", "intentional_walk"].includes(d) ? L.other(bat) : bat; };

function drawMoment(box) {
  const x = X(), g = S.game, n = g.tl.length, k = S.k, t = g.tl[k], mm = g.m[k], opt = mm && mm.opt, mu = mm && mm.mu;
  const bat = t.h === "b" ? "home" : "away", fld = L.other(bat), sb = L.scoreBefore(g, k), li = g.li[k];
  const withCalls = g.tl.map((q, j) => [j, q]).filter(([, q]) => q.ndec.length);
  const pit = L.pitcher(t, opt && opt.pit || mu && mu.pit), subbed = t.dec.some(d => d.t === "pitch_change" || d.t === "pinch");
  const parts = [`<div class="mnav"><button type="button" class="b" id="prev" ${k ? "" : "disabled"}>‹ ${esc(x.prev)}</button><span>${esc(x.step(k + 1, n))}</span><button type="button" class="b" id="next" ${k < n - 1 ? "" : "disabled"}>${esc(x.next)} ›</button></div>
    <h2 class="mh">${esc(innShort(t.i, t.h))}　${esc(sitText(t))}</h2>
    <div class="card sit">${diamond(t.r, Math.min(t.o, 3))}<div><p class="sc"><span>${esc(team("away"))} <b>${sb.away}</b></span><span>${esc(team("home"))} <b>${sb.home}</b></span></p>
      <p>${esc(x.batter)}${JA() ? "：" : ": "}<b>${esc(pname(t.b))}</b>${pit.now ? `<br>${esc(x.pitcher)}${JA() ? "：" : ": "}<b>${esc(pname(pit.now))}</b>${pit.was ? `<br><span class="muted small">${esc(x.relieved(pname(pit.was)))}</span>` : ""}` : ""}</p>
      <p title="${esc(x.li_note)}">${esc(x.li)}${JA() ? "：" : ": "}<b class="${li >= 1.5 ? "hot" : ""}">${esc(liWord(li))}</b> <span class="muted">${li.toFixed(1)}</span></p><p class="muted small" lang="en">${JA() ? `<span lang="ja">${esc(x.record)}</span>: ` : ""}${esc(t.x)}</p></div></div>`];
  if (t.dec.length) parts.push(`<div class="card calls"><h3>${esc(x.calls)}</h3><ul>${t.dec.map(d => `<li><b>${esc(decName(d.t))}</b> <span lang="en">${esc(d.x)}</span><br><span class="ink2">${esc(rateText(d, who(t, d.t)))}</span></li>`).join("")}</ul></div>`);
  const noPen = !g.pen[k];
  if (!opt) parts.push(`<p class="muted small">${esc(x.cannot)}</p>`);
  else {
    const best = [[bat, opt.off, 1], [fld, opt.def, -1]].map(([sd, rows, sign]) => { const o = L.bestOption(rows, sign); return o ? x.best_for(team(sd), optText(o)[0], sg(sign * 100 * o.d, 1)) : x.best_none(team(sd)); });
    const col = (sd, rows, sign) => { const r = rows.filter(o => o.k !== "none").map(o => { const [l, sub] = optText(o); return { l, sub, v: sign * 100 * o.d }; }).sort((p, q) => q.v - p.v); return `<div><h3>${esc(x.opt_side(team(sd)))}</h3>${WPCharts.diverge(r)}</div>`; };
    parts.push(`<details data-k="opt"><summary><b>${esc(x.options)}</b><span>${best.map(esc).join("<br>")}</span></summary>
      ${noPen && opt.off.length ? `<p class="small">${esc(x.player_wp(team(bat), pc(opt.off[0].w)))}</p>` : ""}<p class="muted small">${esc(x.opt_note)}${subbed ? ` ${esc(x.before_sub)}` : ""}</p>
      <div class="two">${col(bat, opt.off, 1)}${col(fld, opt.def, -1)}</div></details>`);
  }
  const ahead = r => (r.o === 0 ? x.now : x.nextn(r.o));
  if (mu) parts.push(`<details data-k="mu"><summary><b>${esc(x.ahead)}</b><span>${esc(x.ahead_sum(pname(mu.rows[0].n), pr(mu.rows[0].p_on_base)))}</span></summary>${subbed ? `<p class="muted small">${esc(x.before_sub)}</p>` : ""}
    ${WPCharts.stacked(mu.rows.map(r => ({ l: `${pname(r.n)}${JA() ? "（" : " ("}${ahead(r)}${JA() ? "）" : ")"}`, v: [r.p_k, r.p_bb, r.p_1b, (r.p_2b ?? 0) + (r.p_3b ?? 0), r.p_hr, r.p_out].map(v => 100 * v) })), x.out)}</details>`);
  if (opt && opt.plan && opt.plan.length) parts.push(`<details data-k="plan"><summary><b>${esc(x.plan)}</b><span>${esc(opt.plan.map(p => `${x.inn(p.i)} ${pname(p.rows[0][0])}`).join(JA() ? "、" : ", "))}</span></summary>
    <p class="muted small">${esc(x.plan_note(team(fld)))}</p><ul class="plan">${opt.plan.map(p => `<li><b>${esc(x.inn(p.i))}</b> ${p.rows.filter(q => q[1] >= .005).map(([nm, v]) => `${esc(pname(nm))} ${pr(v)}`).concat(p.other >= .005 ? [`${esc(x.others)} ${pr(p.other)}`] : []).join(JA() ? "、" : ", ")}</li>`).join("")}</ul></details>`);
  if (opt) {
    const tb = (sd, rows, sign) => `<table class="t"><tr>${[x.opt, x.runs_exp, x.score1, x.owp, x.delta(team(sd))].map(h => `<th>${esc(h)}</th>`).join("")}</tr>${rows.map(o => `<tr><td>${esc(optText(o)[0])}</td><td>${o.rm == null ? "–" : o.rm.toFixed(2)}</td><td>${o.ps == null ? "–" : pr(o.ps)}</td><td>${(100 * o.w).toFixed(1)}%</td><td>${sg(sign * 100 * o.d, 2)}</td></tr>`).join("")}</table>`;
    const mt = mu ? `<table class="t"><tr>${[x.batter, x.on_base, x.k, x.xbh, x.hr].map(h => `<th>${esc(h)}</th>`).join("")}</tr>${mu.rows.map(r => `<tr><td>${esc(pname(r.n))}</td><td>${pr(r.p_on_base)}</td><td>${pr(r.p_k)}</td><td>${pr(r.p_xbh)}</td><td>${(100 * r.p_hr).toFixed(1)}%</td></tr>`).join("")}</table>` : "";
    parts.push(`<details data-k="num"><summary><b>${esc(x.numbers)}</b></summary><div class="wide">${tb(bat, opt.off, 1)}${tb(fld, opt.def, -1)}${mt}</div>
      ${[noPen ? x.post_note : x.pen_note, x.records(opt.rec), x.limits].concat(t.dec.some(d => d.t === "pitch_change") ? [x.usage_note] : []).map(p => `<p class="muted small">${esc(p)}</p>`).join("")}</details>`);
  }
  if (withCalls.length) parts.push(`<label class="fld">${esc(x.decisions)}<select id="dec"><option value="">${esc(x.pick)}</option>${withCalls.map(([j, q]) => `<option value="${j}" ${j === k ? "selected" : ""}>${esc(`${innShort(q.i, q.h)} ${sitText(q)}${JA() ? "　" : ", "}${pname(q.b)}${JA() ? "　" : ": "}${q.ndec.map(decName).join(JA() ? "・" : ", ")}`)}</option>`).join("")}</select></label>`);
  const f = document.activeElement && document.activeElement.id;
  box.innerHTML = parts.join("");
  remember(box);
  const step = d => { PICK(); moveTo(k + d); if (PLAYER) PLAYER.show(g.tl[k + d].ab, false); };
  $("#prev").onclick = () => step(-1); $("#next").onclick = () => step(1);
  if (f && box.querySelector(`#${f}`)) box.querySelector(`#${f}`).focus({ preventScroll: true });
  const dec = $("#dec"); if (dec) dec.onchange = () => { if (dec.value === "") return; PICK(); moveTo(+dec.value); if (PLAYER) PLAYER.show(g.tl[+dec.value].ab, false); };
}

// ---------- look-back: both managers' calls ----------
function drawSummary(box) {
  const x = X(), g = S.game, rows = g.rev, parts = [];
  const call = r => { const q = r.r; return q && ["pinch", "pitch_change"].includes(r.t) ? plain(q.mej, q.mee) : r.t === "steal" && q ? stealText(JA() ? q.mej : q.mee) : decName(r.t); };
  if (!rows.length) parts.push(`<p class="muted">${esc(x.sum_none)}</p>`);
  else {
    parts.push(`<div class="two">${["away", "home"].map(s => {
      const mine = rows.filter(r => r.s === s), rated = mine.filter(r => r.r);
      return `<div class="card tot ${s}"><h3>${esc(team(s))}</h3><p>${esc(x.sum_team(mine.length, rated.length))}</p><dl><dt>${esc(x.sum_agree)}</dt><dd>${esc(x.times(rated.filter(r => r.r.agree).length))}</dd><dt>${esc(x.sum_plus)}</dt><dd>${esc(x.times(rated.filter(r => r.r.g >= .05).length))}</dd></dl></div>`;
    }).join("")}</div><p class="muted small">${esc(x.sum_key)}</p>`);
    const span = Math.max(.5, ...rows.filter(r => r.r).flatMap(r => [Math.abs(r.r.g), Math.abs(r.r.bg ?? 0)]));
    parts.push(`<ul class="rev">${rows.map(r => {
      const t = g.tl[r.k], q = r.r, best = q && r.t !== "steal" ? plain(q.bj, q.be_) : "", small = q ? [] : [r.x];
      if (best) small.push(`${x.sum_best}${JA() ? "：" : ": "}${q.agree ? x.same : `${best} ${sg(q.bg, 1)}`}`);
      if (q && r.t === "steal") small.push(x.steal_call(q.call === "go" ? x.go : x.hold, pr(q.psu), pr(q.be)));
      if (r.u) small.push(`${x.usual}${JA() ? "：" : ": "}${r.u.same ? x.same : plain(r.u.j, r.u.e)}`);
      if (r.e) { const sw = L.swing(g, r.k), [a, b] = swingEnds(g, sw); small.push(`${x.sum_after}${JA() ? "：" : ": "}${eventText(g, r.k)}${JA() ? "、" : ", "}${team(sw.side)} ${a} → ${b}`); }
      return `<li><button type="button" data-k="${r.k}"><span class="w">${esc(innShort(t.i, t.h))}<small class="${r.s}">${esc(team(r.s))}</small></span><span class="c"><b>${esc(call(r))}</b><small>${small.map(esc).join("<br>")}</small></span>${q ? `${WPCharts.dots({ g: q.g, bg: q.bg ?? null, side: r.s }, span)}<b class="v">${sg(q.g, 1)}</b>` : `<span class="muted na">${esc(x.not_rated2)}</span>`}</button></li>`;
    }).join("")}</ul>`);
  }
  parts.push(`<h2>${esc(x.miss_head)}</h2>${g.miss.length ? `<p class="muted small">${esc(x.miss_note)}</p><ul class="rev">${g.miss.map(r => {
    const t = g.tl[r.k], s = JA() ? r.j : r.en, l = /盗|steal/.test(s) ? stealText(s) : optText({ k: "", lj: r.j, le: r.en })[0];
    return `<li><button type="button" data-k="${r.k}"><span class="w">${esc(innShort(t.i, t.h))}<small class="${r.s}">${esc(team(r.s))}</small></span><span class="c"><b>${esc(l)}</b><small>${esc(sitText(t))}${JA() ? "　" : ", "}${esc(x.batter)} ${esc(pname(t.b))}</small></span><b class="v">${sg(r.g, 1)}</b></button></li>`;
  }).join("")}</ul>` : `<p class="muted">${esc(x.miss_none)}</p>`}${rows.length ? `<details data-k="sum"><summary><b>${esc(x.how)}</b></summary><p class="muted small">${esc(x.sum_note)}</p><p class="muted small">${esc(x.usage_note)}</p></details>` : ""}`);
  box.innerHTML = parts.join("");
  remember(box);
  box.querySelectorAll(".rev button").forEach(b => b.onclick = () => pick(+b.dataset.k));
}

// ---------- calculator ----------
const rowIndex = (half, outs, rc, diff, b, s) => ((((half * 3 + outs) * 8 + rc) * 21 + diff + 10) * 4 + b) * 3 + s;
async function renderCalc(me) {
  const x = X(), app = $("#app");
  if (!app.querySelector("#calcout")) app.innerHTML = `<p class="muted">${esc(x.loading)}</p>`;
  const meta = await getJSON("data/calc/meta.json");
  if (me !== turn) return;
  const range = (a, b, f = v => v) => Array.from({ length: b - a + 1 }, (_, i) => [a + i, f(a + i)]);
  const pickSeg = (key, vals, names, label) => `<div class="fld"><span>${esc(label)}</span>${seg(`c-${key}`, names, vals.indexOf(CS[key]), label)}</div>`;
  const diffText = d => (d > 0 ? x.home_leads(d) : d < 0 ? x.away_leads(-d) : x.even_score);
  const preset = s => { const t = { o: s.outs, r: s.runners.map(Boolean) }; return `${innShort(s.inning, s.top_bottom[0])} ${sitText(t)} ${JA() ? "" : "– "}${diffText(s.score_diff)}`; };
  const root = el(`<div class="calc"><h1>${esc(x.c_title)}</h1><p class="muted small">${esc(x.c_sub(meta.engine.n_pa.toLocaleString()))}</p>
    <div class="pre"><span class="ink2 small">${esc(x.presets)}</span>${Object.entries(meta.scenarios).map(([k, v]) => `<button type="button" class="b" data-p="${esc(k)}">${esc(preset(v.state))}</button>`).join("")}</div>
    <div class="cgrid"><div class="card in">
      <div class="line"><label class="fld">${esc(x.inning)}<select id="inning">${options(range(1, 20, v => (JA() ? `${v}回` : ord(v))), CS.inning)}</select></label>${pickSeg("half", [0, 1], [x.top, x.bot], x.half)}</div>
      <label class="fld"><span>${esc(x.diff)}${JA() ? "：" : ": "}<b id="diffv">${esc(diffText(CS.diff))}</b></span><input type="range" id="diff" min="-10" max="10" value="${CS.diff}"></label>
      <div class="line">${pickSeg("outs", [0, 1, 2], [0, 1, 2], x.outs)}<div class="fld"><span>${esc(x.runners)}</span><span class="seg" id="c-r" role="group" aria-label="${esc(x.runners)}">${x.bases.map((r, j) => `<button type="button" data-i="${j}" class="${CS.r[j] ? "on" : ""}" aria-pressed="${!!CS.r[j]}">${esc(r)}</button>`).join("")}</span></div></div>
      <div class="line">${pickSeg("balls", [0, 1, 2, 3], [0, 1, 2, 3], x.balls)}${pickSeg("strikes", [0, 1, 2], [0, 1, 2], x.strikes)}</div>
      <details data-k="cmore"><summary>${esc(x.more)}</summary>${pickSeg("sched", [9, 7], [x.sched_v(9), x.sched_v(7)], x.sched)}<label class="chk"><input type="checkbox" id="xr" ${CS.xr ? "checked" : ""}>${esc(x.xr)}</label></details>
    </div><div id="calcout"><p class="muted">${esc(x.loading)}</p></div></div></div>`);
  app.replaceChildren(root);
  remember(root);
  const upd = () => { keep(false); drawCalc(meta).catch(e => { console.warn(e); $("#calcout").innerHTML = `<div class="alert">${esc(x.failed)}</div>`; }); };
  root.querySelector("#inning").onchange = e => { CS.inning = +e.target.value; upd(); };
  root.querySelector("#diff").oninput = e => { CS.diff = +e.target.value; root.querySelector("#diffv").textContent = diffText(CS.diff); upd(); };
  root.querySelector("#xr").onchange = e => { CS.xr = e.target.checked ? 1 : 0; upd(); };
  for (const [key, vals] of [["half", [0, 1]], ["outs", [0, 1, 2]], ["balls", [0, 1, 2, 3]], ["strikes", [0, 1, 2]], ["sched", [9, 7]]])
    root.querySelectorAll(`#c-${key} button`).forEach((b, i, bs) => b.onclick = () => { CS[key] = vals[i]; bs.forEach(q => { q.classList.toggle("on", q === b); q.setAttribute("aria-pressed", q === b); }); upd(); });
  root.querySelectorAll("#c-r button").forEach((b, j) => b.onclick = () => { CS.r[j] = CS.r[j] ? 0 : 1; b.classList.toggle("on", !!CS.r[j]); b.setAttribute("aria-pressed", !!CS.r[j]); upd(); });
  root.querySelectorAll("[data-p]").forEach(b => b.onclick = () => {
    const s = meta.scenarios[b.dataset.p].state;
    Object.assign(CS, { inning: Math.min(20, s.inning), half: s.top_bottom === "top" ? 0 : 1, outs: s.outs, r: s.runners.map(v => (v ? 1 : 0)), diff: Math.max(-10, Math.min(10, s.score_diff)), balls: 0, strikes: 0, sched: s.sched, xr: 1 });
    render();
  });
  await drawCalc(meta);
}
async function drawCalc(meta) {
  const x = X(), key = hash(), [file, T] = await Promise.all([getJSON(`data/calc/wp_${CS.sched}_${CS.xr}_${CS.inning}.json.gz`), getJSON("like.json").catch(() => null)]), out = $("#calcout");
  if (!out || key !== hash()) return;                             // the reader has moved on
  const [wp, , li, re, ps, over, tac, wi] = file.rows[rowIndex(CS.half, CS.outs, CS.r[0] + 2 * CS.r[1] + 4 * CS.r[2], CS.diff, CS.balls, CS.strikes)], str = file.s;
  const p1 = v => `${(100 * v).toFixed(1)}%`, side = v => (v ? x.away : x.home), bat = CS.half ? x.home : x.away, bs = CS.half ? 1 : -1;
  const tacs = tac.map(([ni, tm, now, then, d, be, n]) => {
    const nm = meta.tactics[str[ni]] || { ja: str[ni], en: str[ni] };
    const good = be != null ? null : d > 0;
    return `<li class="${good == null ? "" : good ? "gain" : "loss"}"><b>${esc(JA() ? nm.ja : nm.en)}</b><span>${esc(be != null ? (be >= 1 ? x.no_breakeven : x.breakeven(be)) : x.delta_wp(side(tm), p1(now), p1(then), sg(100 * d, 1)))}${n ? `<small>${esc(x.n_obs(n))}</small>` : ""}</span></li>`;
  }).join("");
  const wrows = wi.map(([oi, , bw, d]) => { const o = meta.outcomes[str[oi]] || { ja: str[oi], en: str[oi] }; return { l: JA() ? o.ja : o.en, sub: p1(bw), v: 100 * d }; }).sort((a, b) => b.v - a.v);
  const half = CS.half ? "bottom" : "top", re24 = {};
  for (const e of meta.re24[half]) (re24[e.runners] = re24[e.runners] || {})[e.outs] = e;
  const rn = k => { const on = [0, 1, 2].filter(j => k[j] !== "-"); return !on.length ? x.no_runner : on.length === 3 ? x.full : JA() ? on.map(j => "一二三"[j]).join("") + "塁" : on.map(j => x.bases[j]).join(", "); };
  out.innerHTML = `<div class="card"><div class="cwp"><div>${diamond(CS.r, CS.outs)}</div><div><p class="ink2">${esc(x.batting(bat))}</p><p class="big"><span class="home">${esc(x.home_wp)} <b>${p1(wp)}</b></span><span class="away">${esc(x.away_wp)} <b>${p1(1 - wp)}</b></span></p>
      <div class="bar2"><i style="width:${(100 * wp).toFixed(2)}%"></i></div></div></div>
      ${over ? `<p>${esc(x.game_over)}</p>` : `<p title="${esc(x.li_note)}">${esc(x.li)}${JA() ? "：" : ": "}<b class="${li >= 1.5 ? "hot" : ""}">${esc(liWord(li))}</b> <span class="muted">${li.toFixed(2)}</span><br>${esc(x.re_now(re, pr(ps)))}</p>`}</div>
    ${over || !T || CS.sched !== 9 || (CS.inning > 9 && !CS.xr) ? "" : `<div class="card like"><h2>${esc(x.like.c_h)}</h2>${likeRow(x.home, WPLike.find(T, { i: CS.inning, h: CS.half, o: CS.outs, r: WPLike.code(CS.r), d: CS.diff }), "home")}<p class="small ink2">${esc(x.like.c_note(T.seasons, T.games.toLocaleString(), CS.balls + CS.strikes > 0))}</p></div>`}
    ${over ? "" : `<h2>${esc(x.tactical)}</h2>${tacs ? `<ul class="tac">${tacs}</ul>` : `<p class="muted">${esc(x.no_tactics)}</p>`}
    ${wrows.length ? `<h2>${esc(x.whatif)}</h2><p class="muted small">${esc(x.whatif_sub(bat))}</p><div class="card">${WPCharts.diverge(wrows)}</div>` : ""}`}
    <details data-k="re24"><summary><b>${esc(x.re24)}</b></summary><p class="muted small">${esc(x.re24_sub(CS.half ? x.bot : x.top))}</p><div class="wide"><table class="t"><tr><th>${esc(x.runners)}</th>${[0, 1, 2].map(o => `<th>${esc(x.out_n(o))}</th>`).join("")}</tr>${["---", "1--", "-2-", "--3", "12-", "1-3", "-23", "123"].map(k => `<tr><td>${esc(rn(k))}</td>${[0, 1, 2].map(o => `<td>${re24[k][o].expected_runs.toFixed(2)} <span class="muted">${pr(re24[k][o].p_score)}</span></td>`).join("")}</tr>`).join("")}</table></div></details>`;
  remember(out);
}

// ---------- start ----------
document.querySelectorAll(".lang button").forEach(b => b.onclick = () => {
  LANG = b.dataset.lang;
  try { localStorage.setItem("wp_lang", LANG); } catch (e) { /* storage blocked */ }
  render(); $(`.lang button:not([hidden])`).focus();
});
const moved = () => { if (location.hash !== hash()) { const v = `${S.view}${S.pk}`, game = S.view === "review" && S.pk; readHash(); S.list = "big"; const done = render(); if (v !== `${S.view}${S.pk}`) scrollTo(0, 0); if (game && S.view === "review" && !S.pk) done.then(showDay); } };
window.addEventListener("popstate", moved);
window.addEventListener("hashchange", moved);
readHash();
render();
