/* Drawing, plain HTML / SVG (no library). */
"use strict";
(function (root) {
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const sg = (v, nd) => { const s = Math.abs(v).toFixed(nd); return (/[1-9]/.test(s) ? (v > 0 ? "+" : "−") : "±") + s; };

  /* The win-probability line. o: wp (home, 0-1), halves [{i, h, k}], scenes [{k, side}], sel, home, away, inn(h) -> label,
   * even, aria(n) -> label, tip(k) -> html, onPick(k). Plate appearance k is the segment from k to k + 1. */
  function wpLine(box, o) {
    const n = o.wp.length - 1;
    let W = 0, H = 0, L = 0, R = 0, T = 0, B = 0;
    const X = i => L + (W - L - R) * i / Math.max(n, 1), Y = p => T + (H - T - B) * (1 - p);
    const tip = document.createElement("div"); tip.className = "tip"; tip.hidden = true;
    const holder = document.createElement("div");
    box.classList.add("wpline"); box.replaceChildren(holder, tip);
    let sel = o.sel;
    function draw() {
      W = Math.max(280, box.clientWidth); H = W < 560 ? 230 : 255; L = 10; R = 14; T = 26; B = 40;
      const pts = o.wp.map((p, i) => `${X(i).toFixed(1)},${Y(p).toFixed(1)}`).join(" ");
      const area = `${X(0)},${Y(.5)} ${pts} ${X(n)},${Y(.5)}`;
      const inn = o.halves.filter(h => h.h === "t"), wide = (W - L - R) / Math.max(inn.length, 1) >= 34;
      const grid = inn.map((h, j) => {
        const x0 = X(h.k), x1 = X(j + 1 < inn.length ? inn[j + 1].k : n);
        return (j ? `<line x1="${x0}" x2="${x0}" y1="${T}" y2="${H - B}" class="g"/>` : "")
          + `<text x="${(x0 + x1) / 2}" y="${H - B + 17}" class="ax" text-anchor="middle">${esc(wide ? o.inn(h) : h.i)}</text>`;
      }).join("");
      // numbered marks, moved apart when two scenes are close
      const mk = o.scenes.map((s, j) => ({ j, k: s.k, side: s.side, x: X(s.k + 1), y: Y(o.wp[s.k + 1]) }));
      mk.forEach(m => { m.ly = m.side === "home" ? m.y - 20 : m.y + 20; m.ly = Math.max(T + 2, Math.min(H - B - 2, m.ly)); m.lx = Math.min(W - 13, m.x); });
      for (let a = 1; a < mk.length; a++) for (let b = 0; b < a; b++)
        if (Math.abs(mk[a].lx - mk[b].lx) < 24 && Math.abs(mk[a].ly - mk[b].ly) < 24) { mk[a].ly = mk[b].ly + (mk[b].ly > H / 2 ? -25 : 25); }
      holder.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(o.label)}">
        <defs><clipPath id="up"><rect x="0" y="0" width="${W}" height="${Y(.5)}"/></clipPath><clipPath id="dn"><rect x="0" y="${Y(.5)}" width="${W}" height="${H}"/></clipPath></defs>
        <rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" class="bg"/>${grid}
        <polygon points="${area}" class="fh" clip-path="url(#up)"/><polygon points="${area}" class="fa" clip-path="url(#dn)"/>
        <line x1="${L}" x2="${W - R}" y1="${Y(.5)}" y2="${Y(.5)}" class="mid"/>
        <text x="${L}" y="16" class="th">▲ ${esc(o.home)}</text><text x="${L}" y="${H - 5}" class="ta">▼ ${esc(o.away)}</text>
        <polyline points="${pts}" class="ln"/><text x="${W - R - 5}" y="${Y(.5) + 4}" class="ax ev5" text-anchor="end">${esc(o.even)}</text><g class="cur"></g>
        ${mk.map(m => `<g class="mk ${m.side}" data-k="${m.k}" tabindex="0" role="button" aria-label="${esc(o.aria(m.j))}"><line x1="${m.x}" y1="${m.y}" x2="${m.lx}" y2="${m.ly}"/><circle cx="${m.x}" cy="${m.y}" r="4"/><circle cx="${m.lx}" cy="${m.ly}" r="11" class="n"/><text x="${m.lx}" y="${m.ly + 4.5}" text-anchor="middle">${m.j + 1}</text></g>`).join("")}</svg>`;
      cur(sel);
    }
    function cur(k) {
      sel = k;
      const g = holder.querySelector(".cur"); if (!g) return;
      g.innerHTML = k == null ? "" : `<rect x="${X(k)}" y="${T}" width="${Math.max(2, X(k + 1) - X(k))}" height="${H - T - B}" class="band"/>`
        + `<line x1="${X(k)}" y1="${Y(o.wp[k])}" x2="${X(k + 1)}" y2="${Y(o.wp[k + 1])}" class="seg-on"/>`;
    }
    const at = e => { const r = holder.getBoundingClientRect(); return Math.max(0, Math.min(n - 1, Math.floor((e.clientX - r.left - L) / (W - L - R) * n))); };
    box.onpointermove = e => {
      if (e.pointerType === "touch") return;
      const k = at(e); tip.innerHTML = o.tip(k); tip.hidden = false;
      tip.style.left = Math.max(0, Math.min(W - tip.offsetWidth, X(k + .5) - tip.offsetWidth / 2)) + "px";
      tip.style.top = (o.wp[k] > .5 ? H - B - tip.offsetHeight - 4 : T + 4) + "px";
    };
    box.onpointerleave = () => { tip.hidden = true; };
    box.onclick = e => { const m = e.target.closest(".mk"); o.onPick(m ? +m.dataset.k : at(e)); };
    box.onkeydown = e => { const m = e.target.closest(".mk"); if (m && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); o.onPick(+m.dataset.k); } };
    draw();
    let w = box.clientWidth;
    const ro = new ResizeObserver(() => { if (box.clientWidth && box.clientWidth !== w) { w = box.clientWidth; draw(); } });
    ro.observe(box);
    return { select: cur };
  }

  /* Bars left (loss) and right (gain) of zero. rows: [{l, v, sub}] in points, best first. */
  function diverge(rows, nd = 1) {
    const span = Math.max(.5, ...rows.map(r => Math.abs(r.v)));
    return `<div class="dv">${rows.map(r => `<div class="dv-r"><span class="dv-l">${esc(r.l)}${r.sub ? `<small>${esc(r.sub)}</small>` : ""}</span><span class="dv-t"><i class="${r.v >= 0 ? "gain" : "loss"}" style="width:${(46 * Math.abs(r.v) / span).toFixed(2)}%"></i></span><b>${sg(r.v, nd)}</b></div>`).join("")}</div>`;
  }

  /* Share of each outcome per batter. rows: [{l, v: [..] in %}] */
  function stacked(rows, names) {
    return `<div class="stk-key">${names.map((n, j) => `<span><i class="o${j}"></i>${esc(n)}</span>`).join("")}</div>`
      + `<div class="stk">${rows.map(r => `<div class="stk-r"><span>${esc(r.l)}</span><span class="stk-b">${r.v.map((v, j) => `<i class="o${j}" style="width:${v.toFixed(2)}%" title="${esc(names[j])} ${v.toFixed(1)}%">${v >= 7 ? Math.round(v) : ""}</i>`).join("")}</span></div>`).join("")}</div>`;
  }

  /* A call and the model's best candidate of the same kind on one axis. */
  function dots(r, span) {
    const p = v => (50 + 46 * v / span).toFixed(2), a = Math.min(r.g, r.bg ?? r.g), b = Math.max(r.g, r.bg ?? r.g);
    return `<span class="dt"><i class="z"></i>${b > a ? `<i class="j" style="left:${p(a)}%;width:${(p(b) - p(a)).toFixed(2)}%"></i>` : ""}${r.bg != null ? `<i class="best" style="left:${p(r.bg)}%"></i>` : ""}<i class="me ${r.side}" style="left:${p(r.g)}%"></i></span>`;
  }
  /* Where a ball went, small (the 3D player needs it, too, when a device has no WebGL). */
  function mini(pl, f) {
    const P = Play, S = 100, k = 0.215, X = x => S / 2 + x * k, Y = y => 92 - y * k, d = [];
    for (let a = -45; a <= 45; a += 5) { const r = P.fence(f, a * Math.PI / 180), t = a * Math.PI / 180; d.push(`${X(r * Math.sin(t)).toFixed(1)} ${Y(r * Math.cos(t)).toFixed(1)}`); }
    const b = pl.h && P.ball(pl, f), e = b && b.pts[b.pts.length - 1], hit = ["single", "double", "triple", "home_run"].includes(pl.e), c = pl.e === "home_run" ? "m3" : hit ? "m1" : "m0", hop = b ? Math.min(26, b.peak * 0.16) : 0, q = b && [(X(0) + X(e[1])) / 2, (Y(0) + Y(e[2])) / 2 - hop];
    const sign = !b && (pl.e.startsWith("strikeout") ? "K" : "→");
    return `<svg class="mini" viewBox="0 0 ${S} ${S}" aria-hidden="true"><path class="grass" d="M${X(0)} ${Y(0)}L${d.join("L")}Z"/><path class="inf" d="M${X(0)} ${Y(0)}L${X(63.6)} ${Y(63.6)}L${X(0)} ${Y(127.3)}L${X(-63.6)} ${Y(63.6)}Z"/>${b ? `<path class="fly ${c}" d="M${X(0)} ${Y(0)}Q${q[0].toFixed(1)} ${q[1].toFixed(1)} ${X(e[1]).toFixed(1)} ${Y(e[2]).toFixed(1)}"/><circle class="${c}" cx="${X(e[1]).toFixed(1)}" cy="${Y(e[2]).toFixed(1)}" r="4.5"/>` : `<text x="50" y="58" text-anchor="middle">${sign}</text>`}</svg>`;
  }
  root.Charts = { esc, mini };                                    // the names replay.js uses
  root.WPCharts = { mini, esc, sg, wpLine, diverge, stacked, dots };
})(window);
