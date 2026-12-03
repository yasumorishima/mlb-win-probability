/* MLB WP Engine — static site (GitHub Pages).
 * Every number is computed ahead of time by site_build/ (Python, the same
 * functions as the former Streamlit app; tests/test_site_data.py) and only
 * looked up here. Data: data/index/*.json, data/games/<season>/<pk>.json.gz,
 * data/calc/*.json.gz. */
"use strict";

const C = { surface: "#141428", ink: "#f0efec", ink2: "#c3c2b7", muted: "#898781", grid: "#2c2c3a",
  home: "#3987e5", away: "#e66767", surface2: "#1f1f3a" };
const OUTCOME_COLORS = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300"];
const OUTCOME_JA = ["三振", "四死球", "単打", "長打", "本塁打", "凡打"];
const OUTCOME_EN = ["K", "BB/HBP", "1B", "2B/3B", "HR", "Out"];
const EVENT_JA = { "Strikeout": "三振", "Strikeout Double Play": "三振併殺", "Walk": "四球", "Intent Walk": "敬遠四球", "Hit By Pitch": "死球",
  "Single": "単打", "Double": "二塁打", "Triple": "三塁打", "Home Run": "本塁打", "Groundout": "ゴロアウト", "Flyout": "フライアウト",
  "Lineout": "ライナーアウト", "Pop Out": "ポップフライ", "Forceout": "封殺", "Grounded Into DP": "併殺打", "Double Play": "併殺",
  "Triple Play": "三重殺", "Fielders Choice": "野選", "Fielders Choice Out": "野選（アウト）", "Field Error": "失策", "Sac Bunt": "犠打",
  "Sac Fly": "犠飛", "Sac Fly Double Play": "犠飛併殺", "Sac Bunt Double Play": "犠打併殺", "Bunt Groundout": "バントゴロ",
  "Bunt Pop Out": "バント飛球", "Bunt Lineout": "バントライナー", "Catcher Interference": "打撃妨害", "Batter Interference": "守備妨害" };
function evName(e) {
  if (!e) return "";
  if (!JA()) return e;
  if (EVENT_JA[e]) return EVENT_JA[e];
  if (e.includes("Caught Stealing")) return "盗塁死";
  if (e.includes("Pickoff")) return "牽制死";
  if (e.includes("Stolen Base")) return "盗塁";
  if (e.includes("Wild Pitch")) return "暴投";
  if (e.includes("Passed Ball")) return "捕逸";
  return e;
}
const DEC_JA = { pinch: "代打・代走", pitch_change: "継投", steal: "盗塁", bunt: "バント", intentional_walk: "敬遠" };

const TXT = {
  JA: {
    title: "MLB 勝利確率エンジン", nav_review: "📋 試合の振り返り", nav_calc: "⚾ 勝率計算",
    footer: "MLB Stats API のデータ（© MLB Advanced Media, <a href='https://gdx.mlb.com/components/copyright.txt'>terms</a>）と Baseball Savant（Hugging Face yasumorishima/mlb-stats 経由）から計算。数字はすべて事前に計算したものです。コード MIT — <a href='https://github.com/yasumorishima/mlb-win-probability'>GitHub</a>",
    find: "探し方", finds: ["📅 日付から", "⚾ チームから"], date: "日付", game: "試合", team: "チーム", season: "年",
    none: "この日の試合はありません（データがある試合のみ）。", loading: "読み込み中…", failed: "読み込めませんでした。",
    views: ["⚾ 局面", "📝 試合のまとめ"], moment: "局面",
    prev: "◀ 前", next: "次 ▶", hot: "勝負所へ", decisions: "采配の場面", pick: "（選ぶ）",
    keys: "山場（勝率が大きく動いた打席。押すとその局面へ）",
    actual: "実際には", result: "結果", swing: (team, a, b, d) => `${team} の勝率 ${pc(a)} → ${pc(b)}（${sg(d, 0)}）`,
    rated: (d, n, r) => `モデルの評価 ${sg(d, 1)} ポイント（候補 ${n} 人中 ${r} 位）`, rated1: d => `モデルの評価 ${sg(d, 1)} ポイント`,
    not_rated: "（候補に含まれていません）", steal_call: c => `モデルの判定は「${c}」`,
    go: "走れ", hold: "走るな", after_sub: "この打席で先にあった交代のあとの状況で評価",
    usage: (p, r, n) => `普段の起用パターンなら ${p}（モデルの順位 ${r}/${n}）`, usage_same: (r, n) => `普段の起用パターンどおり（モデルの順位 ${r}/${n}）`,
    top: "表", bot: "裏", wp: t => `${t} の勝率`, player: "選手込み", li: "重要度 LI",
    li_words: { Low: "低い", Medium: "普通", High: "高い", "Very High": "勝負所" },
    pen_note: "選手・終盤の継投の使い方込みの勝率（2026 年で事前登録して検証済み）",
    matchup: p => `対戦（投手 ${p}）`, now: "今 ", nextn: n => `次${n} `,
    off: "攻撃側", def: "守備側", cannot: "この局面は再現できませんでした（打順が読み取れません）。",
    opt_key: "青＝攻撃側に有利　赤＝守備側に有利（勝率の増減、ポイント）",
    opt_key_side: s => `何もしない場合と比べた${s}の勝率の増減（ポイント）<br>青＝得　赤＝損`,
    post_note: "この試合は事前検証の対象外（ポストシーズンなど）のため、大きな数字はチーム補正の勝率です。「選手込み」は出場選手と継投を織り込んだ勝率で、下のベンチの選択肢と同じ計算です。",
    off_s: "攻撃側", def_s: "守備側", delta_side: s => `差（${s}から見たポイント）`, step: (a, b) => `${a} / ${b}`,
    plan: f => `終盤の継投の見込み（守備側 ${f}：直近 60 日の起用と今の点差から。今の投手を除く）`, others: "その他 ", inn: i => `${i}回`,
    tables: "表で見る", opt: "選択肢", runs: "この回の得点期待値", score1: "1点以上", owp: "攻撃側の勝率", delta: "差（ポイント）",
    batter: "打者", on_base: "出塁", k: "三振", xbh: "長打", hr: "本塁打",
    tap: "グラフの点をタップしても局面を移れます。",
    records: d => `選手の成績は ${d} まで（この試合の前年まで。後から分かった成績は使っていません）。`,
    limits: "継投の値は、交代した投手がこの回を投げ、7 回以降はそのチームの直近 60 日の起用（今の点差での使い分け。その投手と、この試合で投げた投手、2 日連続登板の投手を除く）、6 回まではブルペン全体の平均が投げるとして計算しています（序盤の継投は大きく出やすい）。",
    usage_note: "起用パターン＝そのチームが直近 30 日、この回・この点差でいちばん多く使った投手（使える投手のうち）。2026 年の検証では、監督の選択との一致はモデルの最善候補より高めでした（28.7% と 20.1%）。",
    replay: "▶ 試合を再生", wp_axis_home: h => `▲ ${h}`, wp_axis_away: a => `▼ ${a}`,
    note_head: "📝 試合の解説", note_cap: "Claude（Sonnet 5.5）が、この画面と同じ勝率と試合記録だけを渡されて事前に書いた文章です。数字とスコアは渡した値と一致するものだけを残しています。",
    sum_head: (t, n, r, a, p) => `${t}：采配 ${n} 回（評価できたもの ${r} 回）　モデルの最善と一致 ${a} 回　プラス評価 ${p} 回`,
    sum_cols: ["回", "チーム", "采配", "モデル評価", "最善候補", "最善との差", "起用パターン", "結果", "勝率の変化", "記録"],
    sum_none: "この試合には代打・代走・継投・盗塁・バント・敬遠の記録がありません。",
    sum_pick: "表の行を選ぶと、その局面に移ります。",
    sum_note: "モデル評価＝打席の前に、その采配で采配したチームの勝率が「何もしない」よりどれだけ上がると見ていたか（ポイント）。結果と勝率の変化は、実際に起きたこと（運を含む）。両者は別物です。「対象外」＝前年の記録がない選手か、モデルが扱わない場面（満塁の代走など）。守備位置・休養・故障などはモデルに入っていません。",
    not_rated2: "対象外", same: "采配と同じ",
    calls_title: "モデルから見た各采配", calls_key: "点＝実際の采配　白丸＝同じ種類で最善の候補　右ほど采配したチームに有利（勝率、ポイント）", best_name: "モデルの最善候補",
    miss_head: "モデルならここで動いた：1 ポイント以上の上積みを見ていたのに、その種類の采配がなかった場面（大きい順）",
    miss_none: "そのような場面はありませんでした（基準：1 ポイント以上）。",
    miss_note: "継投は 7 回以降のみ（それより前は大きく出すぎるため）。盗塁は「走れ」の判定のときだけ。押すとその局面へ。",
    win: "勝", loss: "負", vs: "vs", at: "@",
    // calculator
    c_title: "勝率計算（エンジン）", c_sub: n => `MLB の ${n} 打席の推移に当てはめたエンジン。全選手をリーグ平均として扱います。`,
    inning: "イニング", half: "表/裏", outs: "アウト数", diff: "得点差（ホーム − アウェイ）", balls: "ボール", strikes: "ストライク",
    sched: "規定イニング", r1: "1塁", r2: "2塁", r3: "3塁", xr: "延長は走者二塁から（ポストシーズンはオフ）", presets: "プリセット",
    home_leads: n => `ホーム ${n} 点リード`, away_leads: n => `アウェイ ${n} 点リード`, tie: "同点",
    wp_home: "勝利確率（ホーム）", both_wp: (h, a, t) => `ホーム ${h}　アウェイ ${a}（${t}が攻撃中）`, home: "ホーム", away: "アウェイ",
    game_over: n => `試合終了：${n}回以降の裏でホームがリードしています。`, li_name: "レバレッジ指数",
    li_desc: "LI 1.0 = 平均 | 2.0+ = 高プレッシャー | 4.0+ = 超高",
    re_now: (er, p) => `この回の残り期待得点: ${er.toFixed(2)} · 1点以上の確率: ${pc(p)}`,
    tactical: "作戦（エンジン）", no_tactics: "この状況で使える作戦はありません。",
    breakeven: (be, t) => `損益分岐の成功率: ${(100 * be).toFixed(1)}%（${t} の攻撃）`, no_breakeven: "どの成功率でもこの盗塁は得になりません",
    delta_wp: (t, a, b, d) => `${t} の勝利確率: ${a.toFixed(1)}% → ${b.toFixed(1)}%（ΔWP ${sg(d, 1)} pt）`, n_obs: n => `観測されたバント ${n.toLocaleString()} 件`,
    whatif: "仮説分析：次の打席", whatif_sub: t => `打席が次の結果で終わったときの攻撃側（${t}）の勝利確率（この塁上アウト状況で実際に起きた推移の平均）`,
    re24: "期待得点（24 塁上アウト状況）", re24_sub: (h, t) => `この回の残り期待得点 / 1点以上の確率、${h}（${t} の攻撃）`,
    runners: "走者",
  },
  EN: {
    title: "MLB Win Probability Engine", nav_review: "📋 Look back", nav_calc: "⚾ WP calculator",
    footer: "Computed from MLB Stats API data (© MLB Advanced Media, <a href='https://gdx.mlb.com/components/copyright.txt'>terms</a>) and Baseball Savant (via Hugging Face yasumorishima/mlb-stats). Every number is precomputed. Code MIT — <a href='https://github.com/yasumorishima/mlb-win-probability'>GitHub</a>",
    find: "Find by", finds: ["📅 Date", "⚾ Team"], date: "Date", game: "Game", team: "Team", season: "Season",
    none: "No games on this date (only games with data).", loading: "Loading…", failed: "Could not load.",
    views: ["⚾ Moment", "📝 Game summary"], moment: "Moment",
    prev: "◀ Prev", next: "Next ▶", hot: "Biggest moment", decisions: "Bench decisions", pick: "(pick)",
    keys: "Key moments (biggest win-probability swings; tap to jump)",
    actual: "What happened", result: "Result", swing: (team, a, b, d) => `${team} WP ${pc(a)} → ${pc(b)} (${sg(d, 0)})`,
    rated: (d, n, r) => `Model: ${sg(d, 1)} pt (${r} of ${n} candidates)`, rated1: d => `Model: ${sg(d, 1)} pt`,
    not_rated: "(not among the candidates)", steal_call: c => `the model said '${c}'`,
    go: "go", hold: "hold", after_sub: "rated after the earlier substitution in this plate appearance",
    usage: (p, r, n) => `Usage pattern: ${p} (model rank ${r}/${n})`, usage_same: (r, n) => `Matches the usage pattern (model rank ${r}/${n})`,
    top: "Top", bot: "Bot", wp: t => `${t} win prob.`, player: "with players", li: "Leverage",
    li_words: { Low: "Low", Medium: "Medium", High: "High", "Very High": "Very High" },
    pen_note: "WP with players and late-inning bullpen usage (pre-registered, checked on 2026)",
    matchup: p => `Matchups (pitcher ${p})`, now: "now ", nextn: n => `+${n} `,
    off: "Offense", def: "Defense", cannot: "This moment could not be rebuilt (lineups unreadable).",
    opt_key: "blue = helps the batting team, red = helps the fielding team (WP points)",
    opt_key_side: s => `change in the ${s}'s WP vs doing nothing (points)<br>blue = gain, red = loss`,
    post_note: "This game is outside the pre-registered checks (e.g. postseason): the big number is the team-adjusted WP. 'with players' includes the actual players and bullpen, the same calculation as the bench options below.",
    off_s: "batting team", def_s: "fielding team", delta_side: s => `diff. (${s}'s view, pts)`, step: (a, b) => `${a} / ${b}`,
    plan: f => `Expected late-inning arms for ${f} (usage over the last 60 days at the current score; current pitcher excluded)`, others: "others ", inn: i => `${i}th`,
    tables: "Show as tables", opt: "Option", runs: "Runs this half", score1: "P(score)", owp: "Offense WP", delta: "Change (pt)",
    batter: "Batter", on_base: "On base", k: "K", xbh: "XBH", hr: "HR",
    tap: "Tap a point on the chart to jump there.",
    records: d => `Player records through ${d} (the season before this game: no hindsight).`,
    limits: "A pitching change assumes the new pitcher finishes this half; from the 7th the team's usage over the last 60 days at the current score pitches (without him, pitchers already used and anyone who pitched on both previous days), before that the pooled bullpen (early changes look large).",
    usage_note: "Usage pick = the available reliever the team used most over the last 30 days in this inning and score state. In the 2026 check it matched managers more often than the model's best (28.7% vs 20.1%).",
    replay: "▶ Replay game", wp_axis_home: h => `▲ ${h}`, wp_axis_away: a => `▼ ${a}`,
    note_head: "📝 Game note (Japanese)", note_cap: "Written in advance by Claude (Sonnet 5.5) from the same win probabilities and play log as this screen; only notes whose numbers and scores match those inputs are kept.",
    sum_head: (t, n, r, a, p) => `${t}: ${n} calls (${r} rated), matched the model's best ${a}, positive ${p}`,
    sum_cols: ["Inning", "Team", "Call", "Model", "Best candidate", "Gap to best", "Usage pick", "Result", "WP change", "Play-by-play"],
    sum_none: "No pinch hitters, pinch runners, pitching changes, steals, bunts or intentional walks in this game.",
    sum_pick: "Pick a row to jump to that moment.",
    sum_note: "Model = how many WP points the model expected the call to add for the team that made it, before the play. Result and WP change are what happened (luck included); they are different things. 'not rated' = no previous-season record, or a situation the model does not cover (e.g. a pinch runner with the bases loaded). Positions, rest and injuries are not in the model.",
    not_rated2: "not rated", same: "same",
    calls_title: "Each call, as the model saw it", calls_key: "dot = the call made, ring = best candidate of the same kind; right = better for the team that made it (WP points)", best_name: "model's best candidate",
    miss_head: "Where the model would have moved: a gain of 1 point or more and no call of that kind (largest first)",
    miss_none: "None (threshold: 1 point).",
    miss_note: "Pitching changes from the 7th inning only (earlier ones are overstated). Steals only when the call is 'go'. Tap to jump.",
    win: "W", loss: "L", vs: "vs", at: "@",
    c_title: "WP calculator (engine)", c_sub: n => `Fitted to ${n} MLB plate appearances. Every player is league-average to the engine.`,
    inning: "Inning", half: "Half", outs: "Outs", diff: "Score (Home − Away)", balls: "Balls", strikes: "Strikes",
    sched: "Scheduled innings", r1: "1B", r2: "2B", r3: "3B", xr: "Extra innings start with a runner on 2nd (off for postseason)", presets: "Presets",
    home_leads: n => `Home leads by ${n}`, away_leads: n => `Away leads by ${n}`, tie: "Tie game",
    wp_home: "Win Probability (Home)", both_wp: (h, a, t) => `Home ${h} · Away ${a} (${t} batting)`, home: "Home", away: "Away",
    game_over: n => `Game over: the home team leads in the bottom of the ${n}th or later.`, li_name: "Leverage Index",
    li_desc: "LI 1.0 = average | 2.0+ = high pressure | 4.0+ = critical",
    re_now: (er, p) => `Expected runs (rest of half): ${er.toFixed(2)} · P(score): ${pc(p)}`,
    tactical: "Tactics (engine)", no_tactics: "No tactic applies in this situation.",
    breakeven: (be, t) => `Break-even success rate: ${(100 * be).toFixed(1)}% (${t} batting)`, no_breakeven: "No success rate makes this steal pay off",
    delta_wp: (t, a, b, d) => `${t} WP: ${a.toFixed(1)}% → ${b.toFixed(1)}% (ΔWP ${sg(d, 1)} pts)`, n_obs: n => `${n.toLocaleString()} observed bunts`,
    whatif: "What-If: Next Plate Appearance", whatif_sub: t => `Win probability of the batting team (${t}) if the plate appearance ends in... (average over what happened on such plays in this base-out state)`,
    re24: "Run Expectancy (24 base-out states)", re24_sub: (h, t) => `Expected runs in the rest of the half / P(at least one run), ${h} half (${t} batting)`,
    runners: "Runners",
  },
};

// ---------- helpers ----------
let LANG = "JA";
try { LANG = localStorage.getItem("wp_lang") || "JA"; } catch (e) { /* storage blocked */ }
const X = () => TXT[LANG];
const JA = () => LANG === "JA";
function pc(x) { return `${Math.round(100 * x)}%`; }
function sg(x, nd) { const v = Number(x).toFixed(nd); return (x >= 0 && !v.startsWith("-") ? "+" : "") + v; }
function esc(s) { return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function el(html) { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; }
const $app = () => document.getElementById("app");

const cache = new Map();
async function getJSON(url) {
  if (cache.has(url)) return cache.get(url);
  const p = (async () => {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    const buf = new Uint8Array(await r.arrayBuffer());
    let text;
    if (buf[0] === 0x1f && buf[1] === 0x8b) {          // still gzipped (served as application/gzip)
      const ds = new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"));
      text = await new Response(ds).text();
    } else {
      text = new TextDecoder().decode(buf);           // the server already decoded it
    }
    return JSON.parse(text);
  })();
  cache.set(url, p);
  p.catch(() => cache.delete(url));
  return p;
}
const plotReady = () => new Promise(res => { const f = () => (window.Plotly ? res() : setTimeout(f, 50)); f(); });
const PCONF = { displayModeBar: false, responsive: true };
function baseLayout(h) {
  return { height: h, paper_bgcolor: C.surface, plot_bgcolor: C.surface,
    font: { family: "system-ui, -apple-system, Segoe UI, sans-serif", color: C.ink2, size: 13 },
    margin: { l: 48, r: 16, t: 36, b: 36 }, hoverlabel: { bgcolor: "#0a0a1a", font: { color: C.ink } } };
}
function liLabel(li) { return li < 0.5 ? "Low" : li < 1.5 ? "Medium" : li < 3 ? "High" : "Very High"; }

function diamond(r, outs, size = 150) {
  const c = r.map(x => (x ? C.home : "#2c2c3a"));
  let dots = "";
  for (let k = 0; k < 3; k++) dots += `<circle cx="${46 + 22 * k}" cy="140" r="7" fill="${k < outs ? C.away : "#2c2c3a"}"/>`;
  return `<svg width="${size}" height="${size}" viewBox="0 0 150 150" role="img" aria-label="bases">`
    + `<polygon points="75,22 128,75 75,128 22,75" fill="none" stroke="#3a3a55" stroke-width="2"/>`
    + `<rect x="116" y="63" width="22" height="22" rx="3" fill="${c[0]}" transform="rotate(45 127 74)"/>`
    + `<rect x="64" y="11" width="22" height="22" rx="3" fill="${c[1]}" transform="rotate(45 75 22)"/>`
    + `<rect x="12" y="63" width="22" height="22" rx="3" fill="${c[2]}" transform="rotate(45 23 74)"/>`
    + `<polygon points="75,120 68,127 75,134 82,127" fill="#f0efec"/>${dots}</svg>`;
}

// ---------- state & routing ----------
const S = { view: "review", seasons: null, idx: {}, find: 0, season: null, date: null, team: null, pk: null,
  game: null, k: 0, gview: 0 };

function setHash() {
  const h = S.view === "calc" ? "#calc" : (S.pk ? `#review/${S.pk}/${S.k}${S.gview ? "/s" : ""}` : "#review");
  if (location.hash !== h) history.replaceState(null, "", h);
}
function readHash() {
  const p = location.hash.replace(/^#/, "").split("/");
  S.view = p[0] === "calc" ? "calc" : "review";
  if (S.view === "review" && p[1]) { S.pk = +p[1]; S.k = +(p[2] || 0); S.gview = p[3] === "s" ? 1 : 0; }
}

function chrome() {
  document.documentElement.lang = JA() ? "ja" : "en";
  document.getElementById("title").textContent = X().title;
  document.getElementById("nav-review").textContent = X().nav_review;
  document.getElementById("nav-calc").textContent = X().nav_calc;
  document.getElementById("nav-review").classList.toggle("on", S.view === "review");
  document.getElementById("nav-calc").classList.toggle("on", S.view === "calc");
  document.querySelectorAll(".lang button").forEach(b => b.classList.toggle("on", b.dataset.lang === LANG));
  document.getElementById("footer").innerHTML = X().footer;
}

async function render() {
  chrome();
  try {
    if (S.view === "calc") await renderCalc(); else await renderReview();
  } catch (e) {
    console.error(e);
    $app().innerHTML = `<p class="muted">${esc(X().failed)} ${esc(e.message)}</p>`;
  }
  setHash();
}

// ---------- look-back: finding a game ----------
async function seasons() {
  if (!S.seasons) S.seasons = await getJSON("data/index/seasons.json");
  return S.seasons;
}
async function seasonIndex(s) {
  if (!S.idx[s]) S.idx[s] = await getJSON(`data/index/${s}.json`);
  return S.idx[s];
}
function gameLabel(g) { return `${g.an} @ ${g.hn}  ${g.as}-${g.hs}`; }
function teamGameLabel(g, tid) {
  const home = g.hid === tid, opp = home ? g.a : g.h;
  const own = home ? g.hs : g.as, oth = home ? g.as : g.hs;
  return `${g.date.slice(5).replace("-", "/")} ${home ? X().vs : X().at} ${opp}  ${own}-${oth} ${own > oth ? X().win : X().loss}`;
}

async function renderReview() {
  const x = X();
  const ss = await seasons();
  if (S.season == null) S.season = ss.seasons[0];
  let idx = await seasonIndex(S.season);
  if (S.pk && !idx.find(g => g.pk === S.pk)) {          // a game from the URL: find its season
    for (const s of ss.seasons) {
      const ix = await seasonIndex(s);
      if (ix.find(g => g.pk === S.pk)) { S.season = s; idx = ix; break; }
    }
  }
  const cur = idx.find(g => g.pk === S.pk);
  if (cur) { S.date = cur.date; }
  if (!S.date || !idx.some(g => g.date === S.date)) S.date = idx.length ? idx[0].date : null;
  const teams = new Map();
  for (const g of idx) { teams.set(g.hid, g.hn); teams.set(g.aid, g.an); }
  const tlist = [...teams.entries()].sort((a, b) => a[1].localeCompare(b[1]));
  if (S.team == null || !teams.has(S.team)) S.team = cur ? cur.hid : (tlist[0] || [null])[0];
  const pool = S.find === 0 ? idx.filter(g => g.date === S.date) : idx.filter(g => g.hid === S.team || g.aid === S.team);
  if (!S.pk || !pool.some(g => g.pk === S.pk)) { if (pool.length) { S.pk = pool[0].pk; S.k = 0; S.gview = 0; } }
  const dates = idx.map(g => g.date);
  const root = el(`<div>
    <div class="row">
      <label>${esc(x.find)}<span class="seg" id="find">${x.finds.map((f, i) => `<button type="button" data-i="${i}" class="${i === S.find ? "on" : ""}">${esc(f)}</button>`).join("")}</span></label>
      <label>${esc(x.season)}<select id="season">${ss.seasons.map(s => `<option ${s === S.season ? "selected" : ""}>${s}</option>`).join("")}</select></label>
      ${S.find === 0
        ? `<label>${esc(x.date)}<input type="date" id="date" value="${S.date || ""}" min="${dates[dates.length - 1] || ""}" max="${dates[0] || ""}"></label>`
        : `<label>${esc(x.team)}<select id="team">${tlist.map(([id, n]) => `<option value="${id}" ${id === S.team ? "selected" : ""}>${esc(n)}</option>`).join("")}</select></label>`}
      <label style="flex:1;min-width:220px">${esc(x.game)}<select id="game">${pool.map(g => `<option value="${g.pk}" ${g.pk === S.pk ? "selected" : ""}>${esc(S.find === 0 ? gameLabel(g) : teamGameLabel(g, S.team))}</option>`).join("")}</select></label>
    </div>
    <div id="gamebox"></div></div>`);
  $app().replaceChildren(root);
  root.querySelectorAll("#find button").forEach(b => b.onclick = () => { S.find = +b.dataset.i; render(); });
  root.querySelector("#season").onchange = e => { S.season = +e.target.value; S.date = null; S.pk = null; render(); };
  const d = root.querySelector("#date");
  if (d) d.onchange = e => { S.date = e.target.value; S.pk = null; render(); };
  const t = root.querySelector("#team");
  if (t) t.onchange = e => { S.team = +e.target.value; S.pk = null; render(); };
  root.querySelector("#game").onchange = e => { S.pk = +e.target.value; S.k = 0; S.gview = 0; render(); };
  const box = root.querySelector("#gamebox");
  if (!pool.length || !S.pk) { box.innerHTML = `<p class="muted">${esc(x.none)}</p>`; return; }
  box.innerHTML = `<p class="muted">${esc(x.loading)}</p>`;
  const pk = S.pk;
  const g = await getJSON(`data/games/${S.season}/${pk}.json.gz`);
  if (S.pk !== pk) return;
  S.game = g;
  S.k = Math.max(0, Math.min(S.k, g.tl.length - 1));
  await drawGame(box);
}

// ---------- look-back: one game ----------
function innLabel(t) { return JA() ? `${t.i}回${t.h === "t" ? "表" : "裏"}` : `${t.h === "t" ? "T" : "B"}${t.i}`; }
function momentLabel(t) {
  const half = JA() ? (t.h === "t" ? "表" : "裏") : (t.h === "t" ? "T" : "B");
  const inn = JA() ? `${t.i}${half}` : `${half}${t.i}`;
  const outs = JA() ? `${t.o}死` : `${t.o} out`;
  const b = (JA() ? ["一", "二", "三"] : ["1", "2", "3"]).filter((_, j) => t.r[j]).join("") || (JA() ? "走者なし" : "empty");
  return `${inn} ${outs} ${b} — ${t.b}`;
}
function keyMoments(g, n = 5) {
  const sw = [];
  g.tl.forEach((t, k) => { if (k + 1 < g.wp.length) { const d = 100 * (g.wp[k + 1] - g.wp[k]); sw.push([k, t.h === "b" ? d : -d]); } });
  return sw.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, n).sort((a, b) => a[0] - b[0]);
}
function shortOpt(o) {
  if (o.k === "steal") return JA() ? (o.o.includes("steal_2b") ? "二盗" : "三盗") : o.o.split(":")[0].replace(/_/g, " ");
  return JA() ? o.lj : o.le;
}
function rateText(dec) {
  const x = X(), r = dec.r;
  if (!dec.rated) return "";
  let s;
  if (!r) s = x.not_rated;
  else if (dec.t === "steal") s = x.steal_call(r.call === "go" ? x.go : x.hold) + (JA() ? `（${pc(r.psu)} / ${pc(r.be)}）` : ` (${pc(r.psu)} / ${pc(r.be)})`);
  else if (r.rank == null) s = x.rated1(r.g);
  else s = x.rated(r.g, r.n, r.rank);
  if (dec.after) s += JA() ? `（${x.after_sub}）` : ` (${x.after_sub})`;
  if (dec.u) s += "　／　" + (dec.u.same ? x.usage_same(dec.u.rank, dec.u.n) : x.usage(JA() ? dec.u.j : dec.u.e, dec.u.rank, dec.u.n));
  return s;
}

async function drawGame(box) {
  const x = X(), g = S.game, m = g.meta;
  box.replaceChildren();
  if (m.note) box.append(el(`<details open><summary>${esc(x.note_head)}</summary><div class="note">${esc(m.note)}<div class="muted small" style="margin-top:6px">${esc(x.note_cap)}</div></div></details>`));
  const seg = el(`<div class="seg" style="margin:6px 0">${x.views.map((v, i) => `<button type="button" data-i="${i}" class="${i === S.gview ? "on" : ""}">${esc(v)}</button>`).join("")}</div>`);
  seg.querySelectorAll("button").forEach(b => b.onclick = () => { S.gview = +b.dataset.i; drawGame(box); setHash(); });
  box.append(seg);
  const body = el(`<div></div>`);
  box.append(body);
  await plotReady();
  if (S.gview === 1) drawSummary(body); else drawMoment(body);
  setHash();
}

function jump(k, toMoment = true, scrollTop = true) {
  S.k = k;
  if (toMoment) S.gview = 0;
  const y = window.scrollY;
  drawGame(document.getElementById("gamebox")).then(() => { if (!scrollTop) window.scrollTo({ top: y }); });
  if (scrollTop) window.scrollTo({ top: 0, behavior: "smooth" });
}

function drawMoment(body) {
  const x = X(), g = S.game, m = g.meta, n = g.tl.length, k = S.k, t = g.tl[k];
  const decKs = g.tl.map((t_, j) => (t_.ndec.length ? j : null)).filter(j => j !== null);
  const decName = d => (JA() ? (DEC_JA[d] || d) : d);
  const nav = el(`<div>
    <div class="row">
      <button class="b" id="prev">${esc(x.prev)}</button><button class="b" id="next">${esc(x.next)}</button>
      <button class="b" id="hot">${esc(x.hot)}</button>
      <label style="flex:1;min-width:220px">${esc(x.decisions)}<select id="dec"><option value="">${esc(x.pick)}</option>${decKs.map(j => `<option value="${j}" ${j === k ? "selected" : ""}>${esc(momentLabel(g.tl[j]) + "  ・" + g.tl[j].ndec.map(decName).join("／"))}</option>`).join("")}</select></label>
    </div>
    <div class="muted small">${esc(x.keys)}</div>
    <div class="keys">${keyMoments(g).map(([kk, dd]) => `<button class="b ${kk === k ? "on" : ""}" data-k="${kk}" title="${esc(g.tl[kk].x)}">${esc(innLabel(g.tl[kk]).replace("回", ""))} ${sg(dd, 0)}</button>`).join("")}</div>
    <input type="range" class="slider" id="slider" min="0" max="${n - 1}" value="${k}" aria-label="${esc(x.moment)}">
    <div><b>${esc(x.moment)}:</b> ${esc(momentLabel(t))}</div></div>`);
  body.append(nav);
  nav.querySelector("#prev").onclick = () => k > 0 && jump(k - 1);
  nav.querySelector("#next").onclick = () => k < n - 1 && jump(k + 1);
  nav.querySelector("#hot").onclick = () => jump(g.li.reduce((b, v, j) => (v > g.li[b] ? j : b), 0));
  nav.querySelector("#dec").onchange = e => e.target.value !== "" && jump(+e.target.value);
  nav.querySelectorAll(".keys button").forEach(b => b.onclick = () => jump(+b.dataset.k));
  const sl = nav.querySelector("#slider");
  sl.oninput = () => { nav.lastElementChild.innerHTML = `<b>${esc(x.moment)}:</b> ${esc(momentLabel(g.tl[+sl.value]))}`; };
  sl.onchange = () => jump(+sl.value, true);

  const sticky = el(`<div class="stickynav"><button class="b" id="sprev" ${k ? "" : "disabled"}>${esc(x.prev)}</button>
    <span class="small ink2">${esc(innLabel(t))} ${esc(x.step(k + 1, n))}</span>
    <button class="b" id="snext" ${k < n - 1 ? "" : "disabled"}>${esc(x.next)}</button></div>`);
  body.append(sticky);
  sticky.querySelector("#sprev").onclick = () => k > 0 && jump(k - 1, true, false);
  sticky.querySelector("#snext").onclick = () => k < n - 1 && jump(k + 1, true, false);
  const prev = k ? g.tl[k - 1] : null;
  const hs = prev ? prev.hs : 0, as = prev ? prev.as : 0;
  const batHome = t.h === "b", batTeam = batHome ? m.hteam : m.ateam, fldTeam = batHome ? m.ateam : m.hteam;
  const mm = g.m[k], opts = mm && mm.opt, mu = mm && mm.mu;
  // what happened
  const lines = t.dec.map(d => `<li><b>${esc(decName(d.t))}</b> — ${esc(d.x)}<br><span class="ink2">${esc(rateText(d))}</span></li>`).join("");
  let swing = "";
  if (k + 1 < g.wp.length) {
    const a = g.wp[k], b = g.wp[k + 1];
    const [aw, bw] = batHome ? [a, b] : [1 - a, 1 - b];
    swing = x.swing(batTeam, aw, bw, 100 * (bw - aw));
  }
  body.append(el(`<div class="actual"><div><b>${esc(x.actual)}</b></div>${lines ? `<ul>${lines}</ul>` : ""}
    <div>${esc(x.result)}: ${t.e ? `<b>${esc(evName(t.e))}</b>　` : ""}<span class="${JA() ? "ink2 small" : ""}">${esc(t.x)}</span></div><div class="ink2">${esc(swing)}</div></div>`));
  if (!mm) body.append(el(`<p class="muted small">${esc(x.cannot)}</p>`));
  // cards
  const home = g.wp[k], batWp = batHome ? home : 1 - home;
  const playerWp = !g.pen[k] && opts && opts.off.length ? opts.off[0].w : null;
  const li = g.li[k], hot = li >= 1.5;
  const cards = el(`<div class="grid3">
    <div class="card"><div class="ink2">${esc(m.ateam)} @ ${esc(m.hteam)}</div>
      <div class="score">${as} – ${hs}</div>
      <div class="ink2" style="font-size:1.2rem">${t.i}${t.h === "t" ? x.top : x.bot}</div>${diamond(t.r, Math.min(t.o, 3))}</div>
    <div class="card"><div class="ink2">${esc(x.wp(batTeam))}</div>
      <div class="wpbig">${pc(batWp)}</div>
      ${playerWp != null ? `<div class="ink2">${esc(x.player)} <b style="color:${C.ink}">${pc(playerWp)}</b></div><div class="muted small">${esc(x.post_note)}</div>` : ""}
      ${g.pen[k] ? `<div class="muted small">${esc(x.pen_note)}</div>` : ""}
      <div class="li ${hot ? "li-hot" : ""}"><span class="ink2">${esc(x.li)}</span> <b>${li.toFixed(1)}</b> <span class="muted">${esc(x.li_words[liLabel(li)])}</span></div></div>
    <div class="card" id="mu"></div></div>`);
  body.append(cards);
  if (mu) {
    cards.querySelector("#mu").append(el(`<div><b>${esc(x.matchup(mu.pit))}</b></div>`));
    const div = el(`<div class="chart"></div>`);
    cards.querySelector("#mu").append(div);
    figMatchups(div, mu);
  } else if (!opts) cards.querySelector("#mu").append(el(`<p class="muted">${esc(x.cannot)}</p>`));
  // WP chart
  const wpdiv = el(`<div class="chart card" style="margin-top:12px;padding:4px"></div>`);
  body.append(wpdiv);
  figWP(wpdiv, g, k);
  body.append(el(`<p class="muted small">${esc(x.tap)}</p>`));
  if (opts) {
    for (const o of opts.off) if (o.k === "steal") body.append(el(stealBadge(o)));
    const two = el(`<div class="grid2"><div class="chart card" style="padding:4px"></div><div class="chart card" style="padding:4px"></div></div>`);
    body.append(two);
    figOptions(two.children[0], opts.off, `${x.off}（${opts.bat}）`, 1, x.off_s);
    figOptions(two.children[1], opts.def, `${x.def}（${opts.pit}）`, -1, x.def_s);
    if (opts.plan) {
      body.append(el(`<div class="card plan" style="margin-top:8px;font-size:14px"><div class="ink2 small" style="margin-bottom:4px">${esc(x.plan(fldTeam))}</div>
        ${opts.plan.map(p => `<div><span class="inn">${esc(x.inn(p.i))}</span>${p.rows.map(([nm, v]) => `${esc(nm)} <b>${pc(v)}</b>`).concat([x.others + pc(p.other)]).join(" · ")}</div>`).join("")}</div>`));
    }
    const rows = (list, sign, side) => `<table class="t"><tr><th>${esc(x.opt)}</th><th>${esc(x.runs)}</th><th>${esc(x.score1)}</th><th>${esc(x.owp)}</th><th>${esc(x.delta_side(side))}</th></tr>`
      + list.map(o => `<tr><td>${esc(JA() ? o.lj : o.le)}</td><td>${o.rm == null ? "" : o.rm.toFixed(2)}</td><td>${o.ps == null ? "" : pc(o.ps)}</td><td>${(100 * o.w).toFixed(1)}%</td><td>${sg(sign * 100 * o.d, 1)}</td></tr>`).join("") + "</table>";
    const mut = mu ? `<table class="t"><tr><th>${esc(x.batter)}</th><th>${esc(x.on_base)}</th><th>${esc(x.k)}</th><th>${esc(x.xbh)}</th><th>${esc(x.hr)}</th></tr>`
      + mu.rows.map(r => `<tr><td>${esc((r.o === 0 ? x.now : x.nextn(r.o)) + r.n)}</td><td>${pc(r.p_on_base)}</td><td>${pc(r.p_k)}</td><td>${pc(r.p_xbh)}</td><td>${(100 * r.p_hr).toFixed(1)}%</td></tr>`).join("") + "</table>" : "";
    body.append(el(`<details><summary>${esc(x.tables)}</summary><div class="tablewrap">${mut}${rows(opts.off, 1, x.off_s)}${rows(opts.def, -1, x.def_s)}</div></details>`));
    body.append(el(`<p class="muted small">${esc(x.records(opts.rec) + " " + x.limits + (t.dec.some(d => d.t === "pitch_change") ? " " + x.usage_note : ""))}</p>`));
  }
}

function stealBadge(o) {
  const go = o.go, color = go ? C.home : C.away;
  const word = JA() ? (go ? "走れ" : "走るな") : (go ? "GO" : "HOLD");
  const what = JA() ? (o.o.includes("steal_2b") ? "二盗" : "三盗") : (o.o.includes("steal_2b") ? "steal 2B" : "steal 3B");
  const nums = JA() ? `成功見込み ${pc(o.psu)} ／ 必要 ${pc(o.be)}` : `est. ${pc(o.psu)} / needed ${pc(o.be)}`;
  return `<div class="badge" style="border-color:${color}"><b style="color:${color}">${go ? "▶" : "■"} ${what}：${word}</b><span class="ink2" style="margin-left:12px">${nums}</span></div>`;
}

// ---------- charts (ports of bench_viz.py) ----------
function figWP(div, g, mark) {
  const x = X(), m = g.meta;
  const xs = g.wp.map((_, i) => i), ys = g.wp.map(v => 100 * v);
  const lab = t => (JA() ? `${t.i}${t.h === "t" ? "表" : "裏"}` : `${t.h === "t" ? "T" : "B"}${t.i}`);
  const hover = g.wp.map((w, i) => {
    if (!i) return `${m.hteam}: ${Math.round(100 * w)}%`;
    const t = g.tl[i - 1];
    return `${lab(t)} ${esc(evName(t.e))}<br>${esc((t.x || "").slice(0, 90))}<br>${esc(m.hteam)}: ${Math.round(100 * w)}% (${sg(Math.round(100 * (w - g.wp[i - 1])), 0)})`;
  });
  const sw = [];
  const gap = Math.max(4, Math.floor(g.wp.length / 12));
  const cand = xs.slice(1).sort((a, b) => Math.abs(g.wp[b] - g.wp[b - 1]) - Math.abs(g.wp[a] - g.wp[a - 1]));
  for (const i of cand) { if (sw.every(j => Math.abs(i - j) >= gap)) sw.push(i); if (sw.length === 3) break; }
  const tr = [
    { x: xs, y: ys.map(v => Math.max(v, 50)), mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
    { x: xs, y: xs.map(() => 50), mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: "rgba(57,135,229,0.22)", hoverinfo: "skip", showlegend: false },
    { x: xs, y: ys.map(v => Math.min(v, 50)), mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: "rgba(230,103,103,0.22)", hoverinfo: "skip", showlegend: false },
    { x: xs, y: ys, mode: "lines+markers", line: { color: C.ink, width: 2 }, marker: { size: 9, color: "rgba(0,0,0,0)" }, hovertext: hover, hoverinfo: "text", showlegend: false },
    { x: sw, y: sw.map(i => ys[i]), mode: "markers+text", hoverinfo: "skip", showlegend: false,
      marker: { size: 11, color: sw.map(i => (g.wp[i] > g.wp[i - 1] ? C.home : C.away)), line: { color: C.surface, width: 2 } },
      text: sw.map(i => `${lab(g.tl[i - 1])} ${sg(Math.round(100 * (g.wp[i] - g.wp[i - 1])), 0)}`), textposition: "top center", textfont: { color: C.ink, size: 12 } },
    { x: [mark], y: [ys[mark]], mode: "markers", marker: { size: 16, color: C.ink, line: { color: C.surface, width: 3 } }, hoverinfo: "skip", showlegend: false },
  ];
  const lay = Object.assign(baseLayout(300), {
    xaxis: { showgrid: false, zeroline: false, showticklabels: false, range: [0, Math.max(xs.length - 1, 1) + 1], fixedrange: true },
    yaxis: { range: [0, 100], ticksuffix: "%", gridcolor: C.grid, zeroline: false, tickvals: [0, 25, 50, 75, 100], fixedrange: true },
    hovermode: "x unified",
    shapes: [{ type: "line", x0: mark, x1: mark, yref: "paper", y0: 0, y1: 1, line: { color: C.ink, width: 1, dash: "dot" } }],
    annotations: [
      { xref: "paper", yref: "y", x: 0.005, y: 96, text: x.wp_axis_home(m.hteam), showarrow: false, xanchor: "left", font: { color: C.home, size: 12 } },
      { xref: "paper", yref: "y", x: 0.005, y: 4, text: x.wp_axis_away(m.ateam), showarrow: false, xanchor: "left", font: { color: C.away, size: 12 } }],
    updatemenus: [{ type: "buttons", showactive: false, x: 1.0, y: 1.14, xanchor: "right", yanchor: "top", bgcolor: C.surface2, bordercolor: C.grid,
      font: { color: C.ink, size: 12 }, buttons: [{ label: x.replay, method: "animate",
        args: [null, { frame: { duration: 70, redraw: false }, transition: { duration: 0 }, fromcurrent: false, mode: "immediate" }] }] }],
  });
  const steps = [...new Set(Array.from({ length: 25 }, (_, j) => Math.max(2, Math.round(xs.length * (j + 1) / 25))).concat([xs.length]))].sort((a, b) => a - b);
  const frames = steps.map(nn => ({ name: String(nn), data: [{ x: xs.slice(0, nn), y: ys.slice(0, nn), mode: "lines" }], traces: [3] }));
  Plotly.newPlot(div, tr, lay, PCONF).then(() => Plotly.addFrames(div, frames));
  div.on("plotly_click", ev => {
    const p = ev.points && ev.points[0];
    if (!p) return;
    const j = Math.round(p.x);
    if (j >= 0 && j < g.tl.length && j !== S.k) jump(j);
  });
}

function figOptions(div, rows, title, sign = 1, side = "") {
  // r.d is the change in the batting team's WP; sign -1 shows it from the fielding team's side (positive = good for them)
  const x = X();
  rows = rows.filter(r => r.k !== "none").sort((a, b) => sign * (a.d - b.d));   // best for this side at the bottom = top of the chart
  const labels = rows.map(shortOpt), vals = rows.map(r => sign * 100 * r.d);
  const span = Math.max(...vals.map(Math.abs), 0.5) * 1.6;
  const lay = Object.assign(baseLayout(Math.max(140, 34 * rows.length + 80)), {
    margin: { l: 48, r: 16, t: 70, b: 36 },
    title: { text: `${esc(title)}<br><span style='font-size:11px;color:${C.ink2}'>${side ? x.opt_key_side(esc(side)) : esc(x.opt_key)}</span>`, font: { color: C.ink, size: 14 }, x: 0, xanchor: "left" },
    xaxis: { range: [-span, span], gridcolor: C.grid, zeroline: true, zerolinecolor: C.muted, zerolinewidth: 1, ticksuffix: " pt", fixedrange: true },
    yaxis: { automargin: true, tickfont: { color: C.ink, size: 12 }, fixedrange: true }, bargap: 0.35 });
  Plotly.newPlot(div, [{ type: "bar", x: vals, y: labels, orientation: "h", width: 0.6,
    marker: { color: vals.map(v => (v >= 0 ? C.home : C.away)), line: { color: C.surface, width: 2 } },
    text: vals.map(v => (Math.abs(v) >= 0.95 ? sg(v, 1) : sg(v, 2))), textposition: "outside", cliponaxis: false, textfont: { color: C.ink, size: 12 },
    hovertemplate: "%{y}: %{x:+.2f} pt<extra></extra>" }], lay, PCONF);
}

function figMatchups(div, mu) {
  const x = X();
  const names = mu.rows.map(r => (r.o === 0 ? x.now : x.nextn(r.o)) + r.n).reverse();
  const groups = [["p_k"], ["p_bb"], ["p_1b"], ["p_2b", "p_3b"], ["p_hr"], ["p_out"]];
  const lab = JA() ? OUTCOME_JA : OUTCOME_EN;
  const tr = groups.map((cols, j) => {
    const v = mu.rows.map(r => 100 * cols.reduce((s, c) => s + (c === "p_2b" || c === "p_3b" ? (r[c] ?? 0) : r[c]), 0)).reverse();
    return { type: "bar", x: v, y: names, orientation: "h", name: lab[j], marker: { color: OUTCOME_COLORS[j], line: { color: C.surface, width: 2 } },
      text: v.map(z => (z >= 6 ? z.toFixed(0) : "")), textposition: "inside", insidetextanchor: "middle", textfont: { color: "#ffffff", size: 11 },
      hovertemplate: "%{y}<br>" + lab[j] + ": %{x:.1f}%<extra></extra>" };
  });
  const lay = Object.assign(baseLayout(110 + 46 * names.length), { barmode: "stack", bargap: 0.3,
    xaxis: { range: [0, 100], ticksuffix: "%", gridcolor: C.grid, zeroline: false, fixedrange: true },
    yaxis: { automargin: true, tickfont: { color: C.ink, size: 12 }, fixedrange: true },
    legend: { orientation: "h", y: -0.12, yanchor: "top", x: 0, font: { color: C.ink2, size: 12 }, traceorder: "normal" },
    margin: { l: 48, r: 16, t: 10, b: 70 } });
  Plotly.newPlot(div, tr, lay, PCONF);
}

function figCalls(div, pts, home, away) {
  const x = X();
  const rows = pts.slice().reverse(), y = rows.map((_, i) => i), tr = [];
  rows.forEach((r, i) => {
    if (r.bg != null && Math.abs(r.bg - r.g) > 1e-9)
      tr.push({ x: [r.g, r.bg], y: [i, i], mode: "lines", line: { color: C.muted, width: 2 }, hoverinfo: "skip", showlegend: false });
  });
  const best = rows.map((r, i) => [r, i]).filter(([r]) => r.bg != null);
  if (best.length) tr.push({ x: best.map(([r]) => r.bg), y: best.map(([, i]) => i), mode: "markers", name: x.best_name,
    marker: { size: 12, color: C.surface, line: { color: C.ink2, width: 2 } }, customdata: best.map(([r]) => r.bl || ""),
    hovertemplate: "%{customdata}: %{x:+.2f} pt<extra></extra>" });
  for (const [side, name, color] of [["away", away, C.away], ["home", home, C.home]]) {
    const p = rows.map((r, i) => [r, i]).filter(([r]) => r.side === side);
    if (!p.length) continue;
    tr.push({ x: p.map(([r]) => r.g), y: p.map(([, i]) => i), mode: "markers", name, marker: { size: 13, color, line: { color: C.surface, width: 2 } },
      customdata: p.map(([r]) => r.label), hovertemplate: "%{customdata}: %{x:+.2f} pt<extra></extra>" });
  }
  const vals = rows.map(r => r.g).concat(rows.filter(r => r.bg != null).map(r => r.bg));
  const span = Math.max(...vals.map(Math.abs), 0.5) * 1.25;
  const lay = Object.assign(baseLayout(Math.max(180, 30 * rows.length + 110)), {
    margin: { l: 48, r: 16, t: 64, b: 36 },
    title: { text: `${esc(x.calls_title)}<br><span style='font-size:11px;color:${C.ink2}'>${esc(x.calls_key)}</span>`, font: { color: C.ink, size: 14 }, x: 0, xanchor: "left" },
    xaxis: { range: [-span, span], gridcolor: C.grid, zeroline: true, zerolinecolor: C.muted, zerolinewidth: 1, ticksuffix: " pt", fixedrange: true },
    yaxis: { tickvals: y, ticktext: rows.map(r => esc(r.label)), automargin: true, tickfont: { color: C.ink, size: 12 }, showgrid: false, fixedrange: true },
    legend: { orientation: "h", y: -0.12, x: 0, font: { color: C.ink2 } } });
  Plotly.newPlot(div, tr, lay, PCONF);
}

// ---------- look-back: game summary ----------
function drawSummary(body) {
  const x = X(), g = S.game, m = g.meta, rows = g.rev;
  const team = { home: m.home.name, away: m.away.name };
  const kind = d => (JA() ? (DEC_JA[d] || d) : d.replace(/_/g, " "));
  if (!rows.length) body.append(el(`<p class="muted">${esc(x.sum_none)}</p>`));
  else {
    for (const side of ["away", "home"]) {
      const mine = rows.filter(r => r.s === side), rated = mine.filter(r => r.r);
      body.append(el(`<p>${esc(x.sum_head(team[side], mine.length, rated.length, rated.filter(r => r.r.agree).length, rated.filter(r => r.r.g > 0).length))}</p>`));
    }
    const pts = rows.filter(r => r.r).map(r => {
      let me = JA() ? r.r.mej : r.r.mee;
      if (["steal", "bunt", "intentional_walk"].includes(r.t)) me = kind(r.t);
      return { label: `${innLabel(g.tl[r.k])} ${me}`, side: r.s, g: r.r.g, bg: r.r.bg ?? null, bl: JA() ? r.r.bj : r.r.be_ };
    });
    if (pts.length) { const d = el(`<div class="chart card" style="padding:4px"></div>`); body.append(d); figCalls(d, pts, team.home, team.away); }
    const c = x.sum_cols;
    const trs = rows.map((r, i) => {
      const rt = r.r;
      let model, best = "", gap = "";
      if (!rt) model = x.not_rated2;
      else if (r.t === "steal") model = `${sg(rt.g, 2)}（${rt.call === "go" ? x.go : x.hold} ${pc(rt.psu)}/${pc(rt.be)}）`;
      else {
        model = sg(rt.g, 2) + (rt.rank ? `（${rt.rank}/${rt.n}）` : "");
        best = (JA() ? rt.bj : rt.be_) || "";
        gap = rt.bg != null ? sg(rt.g - rt.bg, 2) : "";
      }
      const me = rt && ["pinch", "pitch_change"].includes(r.t) ? (JA() ? rt.mej : rt.mee) : kind(r.t);
      const up = r.u ? (r.u.same ? x.same : (JA() ? r.u.j : r.u.e)) : "";
      const cells = [innLabel(g.tl[r.k]), team[r.s], me, model, best, gap, up, r.e ? evName(r.e) : "", r.sw == null ? "" : sg(r.sw, 1), r.x];
      return `<tr class="click" data-i="${i}">${cells.map((v, j) => `<td data-l="${esc(c[j])}" class="${v === "" || v == null ? "empty" : ""}${j === 9 ? " pbp" : ""}">${esc(v ?? "")}</td>`).join("")}</tr>`;
    }).join("");
    const tb = el(`<div class="tablewrap" style="margin-top:8px"><table class="t sum"><tr>${c.map(h => `<th>${esc(h)}</th>`).join("")}</tr>${trs}</table></div>`);
    tb.querySelectorAll("tr.click").forEach(tr => tr.onclick = () => jump(rows[+tr.dataset.i].k));
    body.append(tb);
    body.append(el(`<p class="muted small">${esc(x.sum_pick + " " + x.sum_note)}</p>`));
  }
  body.append(el(`<h3>${esc(x.miss_head)}</h3>`));
  if (!g.miss.length) body.append(el(`<p class="muted small">${esc(x.miss_none)}</p>`));
  const ml = el(`<div class="miss"></div>`);
  g.miss.forEach(mr => {
    const b = el(`<button class="b">${esc(`${momentLabel(g.tl[mr.k])}　${team[mr.s]}：${JA() ? mr.j : mr.en}　${sg(mr.g, 1)} ${JA() ? "ポイント" : "pt"}`)}</button>`);
    b.onclick = () => jump(mr.k);
    ml.append(b);
  });
  body.append(ml);
  body.append(el(`<p class="muted small">${esc(x.miss_note)}</p>`));
}

// ---------- WP calculator ----------
const CS = { inning: 9, half: 1, outs: 1, r: [1, 0, 0], diff: -1, balls: 0, strikes: 0, sched: 9, xr: true };
function rowIndex(half, outs, rc, diff, b, s) { return ((((half * 3 + outs) * 8 + rc) * 21 + diff + 10) * 4 + b) * 3 + s; }

async function renderCalc() {
  const x = X();
  const meta = await getJSON("data/calc/meta.json");
  const opt = (vals, cur, f = v => v) => vals.map(v => `<option value="${v}" ${v === cur ? "selected" : ""}>${esc(f(v))}</option>`).join("");
  const range = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);
  const root = el(`<div>
    <h2>${esc(x.c_title)}</h2><p class="muted small">${esc(x.c_sub(meta.engine.n_pa.toLocaleString()))}</p>
    <div class="row">
      <label>${esc(x.inning)}<select id="inning">${opt(range(1, 20), CS.inning)}</select></label>
      <label>${esc(x.half)}<select id="half">${opt([0, 1], CS.half, v => (v ? x.bot : x.top))}</select></label>
      <label>${esc(x.outs)}<select id="outs">${opt([0, 1, 2], CS.outs)}</select></label>
      <label>${esc(x.balls)}<select id="balls">${opt([0, 1, 2, 3], CS.balls)}</select></label>
      <label>${esc(x.strikes)}<select id="strikes">${opt([0, 1, 2], CS.strikes)}</select></label>
      <label>${esc(x.sched)}<select id="sched">${opt([9, 7], CS.sched)}</select></label>
    </div>
    <div class="row">
      <label style="flex:1;min-width:240px">${esc(x.diff)}: <b id="diffv">${sg(CS.diff, 0)}</b><input type="range" class="slider" id="diff" min="-10" max="10" value="${CS.diff}"></label>
    </div>
    <div class="row checks">
      <span class="ink2">${esc(x.runners)}:</span>
      ${["r1", "r2", "r3"].map((r, j) => `<label><input type="checkbox" data-j="${j}" ${CS.r[j] ? "checked" : ""}>${esc(x[r])}</label>`).join("")}
      <label><input type="checkbox" id="xr" ${CS.xr ? "checked" : ""}>${esc(x.xr)}</label>
    </div>
    <div class="row"><span class="ink2 small">${esc(x.presets)}:</span>
      ${Object.entries(meta.scenarios).map(([k, v]) => `<button class="b" data-preset="${esc(k)}">${esc(JA() ? v.ja : v.en)}</button>`).join("")}</div>
    <div id="calcout"><p class="muted">${esc(x.loading)}</p></div></div>`);
  $app().replaceChildren(root);
  const upd = () => { drawCalc(meta).catch(e => { root.querySelector("#calcout").innerHTML = `<p class="muted">${esc(x.failed)} ${esc(e.message)}</p>`; }); };
  for (const id of ["inning", "half", "outs", "balls", "strikes", "sched"]) root.querySelector("#" + id).onchange = e => { CS[id] = +e.target.value; upd(); };
  root.querySelector("#diff").oninput = e => { CS.diff = +e.target.value; root.querySelector("#diffv").textContent = sg(CS.diff, 0); upd(); };
  root.querySelectorAll("input[data-j]").forEach(c => c.onchange = () => { CS.r[+c.dataset.j] = c.checked ? 1 : 0; upd(); });
  root.querySelector("#xr").onchange = e => { CS.xr = e.target.checked; upd(); };
  root.querySelectorAll("button[data-preset]").forEach(b => b.onclick = () => {
    const s = meta.scenarios[b.dataset.preset].state;
    Object.assign(CS, { inning: Math.min(20, s.inning), half: s.top_bottom === "top" ? 0 : 1, outs: s.outs, r: s.runners.map(v => (v ? 1 : 0)),
      diff: Math.max(-10, Math.min(10, s.score_diff)), balls: 0, strikes: 0, sched: s.sched, xr: true });
    renderCalc();
  });
  upd();
}

async function drawCalc(meta) {
  const x = X(), out = document.getElementById("calcout");
  const file = await getJSON(`data/calc/wp_${CS.sched}_${CS.xr ? 1 : 0}_${CS.inning}.json.gz`);
  if (!document.getElementById("calcout")) return;
  const rc = CS.r[0] + 2 * CS.r[1] + 4 * CS.r[2];
  const row = file.rows[rowIndex(CS.half, CS.outs, rc, CS.diff, CS.balls, CS.strikes)];
  const [wp, bwp, li, re, ps, over, tac, wi] = row, Sx = file.s;
  const batTeam = CS.half ? x.home : x.away, teamName = t => (t === 0 ? x.home : x.away);
  const lead = CS.diff > 0 ? x.home_leads(CS.diff) : CS.diff < 0 ? x.away_leads(-CS.diff) : x.tie;
  const hot = li >= 1.5;
  const tacHtml = tac.length ? tac.map(t => {
    const [ni, team, now, wif, d, be, n, ne, nj] = t;
    const name = meta.tactics[Sx[ni]] ? (JA() ? meta.tactics[Sx[ni]].ja : meta.tactics[Sx[ni]].en) : Sx[ni];
    let detail, css = "";
    if (be != null) detail = be >= 1 ? x.no_breakeven : x.breakeven(be, teamName(team));
    else { css = d > 0 ? "gain" : "loss"; detail = x.delta_wp(teamName(team), 100 * now, 100 * wif, 100 * d) + (n ? " | " + x.n_obs(n) : ""); }
    return `<div class="tac ${css}"><b>${esc(name)}</b><br><span>${esc(detail)}</span><br><span class="muted small">${esc(Sx[JA() ? nj : ne])}</span></div>`;
  }).join("") : `<p class="muted">${esc(x.no_tactics)}</p>`;
  const wiHtml = wi.map(([oi, hw, bw, d]) => {
    const o = meta.outcomes[Sx[oi]] || { en: Sx[oi], ja: Sx[oi] };
    return `<div class="card"><div class="ink2 small">${esc(JA() ? o.ja : o.en)}</div><div style="font-size:1.4rem;font-weight:700">${(100 * bw).toFixed(1)}%</div><div style="color:${d > 0 ? C.home : d < 0 ? C.away : C.muted}">ΔWP ${sg(100 * d, 1)}</div></div>`;
  }).join("");
  const half = CS.half ? "bottom" : "top";
  const re24 = {};
  for (const e of meta.re24[half]) (re24[e.runners] = re24[e.runners] || {})[e.outs] = e;
  const re24Html = `<table class="t"><tr><th>${esc(x.runners)}</th><th>0 out</th><th>1 out</th><th>2 out</th></tr>`
    + ["---", "1--", "-2-", "12-", "--3", "1-3", "-23", "123"].map(k => `<tr><td>${k}</td>${[0, 1, 2].map(o => `<td>${re24[k][o].expected_runs.toFixed(3)} / ${pc(re24[k][o].p_score)}</td>`).join("")}</tr>`).join("") + "</table>";
  out.innerHTML = `
    <div class="grid3">
      <div class="card"><div class="ink2">${CS.half ? x.bot : x.top} ${CS.inning} | ${CS.outs} ${JA() ? "アウト" : "out"} | ${CS.balls}-${CS.strikes}</div>${diamond(CS.r, CS.outs)}<div><b>${esc(lead)}</b></div></div>
      <div class="card"><div class="ink2">${esc(x.wp_home)}</div><div class="wpbig">${(100 * wp).toFixed(1)}%</div>
        <div style="height:10px;background:${C.away};border-radius:5px;overflow:hidden;margin:6px 0"><div style="height:100%;width:${100 * wp}%;background:${C.home}"></div></div>
        <div class="ink2">${esc(x.both_wp((100 * wp).toFixed(1) + "%", (100 * (1 - wp)).toFixed(1) + "%", batTeam))}</div></div>
      <div class="card"><div class="li ${hot ? "li-hot" : ""}" style="margin-top:0"><span class="ink2">${esc(x.li_name)}</span> <b>${li.toFixed(2)}</b> <span class="muted">${esc(x.li_words[liLabel(li)])}</span></div>
        <div class="muted small" style="margin-top:8px">${esc(x.li_desc)}</div><div class="small" style="margin-top:8px">${esc(x.re_now(re, ps))}</div>
        ${over ? `<p>${esc(x.game_over(CS.sched))}</p>` : ""}</div>
    </div>
    <h2>${esc(x.tactical)}</h2>${tacHtml}
    <h2>${esc(x.whatif)}</h2><p class="muted small">${esc(x.whatif_sub(batTeam))}</p><div class="wi">${wiHtml}</div>
    <details><summary>${esc(x.re24)}</summary><p class="muted small">${esc(x.re24_sub(CS.half ? x.bot : x.top, batTeam))}</p><div class="tablewrap">${re24Html}</div></details>`;
}

// ---------- boot ----------
document.querySelectorAll(".lang button").forEach(b => b.onclick = () => {
  LANG = b.dataset.lang;
  try { localStorage.setItem("wp_lang", LANG); } catch (e) { /* storage blocked */ }
  render();
});
window.addEventListener("hashchange", () => {
  const before = [S.view, S.pk, S.k, S.gview].join();
  readHash();
  if ([S.view, S.pk, S.k, S.gview].join() !== before) render();
});
readHash();
render();
