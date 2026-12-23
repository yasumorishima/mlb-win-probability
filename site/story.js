/* What happened, in words for somebody who does not follow baseball (tested by tests/site_play_check.js).
 * Story.of(play, names) -> {when, chance, pitch(p, i), result, score, term}; names: {team, other, player(id), pitchName(code), ja}. */
"use strict";
var Story = (() => {
  const POS = { 1: ["ピッチャー", "the pitcher"], 2: ["キャッチャー", "the catcher"], 3: ["ファースト", "first base"], 4: ["セカンド", "second base"], 5: ["サード", "third base"], 6: ["ショート", "shortstop"], 7: ["レフト", "left field"], 8: ["センター", "center field"], 9: ["ライト", "right field"] };
  const BASE = { 1: ["一塁", "first"], 2: ["二塁", "second"], 3: ["三塁", "third"] };
  const TERM = {
    home_run: ["ホームラン＝打球がそのままスタンドに入ること。打者も走者も全員がホームにかえって点になります。", "Home run: the ball leaves the field, so the batter and every runner come home and score."],
    double: ["二塁打＝打者が一気に二塁まで進めるヒット。", "Double: a hit that takes the batter to second base."], triple: ["三塁打＝打者が一気に三塁まで進めるヒット。", "Triple: a hit that takes the batter to third base."],
    single: ["ヒット＝打って、アウトにならずに塁に出ること。", "Hit: the batter reaches base safely by hitting the ball."],
    walk: ["四球（フォアボール）＝ストライクゾーンを外れたボール球が4つになると、打者は一塁に進めます。", "Walk: after four pitches outside the strike zone the batter goes to first base."],
    intent_walk: ["申告敬遠＝勝負を避けて、わざと打者を一塁に歩かせること。", "Intentional walk: the defense chooses to send the batter to first base."],
    hit_by_pitch: ["死球（デッドボール）＝投球が体に当たると、打者は一塁に進めます。", "Hit by pitch: a batter hit by the ball goes to first base."],
    strikeout: ["三振＝ストライクが3つになってアウトになること。", "Strikeout: three strikes and the batter is out."],
    strikeout_double_play: ["三振併殺＝三振と同時に、走者もアウトになること。", "Strikeout double play: a runner is out on the same play."],
    sac_fly: ["犠牲フライ＝打者はアウトになりますが、フライが捕られたあとに走者が走ってホームにかえるプレー。", "Sacrifice fly: the batter is out, but a runner scores after the catch."],
    sac_bunt: ["送りバント＝バットに軽く当てて転がし、自分はアウトになって走者を先の塁へ進めるプレー。", "Sacrifice bunt: the batter gives up an out to move a runner forward."],
    grounded_into_double_play: ["併殺（ダブルプレー）＝1つの打球で2人がアウトになること。", "Double play: two outs on one batted ball."], double_play: ["併殺（ダブルプレー）＝1つのプレーで2人がアウトになること。", "Double play: two outs on one play."],
    field_error: ["エラー＝守る側の失敗で、アウトにできなかったプレー。", "Error: a fielder's mistake that lets the batter reach base."],
    force_out: ["打者ではなく、前の走者がアウトになったプレーです。", "The runner ahead was put out, not the batter."], fielders_choice: ["野手選択＝守る側が打者ではなく別の走者をアウトにしようとしたプレー。", "Fielder's choice: the defense went after another runner."],
    fielders_choice_out: ["野手選択＝守る側が打者ではなく別の走者をアウトにしたプレー。", "Fielder's choice: the defense put out another runner."], catcher_interf: ["打撃妨害＝キャッチャーが打者のじゃまをしたため、打者が一塁に進むこと。", "Catcher interference: the catcher got in the way, so the batter goes to first."],
  };
  const CALL = { B: ["ボール", "Ball"], P: ["ボール", "Ball"], V: ["ボール", "Ball"], C: ["ストライク（見逃し）", "Strike, not swung at"], S: ["ストライク（空振り）", "Swing and a miss"], W: ["ストライク（空振り）", "Swing and a miss"], M: ["ストライク（バント空振り）", "Missed bunt"], F: ["ファウル", "Foul"], T: ["ファウルチップ（ストライク）", "Foul tip, strike"], L: ["ファウル（バント）", "Foul bunt"], O: ["ファウルチップ（ストライク）", "Foul tip, strike"], H: ["体に当たった", "Hit the batter"], X: ["打った", "Hit"], D: ["打った", "Hit"], E: ["打った", "Hit"] };
  const call = (c, ja) => (CALL[c.replace(/\*/g, "")] || CALL.B)[ja ? 0 : 1];
  const kmh = v => Math.round(v * 1.609344), m = f => Math.round(f * 0.3048);
  /* Where a home run left: by the direction of the ball. */
  const side = (h, ja) => { const a = Math.atan2(h[3] - 125.42, 198.27 - h[4]) * 180 / Math.PI, i = a < -27 ? 0 : a < -9 ? 1 : a <= 9 ? 2 : a <= 27 ? 3 : 4; return [["レフト", "left field"], ["左中間", "left-center"], ["センター", "center field"], ["右中間", "right-center"], ["ライト", "right field"]][i][ja ? 0 : 1]; };
  const bases = (b, ja) => (!b.length ? (ja ? "走者なし" : "nobody on base") : b.length === 3 ? (ja ? "満塁（すべての塁に走者）" : "bases loaded") : ja ? `走者${b.map(i => BASE[i][0]).join("・")}` : `runner${b.length > 1 ? "s" : ""} on ${b.map(i => BASE[i][1]).join(" and ")}`);
  const inning = (pl, ja) => (ja ? `${pl.i}回${pl.b ? "裏" : "表"}` : `${pl.b ? "Bottom" : "Top"} of inning ${pl.i}`);
  const outs = (n, ja) => (ja ? (n ? `${n}アウト` : "ノーアウト") : n === 1 ? "1 out" : n ? `${n} outs` : "no outs");

  function result(pl, n) {
    const { ja, player } = n, h = pl.h, last = pl.ps[pl.ps.length - 1], who = player(pl.bt), at = h ? (POS[h[6]] ? POS[h[6]][ja ? 0 : 1] : side(h, ja)) : ja ? "内野" : "the infield", k = h && h[5], fly = k === "fly_ball" || k === "popup" || k === "line_drive";
    const J = {
      home_run: () => `${who}、${side(h, 1)}へホームラン！`, triple: () => `${who}、${at}への三塁打！`, double: () => `${who}、${at}への二塁打！`, single: () => `${who}、${at}へのヒット。`,
      walk: () => `${who}、四球で一塁へ。`, intent_walk: () => `${who}は申告敬遠で一塁へ。`, hit_by_pitch: () => `${who}に投球が当たり、一塁へ。`,
      strikeout: () => `${who}、${last && last[13] === "C" ? "見逃し" : "空振り"}三振。`, strikeout_double_play: () => `${who}は三振、走者もアウト。`,
      field_out: () => `${who}、${at}${k === "popup" || k === "fly_ball" ? "へのフライ" : k === "line_drive" ? "へのライナー" : "へのゴロ"}でアウト。`, force_out: () => `${who}の打球で、走者がアウト。`,
      grounded_into_double_play: () => `${who}、${at}へのゴロで2人アウト。`, double_play: () => `${who}の打球で2人アウト。`, sac_fly: () => `${who}、${at}への犠牲フライ。`, sac_bunt: () => `${who}、送りバント成功。`,
      field_error: () => `${who}、相手のエラーで塁に出ました。`, fielders_choice: () => `${who}の打球で、守備は別の走者をねらいました。`, fielders_choice_out: () => `${who}の打球で、別の走者がアウト。`, catcher_interf: () => `${who}、打撃妨害で一塁へ。`,
    }, E = {
      home_run: () => `${who} homers to ${side(h, 0)}!`, triple: () => `${who} triples to ${at}!`, double: () => `${who} doubles to ${at}!`, single: () => `${who} singles to ${at}.`,
      walk: () => `${who} walks.`, intent_walk: () => `${who} is walked on purpose.`, hit_by_pitch: () => `${who} is hit by the pitch.`,
      strikeout: () => `${who} strikes out ${last && last[13] === "C" ? "looking" : "swinging"}.`, strikeout_double_play: () => `${who} strikes out and a runner is out too.`,
      field_out: () => `${who} ${k === "popup" || k === "fly_ball" ? "flies" : k === "line_drive" ? "lines" : "grounds"} out to ${at}.`, force_out: () => `${who} hits it and a runner is out.`,
      grounded_into_double_play: () => `${who} grounds into a double play.`, double_play: () => `${who} hits into a double play.`, sac_fly: () => `${who} hits a sacrifice fly to ${at}.`, sac_bunt: () => `${who} moves the runner with a bunt.`,
      field_error: () => `${who} reaches on an error.`, fielders_choice: () => `${who} reaches while the defense goes after another runner.`, fielders_choice_out: () => `${who} reaches; another runner is out.`, catcher_interf: () => `${who} reaches on catcher interference.`,
    };
    if (h && pl.e === "home_run" && Play.inside(pl)) return ja ? `${who}、ランニングホームラン！` : `${who} hits an inside-the-park home run!`;
    const f = (ja ? J : E)[pl.e]; if (f) return f();
    // the plate appearance ended with something else than the batter's result (a runner caught, a wild pitch ...)
    const r = pl.r.find(q => q[1] && q[2] === 0), w = Object.keys(RUN).find(k => pl.e.startsWith(k));
    if (w && r) return ja ? `走者${player(r[0])}、${RUN[w][0]}でアウト。` : `${player(r[0])} is out: ${RUN[w][1]}.`;
    return n.event ? `${n.event}${ja ? "。" : "."}` : ja ? "打席の途中で終わりました。" : "The plate appearance ended early.";
  }
  const RUN = { caught_stealing: ["盗塁失敗", "caught stealing"], pickoff_caught_stealing: ["牽制", "picked off"], pickoff: ["牽制", "picked off"], other_out: ["走塁", "on the bases"] };
  const CHANGE = { first: ["先制！", "The first run of the game."], tie: ["同点に追いつきました。", "The game is tied."], turn: ["逆転！", "They take the lead!"], ahead: ["勝ち越し！", "They take the lead!"], closer: ["点差を縮めました。", "They close the gap."], more: ["リードを広げました。", "They extend the lead."] };
  function score(pl, n) {
    const r = Play.runsIn(pl); if (!r) return "";
    const c = CHANGE[Play.change(pl)], [a, b] = Play.own(pl, pl.s), e = Play.early(pl);
    return n.ja ? `${e ? `この打席の間に${r}点。` : `${r}点が入り、`}${c[0]}（${n.team} ${a}－${b} ${n.other}）` : `${r} run${r > 1 ? "s" : ""} in. ${c[1]} (${n.team} ${a}-${b} ${n.other})`;
  }
  function of(pl, n) {
    const { ja } = n, base = Play.before(pl), r = Play.runsIn(pl), late = pl.r.filter(q => q[2] === 4).length, s = pl.s.slice(); s[pl.b] -= late;
    const [a, b] = Play.own(pl, s), d = a - b, i = ja ? 0 : 1, h = pl.h;
    return {
      now: s, when: `${inning(pl, ja)}${ja ? " " : ", "}${outs(pl.o, ja)}`, bases: bases(base, ja),
      chance: ja ? `${n.team}の攻撃。${d === 0 ? (a || b ? `${a}対${b}の同点。` : "まだ0対0。") : d < 0 ? `${a}対${b}、${-d}点を追いかけています。` : `${a}対${b}、${d}点リード。`}` : `${n.team} at bat, ${d === 0 ? `tied ${a}-${b}` : d < 0 ? `behind ${a}-${b}` : `ahead ${a}-${b}`}.`,
      duel: ja ? `投げるのは${n.player(pl.p)}、打つのは${n.player(pl.bt)}` : `${n.player(pl.p)} pitches to ${n.player(pl.bt)}`,
      pitch: p => `${n.pitchName(p[0])} ${ja ? `時速${kmh(p[1])}km` : `${p[1].toFixed(0)} mph`}`, call: p => call(p[13], ja),
      result: result(pl, n), score: score(pl, n), term: (h && pl.e === "home_run" && Play.inside(pl) ? ["ランニングホームラン＝打球が球場の中にあるうちに、打者がホームまで走りきること。", "Inside-the-park home run: the batter runs all the way home while the ball is still in play."] : TERM[pl.e] || ["", ""])[i], runs: r,
      ball: h && h[0] != null ? (ja ? `打球の速さ 時速${kmh(h[0])}km${h[2] && ["fly_ball", "line_drive"].includes(h[5]) ? `・飛んだ距離 ${m(h[2])}m` : ""}` : `${h[0].toFixed(0)} mph off the bat${h[2] && ["fly_ball", "line_drive"].includes(h[5]) ? `, ${Math.round(h[2])} ft` : ""}`) : "",
    };
  }
  return { of, call, TERM, inning, outs, bases, kmh, m };
})();
if (typeof module !== "undefined") module.exports = Story;
