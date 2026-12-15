// Builds docs/reader_stages.pptx: own-reader plan, stages 0-2 (Japanese, one diagram per slide).
// Run: NODE_PATH=<dir with pptxgenjs>/node_modules node reader_stages.js out.pptx <apply_theme.js path>
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.argv[3]);

const THEME = {
  name: "NTL Forensics", headFontFace: "Meiryo", bodyFontFace: "Meiryo",
  colors: {
    dk1: "1F2A2E", lt1: "FFFFFF", dk2: "0F3D3E", lt2: "EEF5F3",
    accent1: "1B7F79", accent2: "3A506B", accent3: "F2A541", accent4: "C8553D",
    accent5: "8FB8B2", accent6: "6B7A80", hlink: "1B7F79", folHlink: "3A506B",
  },
};
const HEX = { teal: "1B7F79", slate: "3A506B", amber: "F2A541", red: "C8553D", dark: "0F3D3E", mute: "6B7A80", mint: "8FB8B2" };
const out = process.argv[2];

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  pres.title = "自前の読み手づくり 段階 0〜2";
  const C = pres.SchemeColor;
  pres.defineSlideMaster({
    title: "TITLE_ONLY", background: { color: "FFFFFF" },
    objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 12.3, h: 0.75, fontSize: 30, bold: true, color: C.text2, align: "left", valign: "middle", margin: 0 }, text: "" } }],
  });

  let s;
  const card = (name, x, y, w, h, fill, line) =>
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: name, x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: line ? { color: line, width: 1.5 } : { type: "none" },
      shadow: { type: "outer", color: "000000", opacity: 0.15, blur: 4, offset: 2, angle: 90 } });
  const pill = (name, txt, x, y, w, fill, h = 0.34, fs = 11) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: name, x, y, w, h, rectRadius: h / 2, fill: { color: fill }, line: { type: "none" } });
    s.addText(txt, { x, y, w, h, fontSize: fs, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
  };
  const arrow = (name, x1, y1, x2, y2, color, dash) =>
    s.addShape(pres.shapes.LINE, { objectName: name, x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001,
      flipH: x2 < x1, flipV: y2 < y1, line: { color, width: 2.5, endArrowType: "triangle", dashType: dash || "solid" } });
  const text = (runs, o) => s.addText(runs, Object.assign({ fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true }, o));
  const sub = (t) => text(t, { x: 0.5, y: 1.05, w: 12.3, h: 0.45, color: C.accent6 });
  const foot = (t) => text(t, { x: 0.5, y: 6.92, w: 12.3, h: 0.4, fontSize: 12, italic: true, color: C.text2 });
  const circle = (name, n, x, y, fill) => {
    s.addShape(pres.shapes.OVAL, { objectName: name, x, y, w: 0.5, h: 0.5, fill: { color: fill }, line: { type: "none" } });
    s.addText(String(n), { x, y, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
  };

  // ================= slide 1: overview =================
  pres.addSection({ title: "全体像" });
  s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: "全体像" });
  s.addText("自前の読み手づくり：3 段階の関所", { placeholder: "title" });
  sub("上位陣との差は「非公開の部品」。公開の作り方を再現 → 私たちの発見で改良 → 本命に差し込む");
  const stg = [
    { n: "段階 0", t: "再現する", d: ["公開の作り方どおりに", "読み手を 1 つ作る"], g: "単体の正解率 ≈ 0.58", tm: "約 8.5 時間（実行中）", c: HEX.slate },
    { n: "段階 1", t: "改良する", d: ["私たちの発見で", "教材を選び直す"], g: "本命に混ぜて点が上がる", tm: "1〜2 日", c: HEX.teal },
    { n: "段階 2", t: "差し込む", d: ["V27 に部品として足し", "9 時間に収める"], g: "予行演習で時間内に完走", tm: "2〜3 日", c: HEX.dark },
  ];
  stg.forEach((g, i) => {
    const x = 0.5 + i * 4.25, w = 3.75;
    card(`ov-card-${i}`, x, 1.8, w, 3.3, "FFFFFF", g.c);
    pill(`ov-tag-${i}`, g.n, x + 0.25, 1.98, 1.3, g.c, 0.4, 14);
    text(g.t, { x: x + 0.25, y: 2.55, w: w - 0.5, h: 0.55, fontSize: 24, bold: true, color: C.text2 });
    text(g.d.map((l, k) => ({ text: l, options: { breakLine: k < g.d.length - 1 } })), { x: x + 0.25, y: 3.2, w: w - 0.5, h: 0.8 });
    text([{ text: "関所：", options: { bold: true, color: C.accent4 } }, { text: g.g, options: { bold: true } }], { x: x + 0.25, y: 4.1, w: w - 0.5, h: 0.4, fontSize: 13 });
    text("目安 " + g.tm, { x: x + 0.25, y: 4.55, w: w - 0.5, h: 0.35, fontSize: 12, color: C.accent6 });
    if (i < 2) arrow(`ov-arrow-${i}`, x + w + 0.05, 3.45, x + 4.2, 3.45, HEX.amber);
  });
  card("ov-safety", 0.5, 5.45, 12.3, 1.2, "EEF5F3");
  text([
    { text: "どの関所でも、不合格ならそこで止める。", options: { bold: true, color: C.text2, breakLine: true } },
    { text: "本命の robust-v27（本物の 0.737 の頑丈版）はそのまま残るので、失敗しても損はしない。", options: {} },
  ], { x: 0.8, y: 5.6, w: 11.7, h: 0.9, valign: "middle" });
  foot("たとえるなら、本命の弁当はもう作ってある。この 3 段階は「おかずを 1 品増やせるか」の挑戦。");

  // ================= slide 2: stage 0 =================
  pres.addSection({ title: "段階 0" });
  s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: "段階 0" });
  s.addText("段階 0：公開の作り方を、自分の手で再現する", { placeholder: "title" });
  sub("まだ工夫は入れない。「私たちにも作れるか」を確かめるだけ");
  pill("s0-status", "実行中：終わるのは 12/16 0:30〜1:00 ごろ（日本時間）", 7.3, 1.62, 5.5, HEX.red, 0.38, 12);
  const s0 = [
    { t: "教材を選ぶ", b: ["Open Pool をふるいに", "AI ごとに最大 3,500 文", "公式データに似た文は外す"], c: HEX.teal, f: "E6F2F0" },
    { t: "土台を用意", b: ["Qwen3-8B（公開モデル）", "36 層中、前半 24 層だけ", "→ 軽くして T4 に載せる"], c: HEX.slate, f: "F3F5F8" },
    { t: "付箋で学習", b: ["土台は凍結、付箋（LoRA）だけ学習", "途中の層の理解を混ぜて 18 択に", "GPU 2 枚・最大 8 時間"], c: HEX.amber, f: "FFF4E0" },
    { t: "模擬試験", b: ["公式の学習 2,699 文", "教材に一度も入っていない", "→ 公平に採点できる"], c: HEX.dark, f: "FFFFFF" },
  ];
  s0.forEach((g, i) => {
    const x = 0.5 + i * 3.15, w = 2.8, y = 2.2;
    card(`s0-card-${i}`, x, y, w, 2.55, g.f, g.c);
    circle(`s0-num-${i}`, i + 1, x + 0.2, y + 0.2, g.c);
    text(g.t, { x: x + 0.8, y: y + 0.22, w: w - 0.95, h: 0.45, fontSize: 17, bold: true, color: C.text2, valign: "middle" });
    text(g.b.map((l, k) => ({ text: l, options: { bullet: true, breakLine: k < g.b.length - 1 } })), { x: x + 0.2, y: y + 0.9, w: w - 0.35, h: 1.55, fontSize: 12, paraSpaceAfter: 4 });
    if (i < 3) arrow(`s0-arrow-${i}`, x + w + 0.03, y + 1.27, x + 3.12, y + 1.27, HEX.amber);
  });
  // gate
  card("s0-gate-pass", 0.5, 5.1, 6.0, 1.55, "E6F2F0", HEX.teal);
  text([
    { text: "合格：正解率 0.58 前後", options: { bold: true, fontSize: 17, color: C.accent1, breakLine: true } },
    { text: "上位の人の読み手は単体で 0.59〜0.65。ここに届けば再現成功 → 段階 1 へ", options: {} },
  ], { x: 0.8, y: 5.25, w: 5.5, h: 1.3, valign: "middle" });
  card("s0-gate-fail", 6.8, 5.1, 6.0, 1.55, "FBEAE6", HEX.red);
  text([
    { text: "不合格：0.45 などと大きく下回る", options: { bold: true, fontSize: 17, color: C.accent4, breakLine: true } },
    { text: "作り方のどこかが間違っている → 直すか、ここで止める", options: {} },
  ], { x: 7.1, y: 5.25, w: 5.5, h: 1.3, valign: "middle" });
  foot("1 回目は 3 分で強制終了（2 人が同時に 8 人前の鍋を冷蔵庫へ）。読み込みを順番制にして再挑戦中。");

  // ================= slide 3: stage 1 =================
  pres.addSection({ title: "段階 1" });
  s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: "段階 1" });
  s.addText("段階 1：私たちの発見で、教材を選び直す", { placeholder: "title" });
  sub("作り方は段階 0 と同じ。変えるのは「何を読ませるか」だけ。ここが他の参加者との違いになる");
  const s1 = [
    { who: "Kimi", t: "「考えてから答える」設定の文だけ", why: "H6（設定が一致）", aim: "苦手な Kimi を当てる" },
    { who: "Fable 5", t: "怪しいデータ源を外す", why: "Discussion の報告", aim: "GLM との取り違えを減らす" },
    { who: "Gemini 3.7", t: "本物と確認できた文だけ", why: "exp13（中身が 3.8 の文あり）", aim: "3.8 との混同を減らす" },
  ];
  s1.forEach((g, i) => {
    const y = 1.75 + i * 1.12;
    card(`s1-card-${i}`, 0.5, y, 7.3, 0.95, "FFFFFF", HEX.teal);
    pill(`s1-who-${i}`, g.who, 0.7, y + 0.28, 1.45, HEX.teal, 0.38, 12);
    text([
      { text: g.t, options: { bold: true, breakLine: true } },
      { text: "根拠 " + g.why + " ／ 狙い " + g.aim, options: { fontSize: 11, color: C.accent6 } },
    ], { x: 2.35, y: y + 0.1, w: 5.3, h: 0.78, valign: "middle", fontSize: 14 });
  });
  arrow("s1-arrow-run", 7.9, 3.4, 8.45, 3.4, HEX.amber);
  card("s1-run", 8.5, 1.75, 4.3, 3.2, "0F3D3E");
  text([
    { text: "2 本を同時に学習", options: { bold: true, fontSize: 18, color: "F2A541", breakLine: true } },
    { text: "GPU の枠は同時に 2 つまで", options: { breakLine: true } },
    { text: "1 本あたり約 8.5 時間", options: { breakLine: true } },
    { text: "2 本の分け方は段階 0 の結果を見て決める", options: { fontSize: 12, color: HEX.mint, breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "教材を変えて同じ修行。師匠は同じ、読む本が違う。", options: { fontSize: 13, italic: true, color: "F2A541" } },
  ], { x: 8.8, y: 1.95, w: 3.8, h: 2.8, color: C.background1, paraSpaceAfter: 6 });
  // two rulers
  card("s1-ruler-a", 0.5, 5.2, 6.0, 1.5, "F3F5F8", HEX.slate);
  text([
    { text: "物差し①：単体で比べる", options: { bold: true, fontSize: 16, color: C.accent2, breakLine: true } },
    { text: "段階 0 より上がったか。差が 0.015 未満は偶然とみなす", options: { breakLine: true } },
    { text: "（試験は 1 つの AI あたり約 150 文しかないため）", options: { fontSize: 11, color: C.accent6 } },
  ], { x: 0.8, y: 5.32, w: 5.5, h: 1.3, valign: "middle" });
  card("s1-ruler-b", 6.8, 5.2, 6.0, 1.5, "FFF4E0", HEX.amber);
  text([
    { text: "物差し②：混ぜて比べる（こちらが本番）", options: { bold: true, fontSize: 16, color: C.accent4, breakLine: true } },
    { text: "強い仕組みに足して点が上がるか。上がらなければ不採用", options: { breakLine: true } },
    { text: "（exp20：弱い土台で効いた部品が、強い土台では効かなかった）", options: { fontSize: 11, color: C.accent6 } },
  ], { x: 7.1, y: 5.32, w: 5.5, h: 1.3, valign: "middle" });
  foot("単体で優秀でも、チームで打順が渋滞するなら補欠。見たいのはチームの得点。");

  // ================= slide 4: stage 2 =================
  pres.addSection({ title: "段階 2" });
  s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: "段階 2" });
  s.addText("段階 2：本命（V27）に差し込んで提出する", { placeholder: "title" });
  sub("合格した読み手を、実際に提出する V27 のノートブックに部品として足す");
  const s2 = [
    { t: "重みを置く", b: "付箋の重み（数百 MB）を非公開データセットとして Kaggle に保存" },
    { t: "読む段階を足す", b: "テスト約 4,000 文を読み手で読み、18 択の確率を出す" },
    { t: "控えめに混ぜる", b: "V27 の答えに少しだけ混ぜる。割合は模擬試験で決める" },
    { t: "9 時間の予行演習", b: "本番と同じ条件で通し運転。他の段階が時間切れで飛ばないか" },
    { t: "UI から提出", b: "いつもと同じ手順で提出" },
  ];
  s2.forEach((g, i) => {
    const x = 0.5 + i * 2.5, w = 2.25, y = 1.8;
    const fill = i === 3 ? "FFF4E0" : "FFFFFF", line = i === 3 ? HEX.amber : HEX.dark;
    card(`s2-card-${i}`, x, y, w, 2.6, fill, line);
    circle(`s2-num-${i}`, i + 1, x + 0.18, y + 0.18, i === 3 ? HEX.red : HEX.dark);
    text(g.t, { x: x + 0.18, y: y + 0.8, w: w - 0.3, h: 0.45, fontSize: 15, bold: true, color: C.text2 });
    text(g.b, { x: x + 0.18, y: y + 1.3, w: w - 0.3, h: 1.2, fontSize: 12 });
    if (i < 4) arrow(`s2-arrow-${i}`, x + w + 0.02, y + 1.3, x + 2.48, y + 1.3, HEX.amber);
  });
  // final slots
  text("最終提出の 2 枠", { x: 0.5, y: 4.7, w: 5, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  card("s2-slot-1", 0.5, 5.15, 4.0, 1.5, "F3F5F8", HEX.slate);
  text([{ text: "1 枠目：robust-v27", options: { bold: true, breakLine: true } }, { text: "本物の 0.737 の頑丈版（保険）", options: { fontSize: 12, color: C.accent6 } }],
    { x: 0.75, y: 5.3, w: 3.6, h: 1.2, valign: "middle" });
  card("s2-slot-2", 4.75, 5.15, 4.0, 1.5, "E6F2F0", HEX.teal);
  text([{ text: "2 枠目：自前の読み手入り", options: { bold: true, breakLine: true } }, { text: "段階 1・2 に合格したときだけ", options: { fontSize: 12, color: C.accent6 } }],
    { x: 5.0, y: 5.3, w: 3.6, h: 1.2, valign: "middle" });
  card("s2-risk", 9.0, 4.7, 3.8, 1.95, "FBEAE6", HEX.red);
  text([
    { text: "正直なリスク", options: { bold: true, color: C.accent4, breakLine: true } },
    { text: "強い V27 には足しても伸びないかも", options: { bullet: true, breakLine: true } },
    { text: "9 時間に隙間があるかは予行演習まで不明", options: { bullet: true } },
  ], { x: 9.2, y: 4.85, w: 3.45, h: 1.7, fontSize: 12, paraSpaceAfter: 4 });
  foot("締切は 2027-01-14。予行演習は 1 回 9 時間なので、早めに回したい。");

  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
})();
