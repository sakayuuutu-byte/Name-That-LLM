const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/root/.claude/skills/synced/be9f6035-45d5-4bc9-b6d7-d91194ea3cd0_1e809af0-0c08-44ad-9408-74a4193d4a4e/pptx/scripts/apply_theme.js");

const THEME = {
  name: "NTL Forensics",
  headFontFace: "Meiryo",
  bodyFontFace: "Meiryo",
  colors: {
    dk1: "1F2A2E", lt1: "FFFFFF", dk2: "0F3D3E", lt2: "EEF5F3",
    accent1: "1B7F79", accent2: "3A506B", accent3: "F2A541", accent4: "C8553D",
    accent5: "8FB8B2", accent6: "6B7A80", hlink: "1B7F79", folHlink: "3A506B",
  },
};
const out = process.argv[2];

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  pres.title = "読み手の教材はどこから来る？";
  const C = pres.SchemeColor;

  pres.defineSlideMaster({
    title: "TITLE_ONLY",
    background: { color: "FFFFFF" },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 12.3, h: 0.75, fontSize: 30, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    ],
  });
  pres.addSection({ title: "教材の出どころ" });
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: "教材の出どころ" });
  s.addText("読み手の「教材」はどこから来る？", { placeholder: "title" });
  s.addText("公式データは少なすぎるので、参加者が作った文章集（Open Pool）で鍛え、公式データは「模擬試験」に取っておく",
    { x: 0.5, y: 1.05, w: 12.3, h: 0.45, fontSize: 14, color: C.accent6, margin: 0, isTextBox: true });

  // ---------- helpers ----------
  const card = (name, x, y, w, h, fill, line) =>
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: name, x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: line ? { color: line, width: 1.5 } : { type: "none" },
      shadow: { type: "outer", color: "000000", opacity: 0.15, blur: 4, offset: 2, angle: 90 } });
  const tag = (name, txt, x, y, w, fill) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: name, x, y, w, h: 0.34, rectRadius: 0.17, fill: { color: fill }, line: { type: "none" } });
    s.addText(txt, { x, y, w, h: 0.34, fontSize: 11, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
  };
  const arrow = (name, x1, y1, x2, y2, color, dash) =>
    s.addShape(pres.shapes.LINE, { objectName: name, x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001,
      flipH: x2 < x1, flipV: y2 < y1, line: { color, width: 2.5, endArrowType: "triangle", dashType: dash || "solid" } });

  // ---------- column 1: sources ----------
  const X1 = 0.5, W1 = 3.9;
  // official
  card("official", X1, 1.75, W1, 2.05, "F3F5F8", "3A506B");
  tag("official-tag", "Kaggle 公式（主催者が用意）", X1 + 0.2, 1.9, 3.0, "3A506B");
  s.addText([
    { text: "学習データ  2,699 文", options: { bold: true, breakLine: true } },
    { text: "答えつき。でも 1 つの AI あたり約 150 文", options: { fontSize: 12, color: C.accent6, breakLine: true } },
    { text: "テストデータ  約 4,000 文", options: { bold: true, breakLine: true } },
    { text: "答えは隠されている（提出時だけ読める）", options: { fontSize: 12, color: C.accent6 } },
  ], { x: X1 + 0.2, y: 2.35, w: W1 - 0.4, h: 1.35, fontSize: 14, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 2, isTextBox: true });

  // pool
  card("pool", X1, 4.0, W1, 2.75, "E6F2F0", "1B7F79");
  tag("pool-tag", "Open Pool（参加者が作成）", X1 + 0.2, 4.15, 3.0, "1B7F79");
  s.addText([
    { text: "参加者が 18 の AI に書かせた文を集めて整理", options: { bold: true, breakLine: true } },
    { text: "作成：crtproduction さん ／ CC-BY-SA-4.0", options: { fontSize: 12, color: C.accent6, breakLine: true } },
    { text: "1 文ずつ「印」つき：", options: { fontSize: 12, bold: true, breakLine: true } },
    { text: "公式データとそっくり？", options: { fontSize: 12, bullet: true, breakLine: true } },
    { text: "同じ質問から作り直した？", options: { fontSize: 12, bullet: true, breakLine: true } },
    { text: "考えてから答える設定？", options: { fontSize: 12, bullet: true, breakLine: true } },
    { text: "主催者の裁定の対象？", options: { fontSize: 12, bullet: true } },
  ], { x: X1 + 0.2, y: 4.6, w: W1 - 0.4, h: 2.05, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true });

  // ---------- column 2: sieve ----------
  const X2 = 5.0, W2 = 3.4;
  arrow("pool-to-sieve", X1 + W1 + 0.05, 5.35, X2 - 0.05, 5.35, "1B7F79");
  card("sieve", X2, 4.0, W2, 2.75, "FFF4E0", "F2A541");
  tag("sieve-tag", "ふるいにかける", X2 + 0.2, 4.15, 2.0, "C8553D");
  s.addText([
    { text: "公式データとそっくりな文", options: { bullet: true, breakLine: true } },
    { text: "同じ質問から作り直した文", options: { bullet: true, breakLine: true } },
    { text: "裁定の印がついた文", options: { bullet: true, breakLine: true } },
    { text: "→ ぜんぶ外す", options: { bold: true, color: C.accent4, breakLine: true } },
    { text: "残りから AI ごとに最大 3,500 文", options: { bold: true } },
  ], { x: X2 + 0.2, y: 4.6, w: W2 - 0.4, h: 2.05, fontSize: 13, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 4, isTextBox: true });

  // ---------- column 3: reader + exam ----------
  const X3 = 9.0, W3 = 3.83;
  arrow("sieve-to-reader", X2 + W2 + 0.05, 5.35, X3 - 0.05, 5.35, "F2A541");
  card("reader", X3, 4.0, W3, 2.75, "0F3D3E");
  s.addText([
    { text: "読み手を学習", options: { fontSize: 18, bold: true, color: "F2A541", breakLine: true } },
    { text: "Qwen3-8B（24 層に短縮）", options: { breakLine: true } },
    { text: "＋ 小さな付箋（LoRA）だけ学習", options: { breakLine: true } },
    { text: "GPU 2 枚で最大 8 時間", options: { fontSize: 12, color: "8FB8B2", breakLine: true } },
    { text: "たとえるなら、筆跡鑑定士の修行。", options: { fontSize: 13, italic: true, color: "F2A541", breakLine: true } },
    { text: "教材はふるいを通った文だけ。", options: { fontSize: 13, italic: true, color: "F2A541" } },
  ], { x: X3 + 0.25, y: 4.2, w: W3 - 0.5, h: 2.35, fontSize: 14, color: C.background1, margin: 0, valign: "top", paraSpaceAfter: 4, isTextBox: true });

  card("exam", X3, 1.75, W3, 1.75, "FFFFFF", "0F3D3E");
  s.addText([
    { text: "模擬試験", options: { fontSize: 18, bold: true, color: C.text2, breakLine: true } },
    { text: "公式の学習データ 2,699 文で採点", options: { breakLine: true } },
    { text: "正解率 ≈ 0.58 なら段階 0 合格", options: { bold: true, color: C.accent4 } },
  ], { x: X3 + 0.25, y: 1.9, w: W3 - 0.5, h: 1.5, fontSize: 14, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 4, isTextBox: true });
  arrow("reader-to-exam", X3 + W3 / 2, 3.95, X3 + W3 / 2, 3.55, "0F3D3E");

  // official train -> exam (kept apart)
  arrow("official-to-exam", X1 + W1 + 0.05, 2.75, X3 - 0.05, 2.75, "3A506B", "dash");
  s.addText("教材には混ぜず、試験問題として取っておく", { x: X1 + W1 + 0.25, y: 2.3, w: 4.2, h: 0.4, fontSize: 12, bold: true, color: C.accent2, align: "center", margin: 0, isTextBox: true });
  s.addText("（混ぜるとカンニングになって、点数が当てにならない）", { x: X1 + W1 + 0.25, y: 2.85, w: 4.2, h: 0.35, fontSize: 11, color: C.accent6, align: "center", margin: 0, isTextBox: true });

  s.addText("段階 1 では、このふるいを私たちの発見で改良：Kimi は「考えてから答える」文だけ ／ 怪しい出典を外す ／ Gemini 3.7 は本物だけ",
    { x: 0.5, y: 6.92, w: 12.3, h: 0.4, fontSize: 12, color: C.text2, italic: true, margin: 0, isTextBox: true });

  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
})();
