// 15-minute talk on H1 + H3 (10 min theory, 5 min experiments) as a PowerPoint deck.
// Called by: nothing (run by hand after make_figs.py).
// Inputs : presentation/fig/*.png (from make_figs.py); numbers are copied from report/build_report.py tables.
// Output : presentation/LeJEPA_H1_H3.pptx
//   NODE_PATH=<dir with pptxgenjs> [PPTX_SKILL=<pptx skill dir>] node presentation/build_slides.js
// PPTX_SKILL is optional: it points to a helper that writes THEME's colours into the deck's theme part.
// Without it the deck is still built, but scheme colours fall back to Office's default palette.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const applyTheme = process.env.PPTX_SKILL
  ? require(process.env.PPTX_SKILL + "/scripts/apply_theme.js").applyTheme
  : async () => console.warn("PPTX_SKILL not set: theme colours not applied (Office default palette).");

const HERE = __dirname;
const FIG = path.join(HERE, "fig");
const OUT = path.join(HERE, "LeJEPA_H1_H3.pptx");

const THEME = {
  name: "LeJEPA Talk", headFontFace: "Cambria", bodyFontFace: "Cambria",
  colors: {
    dk1: "1B2A41", lt1: "FFFFFF", dk2: "4A5A70", lt2: "EEF3F8",
    accent1: "C4450C", accent2: "1D5A99", accent3: "5B8FC7", accent4: "9AA9BA",
    accent5: "2F7D5B", accent6: "7A5195", hlink: "1D5A99", folHlink: "7A5195",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Nhat Khoa Pham";
pres.title = "LeJEPA: H1 và H3";
const C = pres.SchemeColor;
const SH = pres.shapes;

// ---------------------------------------------------------------- layouts
const TITLE_PH = (fontSize) => ({
  placeholder: {
    options: { name: "title", type: "title", x: 0.6, y: 0.32, w: 12.1, h: 0.9, fontSize, bold: true,
      color: C.text1, valign: "middle", margin: 0 },
    text: "",
  },
});
const SLNUM = () => ({ x: 12.1, y: 6.98, w: 0.6, h: 0.3, fontSize: 12, color: C.text2, align: "right" });
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  objects: [
    TITLE_PH(32),
    { text: { text: "LeJEPA · H1 & H3", options: { x: 0.6, y: 6.98, w: 5, h: 0.3, fontSize: 12, color: C.text2, margin: 0 } } },
  ],
  slideNumber: SLNUM(),
});
pres.defineSlideMaster({
  title: "CLOSING", background: { color: C.background2 },
  objects: [TITLE_PH(32)],
  slideNumber: SLNUM(),
});
pres.defineSlideMaster({
  title: "SECTION", background: { color: C.background2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 2.2, w: 11.5, h: 1.6, fontSize: 44,
      bold: true, color: C.text1, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 4.05, w: 11.0, h: 1.8, fontSize: 24,
      color: C.text2, valign: "top", margin: 0 }, text: "" } },
  ],
  slideNumber: SLNUM(),
});
pres.defineSlideMaster({
  title: "TITLE", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.3, w: 7.0, h: 2.6, fontSize: 40,
      bold: true, color: C.text1, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.15, w: 7.0, h: 1.1, fontSize: 22,
      color: C.text2, valign: "top", margin: 0 }, text: "" } },
  ],
});

// ---------------------------------------------------------------- helpers
function pngSize(file) {
  const b = fs.readFileSync(path.join(FIG, file));
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
// Place an image inside a box, keeping its aspect ratio; align "l" = left, default centred.
function fit(slide, file, x, y, w, h, opts = {}) {
  const sz = pngSize(file);
  const r = sz.w / sz.h;
  let iw = w, ih = w / r;
  if (ih > h) { ih = h; iw = h * r; }
  const ix = opts.align === "l" ? x : x + (w - iw) / 2;
  const iy = y + (h - ih) / 2;
  slide.addImage({ path: path.join(FIG, file), x: ix, y: iy, w: iw, h: ih, altText: opts.alt || file,
    objectName: file });
  return { x: ix, y: iy, w: iw, h: ih };
}
function plate(slide, x, y, w, h, fill = C.background2, name = "plate") {
  slide.addShape(SH.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill },
    line: { color: fill, width: 0 }, objectName: name });
}
function chip(slide, label, x, y, color = C.accent1, w = 1.75) {
  slide.addText(label, { shape: SH.ROUNDED_RECTANGLE, rectRadius: 0.08, x, y, w, h: 0.42,
    fill: { color }, line: { color, width: 0 }, color: C.background1, fontSize: 16, bold: true,
    align: "center", valign: "middle", margin: 0, objectName: "chip " + label });
}
function text(slide, runs, x, y, w, h, o = {}) {
  const list = Array.isArray(runs) && runs.isBulletList ? { align: "left" } : {};
  slide.addText(runs, Object.assign({ x, y, w, h, fontSize: 20, color: C.text1, valign: "top",
    margin: 0, isTextBox: true, paraSpaceAfter: 6 }, list, o));
}
const B = (t, o = {}) => ({ text: t, options: Object.assign({ bold: true }, o) });
const R = (t, o = {}) => ({ text: t, options: o });
const NL = (t, o = {}) => ({ text: t, options: Object.assign({ breakLine: true }, o) });
// Bulleted paragraphs; each item is a string or an array of runs.
function bullets(items, o = {}) {
  const out = items.map((it, i) => {
    const runs = Array.isArray(it) ? it : [R(it)];
    // pptxgenjs writes a pPr for every run, so every run carries the bullet; with align set,
    // a bullet run does not start a new paragraph (only breakLine does).
    return runs.map((r, j) => ({ text: r.text, options: Object.assign({}, o, r.options,
      { bullet: { indent: 18 }, align: "left" },
      j === runs.length - 1 && i < items.length - 1 ? { breakLine: true } : {}) }));
  }).flat();
  out.isBulletList = true;
  return out;
}
// A big number with a label under it.
function stat(slide, value, label, x, y, w, color, size = 40) {
  const hv = size / 72 * 1.25;
  text(slide, value, x, y, w, hv, { fontSize: size, bold: true, color, valign: "bottom" });
  text(slide, label, x, y + hv + 0.05, w, 0.95, { fontSize: 17, color: C.text2 });
}
// Axis titles as plain text boxes outside the chart frame: x under it, y rotated on its left.
function axisLabels(slide, xt, yt, x, y, w, h) {
  text(slide, xt, x, y + h + 0.02, w, 0.4, { fontSize: 16, color: C.text1, align: "center" });
  const L = h * 0.9;
  text(slide, yt, x - 0.25 - L / 2, y + h / 2 - 0.2, L, 0.4,
    { fontSize: 16, color: C.text1, align: "center", valign: "middle", rotate: 270 });
}
const add = (master, section) => pres.addSlide({ masterName: master, sectionTitle: section });

// ================================================================ 1. Title
pres.addSection({ title: "Mở đầu" });
let s = add("TITLE", "Mở đầu");
s.addText("Isotropic Gaussian as a Training Signal, Not a Geometry", { placeholder: "title" });
s.addText("Kiểm chứng hai tuyên bố của LeJEPA (Balestriero & LeCun, 2025) qua giả thuyết H1 và H3",
  { placeholder: "body" });
text(s, [R("Sinh viên thực hiện: ", { fontSize: 20, color: C.text2 }),
  NL("Phạm Nhật Khoa", { bold: true, fontSize: 20, color: C.text1 }),
  R("Giảng viên: ", { fontSize: 20, color: C.text2 }),
  R("Ninh Khánh Duy", { bold: true, fontSize: 20, color: C.text1 })],
0.8, 5.6, 7.0, 1.0);
plate(s, 8.4, 1.3, 4.3, 4.9);
fit(s, "f_title.png", 8.7, 1.6, 3.7, 1.0, { alt: "z tuân theo phân phối Gauss chuẩn N(0, I_K)" });
text(s, "Mục tiêu LeJEPA ép lên embedding", 8.7, 2.75, 3.7, 0.5, { fontSize: 18, color: C.text2, align: "center" });
fit(s, "slice.png", 8.6, 3.4, 3.9, 2.6, { alt: "Đám mây Gauss 2 chiều và histogram hình chiếu so với N(0,1)" });
s.addNotes("~20 giây. Chào hội đồng. Đề tài kiểm chứng LeJEPA. Hôm nay tập trung vào hai giả thuyết H1 và H3; H2, H4 chỉ tóm tắt ở cuối.");

// ================================================================ 2. Loss
s = add("CONTENT", "Mở đầu");
s.addText("LeJEPA trong một công thức", { placeholder: "title" });
plate(s, 0.6, 1.4, 12.1, 2.05);
fit(s, "f_loss.png", 0.9, 1.6, 11.5, 1.65, { alt: "Hàm mất mát LeJEPA" });
plate(s, 0.6, 3.75, 5.9, 2.95, C.background2, "card predict");
text(s, [NL("Số hạng dự đoán", { bold: true, fontSize: 24 }),
  NL("Mọi view tăng cường của một ảnh dự đoán embedding trung bình z̄.", { fontSize: 20 }),
  R("Nếu chỉ có số hạng này: mọi ảnh cho cùng một embedding (sụp đổ).", { fontSize: 20, color: C.text2 })],
0.9, 4.0, 5.3, 2.6);
plate(s, 6.8, 3.75, 5.9, 2.95, C.background2, "card sigreg");
text(s, [NL("SIGReg chống sụp đổ", { bold: true, fontSize: 24, color: C.accent2 }),
  NL("Kéo phân phối embedding về Gauss đẳng hướng N(0, I).", { fontSize: 20 }),
  R("λ cân bằng hai số hạng; là siêu tham số duy nhất.", { fontSize: 20, color: C.text2 })],
7.1, 4.0, 5.3, 2.6);
s.addNotes("~1 phút. Mỗi ảnh có V view. Số hạng đầu: mọi view dự đoán trung bình; một mình nó thì sụp đổ. Số hạng hai: SIGReg kéo phân phối embedding về Gauss đẳng hướng. Câu hỏi của bài: vì sao chọn N(0, I), và SIGReg thực sự tối ưu cái gì.");

// ================================================================ 3. SIGReg
s = add("CONTENT", "Mở đầu");
s.addText("SIGReg kiểm tra từng lát chiếu một chiều", { placeholder: "title" });
fit(s, "slice.png", 0.6, 1.35, 8.0, 3.4, { align: "l", alt: "Đám mây embedding, hướng chiếu a và histogram của hình chiếu so với N(0,1)" });
plate(s, 8.9, 1.35, 3.8, 3.4);
text(s, [NL("Cramér–Wold", { bold: true, fontSize: 22 }),
  NL("P = N(0, I) khi và chỉ khi mọi hình chiếu một chiều của z là N(0, 1).", { fontSize: 18 }),
  R("Mỗi bước: rút M = 512 hướng a ngẫu nhiên, kiểm từng hướng.", { fontSize: 18, color: C.text2 })],
9.15, 1.55, 3.35, 3.0);
plate(s, 0.6, 4.95, 12.1, 1.85);
chip(s, "Epps–Pulley", 0.85, 5.12, C.accent2, 1.9);
fit(s, "f_ep.png", 2.95, 5.05, 9.4, 1.1, { alt: "Thống kê Epps-Pulley" });
text(s, "Khoảng cách giữa hàm đặc trưng mẫu φ̂ₙ và hàm đặc trưng ψ của N(0, 1), có trọng số w(t).",
  0.85, 6.22, 11.6, 0.45, { fontSize: 17, color: C.text2 });
s.addNotes("~1 phút 10. Không kiểm được phân phối nhiều chiều trực tiếp; Cramér–Wold cho phép kiểm từng hình chiếu 1 chiều. Mỗi bước rút 512 hướng. Với mỗi hướng dùng Epps-Pulley: so hàm đặc trưng mẫu với của N(0,1). Chú ý chữ n: EP tính trên minibatch n mẫu, đây là điểm của H3.");

// ================================================================ 4. Two questions
s = add("CONTENT", "Mở đầu");
s.addText("Hai câu hỏi hôm nay", { placeholder: "title" });
const q = [
  ["H1", "Hình học", "Embedding có cần đẳng hướng để probe tuyến tính tốt không?", "Mệnh đề 1–2", C.accent2, 0.6],
  ["H3", "Ước lượng", "SIGReg trên minibatch n mẫu thực sự tối ưu cái gì?", "Mệnh đề 3–4", C.accent1, 6.8],
];
for (const [tag, head, ques, props, col, x] of q) {
  plate(s, x, 1.45, 5.9, 4.55, C.background2, "card " + tag);
  text(s, [R(tag, { bold: true, fontSize: 54, color: col }), R("   " + head, { bold: true, fontSize: 28 })],
    x + 0.35, 1.7, 5.2, 1.0, { valign: "middle" });
  text(s, ques, x + 0.35, 2.95, 5.2, 1.7, { fontSize: 24 });
  text(s, "→ " + props + " + thực nghiệm", x + 0.35, 5.05, 5.2, 0.6, { fontSize: 20, bold: true, color: col });
}
text(s, "H2 (hình dạng Gauss) và H4 (loss có dự đoán accuracy?) được tóm tắt ở slide kết luận.",
  0.6, 6.25, 12.1, 0.45, { fontSize: 17, color: C.text2 });
s.addNotes("~30 giây. Báo cáo có 4 giả thuyết; hôm nay chọn hai giả thuyết có lý thuyết riêng: H1 về hình học, H3 về ước lượng. Mỗi cái: mệnh đề dự đoán, thực nghiệm kiểm.");

// ================================================================ 5. Section H1
pres.addSection({ title: "H1" });
s = add("SECTION", "H1");
s.addText("H1 · Có cần đẳng hướng cho probe tuyến tính?", { placeholder: "title" });
s.addText("LeJEPA (Lemma 1–2): bất đẳng hướng làm tăng bias của ridge và phương sai hệ số OLS, nên embedding nên đẳng hướng. Ta kiểm lập luận này.",
  { placeholder: "body" });
s.addNotes("~20 giây. Nêu lập luận của LeJEPA cho probe tuyến tính.");

// ================================================================ 6. Prop 1
s = add("CONTENT", "H1");
s.addText("Mệnh đề 1: đổi tọa độ không đổi dự đoán", { placeholder: "title" });
plate(s, 0.6, 1.35, 12.1, 2.1);
chip(s, "Mệnh đề 1", 0.85, 1.52);
fit(s, "f_p1.png", 3.2, 1.5, 6.9, 0.95, { alt: "(W^T z)^T W^-1 beta = z^T beta" });
text(s, [R("Z′ = ZW, W khả nghịch, n ≥ K. Loss chỉ phụ thuộc dự đoán ⇒ nghiệm trên Z′ là "),
  B("W⁻¹β"), R(": dự đoán giống hệt trên mọi điểm test.")], 0.85, 2.6, 11.6, 0.75,
{ fontSize: 20, align: "center" });
fit(s, "p1.png", 0.6, 3.65, 8.4, 3.1, { alt: "Cùng dữ liệu hai lớp ở tọa độ gốc và sau whitening; đường biên và nhãn các điểm test không đổi" });
plate(s, 9.25, 3.65, 3.45, 3.1);
text(s, bullets([
  [R("Cùng một bộ phân loại, chỉ đổi thước đo: "), B("cm hay inch")],
  [R("Lemma 2 so phương sai "), B("hệ số"), R(", không so dự đoán")],
  [R("Đẳng hướng chỉ tác động qua "), B("regularization")],
], { fontSize: 18 }), 9.45, 3.85, 3.1, 2.8);
s.addNotes("~1 phút 30. Ý chính: đổi tọa độ bằng ma trận W khả nghịch, mỗi bộ phân loại trên Z có một bản sao trên ZW cho cùng dự đoán, nhờ đẳng thức trên. Hình: whitening dữ liệu, đường biên đi theo, ngôi sao giữ lớp. Lemma 2 của LeJEPA so tr(Var(beta hat)), là phương sai hệ số, phụ thuộc tọa độ; rủi ro dự đoán thì không. Vậy đẳng hướng chỉ có thể quan trọng qua regularization: weight decay, hoặc implicit bias khi n < K.");

// ================================================================ 7. Prop 2
s = add("CONTENT", "H1");
s.addText("Mệnh đề 2: ridge ngầm chọn một prior", { placeholder: "title" });
plate(s, 0.6, 1.35, 12.1, 2.1);
chip(s, "Mệnh đề 2", 0.85, 1.52);
fit(s, "f_p2.png", 2.7, 1.5, 8.0, 0.9, { alt: "Ridge trên ZW là trung bình hậu nghiệm với prior N(0, sigma^2/lambda W W^T)" });
text(s, "tối ưu Bayes khi và chỉ khi", 2.4, 2.62, 4.6, 0.6, { fontSize: 20, align: "right", valign: "middle" });
fit(s, "f_p2b.png", 7.2, 2.55, 3.0, 0.72, { align: "l", alt: "W W^T tỉ lệ với Omega" });
text(s, "Ω: hiệp phương sai prior của hệ số đúng", 10.3, 2.62, 2.25, 0.7, { fontSize: 14, color: C.text2 });
fit(s, "p2.png", 0.6, 3.65, 8.4, 3.1, { alt: "Tỉ lệ ridge giữ lại theo từng hướng chính, với phổ gốc và sau whitening" });
plate(s, 9.25, 3.65, 3.45, 3.1);
text(s, bullets([
  [R("Đẳng hướng tối ưu "), B("chỉ khi"), R(" nhãn trải đều mọi hướng")],
  [R("Nhãn ở hướng phương sai lớn ⇒ "), B("bất đẳng hướng có lợi")],
  [R("Lemma 1 của LeJEPA là "), B("trường hợp xấu nhất")],
], { fontSize: 18 }), 9.45, 3.85, 3.1, 2.8);
s.addNotes("~1 phút 30. Khi có regularization thì sao? Ridge trên ZW tương đương đặt prior Gauss có hiệp phương sai tỉ lệ W W^T. Nó tối ưu khi prior này khớp prior thật của bài toán. Hình: với phổ gốc, ridge giữ các hướng mạnh (thường mang nhãn) và nén nhiễu; whitening thì giữ tất cả như nhau, nhiễu lọt qua. Vậy đẳng hướng chỉ tối ưu khi nhãn trải đều mọi hướng. Lemma 1 của LeJEPA đặt nhãn ở hướng phương sai nhỏ nhất: trường hợp xấu nhất. Đặc trưng thật rơi vào trường hợp nào: phần thực nghiệm trả lời.");

// ================================================================ 8. Section H3
pres.addSection({ title: "H3" });
s = add("SECTION", "H3");
s.addText("H3 · SIGReg trên minibatch tối ưu cái gì?", { placeholder: "title" });
s.addText("Mỗi bước chỉ có n mẫu. Ước lượng EP gốc (V-statistic) có chệch không, và chệch kéo embedding về đâu?",
  { placeholder: "body" });
s.addNotes("~15 giây. Chuyển sang câu hỏi ước lượng.");

// ================================================================ 9. Bias
s = add("CONTENT", "H3");
s.addText("Nguồn gốc độ chệch: đường chéo của ma trận cặp", { placeholder: "title" });
plate(s, 0.6, 1.35, 12.1, 1.55);
fit(s, "f_bias.png", 0.85, 1.5, 6.0, 1.25, { align: "l", alt: "Kỳ vọng của bình phương modulus hàm đặc trưng mẫu" });
text(s, "⇒", 6.95, 1.8, 0.6, 0.6, { fontSize: 32, align: "center", valign: "middle", color: C.accent1 });
fit(s, "f_bias2.png", 7.6, 1.6, 4.9, 1.0, { alt: "Kỳ vọng EP bằng n L(P) cộng B(P)" });
fit(s, "pairs.png", 0.6, 3.1, 8.4, 3.65, { alt: "Ma trận cặp n x n: V gồm cả đường chéo bằng 1, U bỏ đường chéo" });
plate(s, 9.25, 3.1, 3.45, 3.65);
text(s, bullets([
  [R("|φ̂ₙ|² chứa "), B("n ô chéo luôn bằng 1"), R(", không mang thông tin")],
  [B("B(P) ≥ 0"), R(", bằng 0 chỉ khi P là một điểm ⇒ thưởng cho "), B("co cụm")],
  [R("LeJEPA (Thm 6) gọi là không đáng kể, nhưng không tìm cực tiểu")],
], { fontSize: 18 }), 9.45, 3.3, 3.1, 3.35);
s.addNotes("~1 phút 10. |phi hat|^2 là trung bình của n^2 ô cos(t(x_j - x_k)). n ô chéo luôn bằng 1 bất kể dữ liệu. Kỳ vọng vì vậy lệch một lượng (1 - |phi|^2)/n. Cộng lại: loss kỳ vọng bằng khoảng cách thật cộng bias B(P). B bằng 0 chỉ khi phân phối là một điểm, nên nó kéo embedding co lại. LeJEPA nói bias không đáng kể nhưng không tính nó kéo về đâu.");

// ================================================================ 10. Prop 3
s = add("CONTENT", "H3");
s.addText("Mệnh đề 3: embedding bị co về 1 − 1/n", { placeholder: "title" });
fit(s, "p3.png", 0.6, 1.35, 7.6, 5.4, { align: "l", alt: "Hàm L(s)+B(s)/n theo s với n = 4, 8, 32 và vô cùng; cực tiểu dịch trái khi n nhỏ" });
plate(s, 8.45, 1.35, 4.25, 5.4);
chip(s, "Mệnh đề 3", 8.7, 1.52);
text(s, "Với P = N(0, s²), w(t) = exp(−bt²):", 8.7, 2.1, 3.8, 0.45, { fontSize: 17, color: C.text2 });
fit(s, "f_p3.png", 8.7, 2.55, 3.8, 0.9, { alt: "s sao bằng 1 - 2(1+b)/(3n) + O(n^-2)" });
text(s, "LeJEPA dùng b = 1/2:", 8.7, 3.6, 3.8, 0.45, { fontSize: 17, color: C.text2 });
fit(s, "f_p3b.png", 8.7, 4.05, 3.8, 1.0, { alt: "s sao xấp xỉ 1 - 1/n" });
text(s, [NL("n = 16 ⇒ s* = 0.94", { bold: true, fontSize: 24, color: C.accent1 }),
  R("mất ~12% phương sai, không phụ thuộc mạng", { fontSize: 17, color: C.text2 })], 8.7, 5.35, 3.8, 1.2);
s.addNotes("~1 phút 20. Hình 'cái bát trên mặt dốc': L(s) là cái bát có đáy ở s = 1; B(s)/n là mặt dốc đẩy về s nhỏ. Cực tiểu dịch trái, càng nhiều khi n nhỏ. Khai triển quanh s = 1 (định lý hàm ẩn) ra công thức; với trọng số của LeJEPA, b = 1/2, hằng số đúng bằng 1: s* ≈ 1 - 1/n. Ví dụ batch mỗi thiết bị n = 16: độ lệch chuẩn 0.94, mất khoảng 12% phương sai.");

// ================================================================ 11. Prop 4
s = add("CONTENT", "H3");
s.addText("Mệnh đề 4: bỏ đường chéo là hết chệch", { placeholder: "title" });
plate(s, 0.6, 1.35, 12.1, 2.25);
chip(s, "Mệnh đề 4", 0.85, 1.52);
fit(s, "f_p4.png", 0.85, 2.0, 6.6, 1.45, { alt: "U-statistic: (n|phi hat|^2 - 1)/(n-1) bằng trung bình cos trên các cặp j khác k" });
text(s, "⇒", 7.55, 2.35, 0.6, 0.7, { fontSize: 32, align: "center", valign: "middle", color: C.accent2 });
fit(s, "f_p4b.png", 8.25, 2.25, 4.2, 0.9, { alt: "Kỳ vọng EP^U bằng n L(P)" });
plate(s, 0.6, 3.85, 7.3, 2.9, C.background2, "code card");
text(s, "Sửa đúng một dòng code", 0.85, 4.0, 6.8, 0.45, { fontSize: 20, bold: true });
text(s, [NL("# V (gốc): |φ̂|² gồm cả đường chéo", { color: C.text2 }),
  NL("err = (c - phi)**2 + s**2"),
  NL("# U (sửa): bỏ đường chéo", { color: C.text2 }),
  NL("mod2 = (n*(c**2 + s**2) - 1) / (n - 1)", { bold: true, color: C.accent2 }),
  R("err = mod2 - 2*phi*c + phi**2")],
0.85, 4.55, 6.85, 2.05, { fontFace: "Courier New", fontSize: 16, paraSpaceAfter: 2 });
plate(s, 8.15, 3.85, 4.55, 2.9);
text(s, bullets([
  [B("Không chệch"), R(" với mọi n ≥ 2: cực tiểu đúng tại N(0, 1)")],
  [R("Vẫn "), B("O(nM)"), R(" như bản gốc")],
  [R("Cùng ý tưởng MMD không chệch (Gretton 2012), U-statistic (Hoeffding 1948)")],
], { fontSize: 18 }), 8.4, 4.05, 4.1, 2.6);
s.addNotes("~55 giây. Bỏ n ô chéo và chia cho n(n-1) thay vì n^2: được U-statistic, không chệch. Loss kỳ vọng chỉ còn n L(P), cực tiểu đúng ở N(0,1) với mọi n. Trong code chỉ là một dòng. Kết thúc lý thuyết; chuyển sang thực nghiệm, mỗi mệnh đề có một dự đoán để kiểm.");

// ================================================================ 12. Setup + predictions
pres.addSection({ title: "Thực nghiệm" });
s = add("CONTENT", "Thực nghiệm");
s.addText("Thiết lập và các dự đoán cần kiểm", { placeholder: "title" });
plate(s, 0.6, 1.35, 4.3, 5.4);
text(s, "Thiết lập", 0.85, 1.55, 3.9, 0.5, { fontSize: 22, bold: true });
text(s, bullets([
  "CIFAR-10, ResNet-18 + projector 64 chiều",
  "Loss LeJEPA, batch 256, 50–100 epoch",
  "Probe trên đặc trưng đóng băng: linear, kNN, ridge",
  "Mô phỏng tuyến tính để kiểm lý thuyết chính xác",
], { fontSize: 18 }), 0.85, 2.15, 3.85, 4.4);
const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text1 } } });
s.addTable([
  [hdr("Mệnh đề"), hdr("Dự đoán"), hdr("Kiểm bằng")],
  ["1", "Đủ nhãn: đổi phổ không đổi accuracy", "CIFAR-10"],
  ["2", "Ít nhãn: whitening có hại nếu nhãn ở hướng phương sai lớn", "Mô phỏng + CIFAR-10"],
  ["3", "V co embedding về 1 − 1/n; U giữ 1", "Mô phỏng"],
  ["3", "Số hạng SIGReg (V) tỉ lệ 1/n", "CIFAR-10"],
], { x: 5.2, y: 1.35, w: 7.5, colW: [1.35, 4.15, 2.0], fontSize: 18, color: C.text1,
  border: { type: "solid", pt: 0.75, color: HEX.accent4 }, valign: "middle", margin: 0.08,
  rowH: [0.55, 0.95, 1.2, 0.95, 0.95], fill: { color: C.background1 }, align: "left" });
s.addNotes("~40 giây. Thiết lập ngắn gọn. Bảng: bốn dự đoán từ bốn mệnh đề và chỗ kiểm. Thứ tự trình bày giống phần lý thuyết: H1 trước rồi H3.");

// ================================================================ 13. H1 synthetic
s = add("CONTENT", "Thực nghiệm");
s.addText("H1 · Mô phỏng: thứ hạng phụ thuộc prior của nhãn", { placeholder: "title" });
const r15 = fit(s, "h1_sim.png", 0.6, 1.35, 8.4, 4.4, { align: "l", alt: "Excess risk của ridge theo mức bất đẳng hướng, khi nhãn ở hướng phương sai lớn và nhỏ" });
text(s, "Ridge trên các bản co giãn của cùng đặc trưng (K = 64, n = 32, 300 lần lặp). Khi phạt → 0 và n > K, mọi γ cho cùng rủi ro (Mệnh đề 1).",
  0.6, r15.y + r15.h + 0.15, 8.4, 0.85, { fontSize: 16, color: C.text2 });
plate(s, 9.25, 1.35, 3.45, 5.4);
stat(s, "4.5×", "rủi ro giảm (0.64 → 0.14) khi nhãn ở hướng phương sai lớn", 9.5, 1.6, 3.0, C.accent2, 48);
stat(s, "0.65 → 1.00", "rủi ro tăng khi nhãn ở hướng phương sai nhỏ: trường hợp của LeJEPA", 9.5, 3.85, 3.0, C.accent1, 32);
s.addNotes("~50 giây. Bắt đầu với H1. Mô phỏng Mệnh đề 2: cùng một bộ đặc trưng, co giãn phổ theo gamma. Khi nhãn ở hướng phương sai lớn, càng bất đẳng hướng rủi ro càng thấp, giảm 4.5 lần. Khi nhãn ở hướng nhỏ thì ngược lại. Thứ hạng đi theo prior của bài toán, đúng dự đoán.");

// ================================================================ 14. H1 CIFAR
s = add("CONTENT", "Thực nghiệm");
s.addText("H1 · CIFAR-10: whitening phá few-shot, không đổi full-label", { placeholder: "title" });
const gLab = ["γ = 0 (whitening)", "0.5", "1 (gốc)", "2"];
// Two line groups so the flat full-label line gets its labels above and the few-shot lines below.
s.addChart([
  { type: pres.charts.LINE, data: [{ name: "Toàn bộ 50k nhãn", labels: gLab, values: [86.2, 86.1, 86.1, 86.1] }],
    options: { chartColors: [HEX.dk1], dataLabelPosition: "t" } },
  { type: pres.charts.LINE, data: [
    { name: "10-shot", labels: gLab, values: [39.1, 71.4, 75.5, 78.8] },
    { name: "1-shot", labels: gLab, values: [20.2, 41.4, 52.7, 55.4] }],
    options: { chartColors: [HEX.accent2, HEX.accent1], dataLabelPosition: "b" } },
], {
  x: 1.05, y: 1.35, w: 7.15, h: 4.45, lineSize: 3,
  lineDataSymbol: "none", showLegend: true, legendPos: "t", legendFontSize: 16,
  legendFontFace: "+mn-lt", legendColor: HEX.dk1,
  valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20, valAxisLabelFontSize: 14,
  catAxisLabelFontSize: 15, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2,
  valGridLine: { color: "D5DCE5", size: 0.75 }, catGridLine: { style: "none" },
  showValue: true, dataLabelFontSize: 13, dataLabelFontFace: "+mn-lt",
  dataLabelColor: HEX.dk1, dataLabelFormatCode: "0.0", objectName: "chart H1 accuracy",
});
axisLabels(s, "Mức bất đẳng hướng γ (phổ λₖ → λₖ^γ)", "Accuracy ridge probe (%)", 1.05, 1.35, 7.15, 4.45);
text(s, "Backbone EP, trung bình 3 seed (độ lệch chuẩn ≤ 0.6); 2M cho kết quả tương tự.",
  0.6, 6.35, 7.6, 0.4, { fontSize: 15, color: C.text2 });
plate(s, 8.5, 1.35, 4.2, 5.4);
stat(s, "86.1–86.2", "đủ nhãn: γ không ảnh hưởng (Mệnh đề 1)", 8.75, 1.55, 3.75, C.text1, 34);
stat(s, "52.7 → 20.2", "1-shot khi whitening (Mệnh đề 2)", 8.75, 3.1, 3.75, C.accent1, 34);
stat(s, "98%", "tán xạ giữa lớp nằm trong 5% thành phần chính đầu (26/512)", 8.75, 4.65, 3.75, C.accent2, 34);
s.addNotes("~1 phút. Áp phép đổi phổ lên đặc trưng thật đã huấn luyện. Đủ nhãn: đường trên cùng phẳng, đúng Mệnh đề 1. Ít nhãn: whitening làm 1-shot rơi từ 53 xuống 20 phần trăm. Lý do: 98% thông tin phân lớp nằm ở 5% hướng phương sai lớn nhất, tức là trường hợp có lợi của Mệnh đề 2. Đặc trưng SIGReg thực tế rất bất đẳng hướng, và điều đó có ích. Chuyển sang H3.");

// ================================================================ 15. H3 synthetic
s = add("CONTENT", "Thực nghiệm");
s.addText("H3 · Mô phỏng: V bám đúng 1 − 1/n, U giữ 1", { placeholder: "title" });
fit(s, "h3_sim.png", 0.6, 1.35, 7.6, 5.4, { align: "l", alt: "Độ lệch chuẩn embedding theo n: V theo 1-1/n, U giữ ở 1" });
plate(s, 8.5, 1.35, 4.2, 5.4);
stat(s, "≤ 0.006", "sai lệch giữa V và 1 − 1/n, ở mọi n từ 4 đến 256", 8.8, 1.6, 3.7, C.accent1, 48);
stat(s, "1.000 ± 0.005", "U-statistic: không co", 8.8, 3.6, 3.7, C.accent2, 36);
text(s, "Encoder tuyến tính, dữ liệu Gauss, chỉ SIGReg (λ = 1), 2000 bước, 2 seed.", 8.8, 5.6, 3.7, 0.9,
  { fontSize: 15, color: C.text2 });
s.addNotes("~50 giây. Sang H3. Mô phỏng sạch: chỉ SIGReg, encoder tuyến tính. Đường V nằm đúng trên đường dự đoán 1 - 1/n, sai lệch không quá 0.006. U giữ ở 1. Mệnh đề 3 và 4 được xác nhận định lượng.");

// ================================================================ 16. H3 CIFAR
s = add("CONTENT", "Thực nghiệm");
s.addText("H3 · CIFAR-10: chệch có thật, nhưng phương sai lấn át", { placeholder: "title" });
const nLab = ["8", "16", "32", "64", "256"];
s.addChart(pres.charts.BAR, [
  { name: "V-statistic", labels: nLab, values: [66.2, 71.2, 75.4, 77.8, 83.1] },
  { name: "U-statistic", labels: nLab, values: [67.6, 72.1, 75.4, 78.7, 83.3] },
], {
  x: 1.05, y: 1.35, w: 7.05, h: 4.95, barDir: "col", barGapWidthPct: 60,
  chartColors: [HEX.accent1, HEX.accent2], showLegend: true, legendPos: "t", legendFontSize: 16,
  legendFontFace: "+mn-lt", legendColor: HEX.dk1,
  valAxisMinVal: 60, valAxisMaxVal: 86, valAxisMajorUnit: 5, valAxisLabelFontSize: 14,
  catAxisLabelFontSize: 16, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2,
  valGridLine: { color: "D5DCE5", size: 0.75 }, catGridLine: { style: "none" },
  showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt",
  dataLabelColor: HEX.dk1, dataLabelFormatCode: "0.0", objectName: "chart H3 accuracy",
});
axisLabels(s, "Kích thước chunk n để tính SIGReg", "Accuracy linear probe (%)", 1.05, 1.35, 7.05, 4.95);
plate(s, 8.4, 1.35, 4.3, 5.4);
text(s, [NL("32.1 → 16.6 → 8.35 → 4.08", { bold: true, fontSize: 20, color: C.accent1 }),
  R("số hạng SIGReg (V), n = 8 → 64: giảm một nửa khi n gấp đôi (≈ 260/n)", { fontSize: 16, color: C.text2 })],
8.65, 1.6, 3.85, 1.4);
//   keeps "cả 3 seed", "p = 0.13" and "n = 256" on one line each
stat(s, "+1.4 điểm", "U hơn V ở n = 8; +0.9 ở n = 16 (cả 3 seed, p = 0.13); bằng nhau ở n = 256",
  8.65, 3.0, 3.85, C.accent2, 34);
stat(s, "−16.9 / −15.7", "điểm mất đi của V / U khi n giảm từ 256 xuống 8", 8.65, 4.85, 3.85, C.text1, 30);
s.addNotes("~1 phút 10. Trên CIFAR-10 chỉ đổi kích thước mẫu n để tính SIGReg, batch tối ưu vẫn 256. Số hạng SIGReg của V giảm một nửa mỗi khi n gấp đôi: đúng bias B/n. U không bao giờ tệ hơn, hơn 1.4 điểm ở n = 8. Ở n = 16, U hơn ở cả 3 seed, trung bình 0.9 điểm, nhưng p = 0.13 nên chưa có ý nghĩa thống kê. Nói thẳng: lợi ích nhỏ. Accuracy giảm khoảng 16–17 điểm khi n nhỏ cho cả hai (V mất 16.9, U mất 15.7), nên ở n nhỏ phương sai mới là vấn đề chính. U có ích khi tính SIGReg theo từng thiết bị với shard nhỏ.");

// ================================================================ 17. Conclusion
pres.addSection({ title: "Kết luận" });
s = add("CLOSING", "Kết luận");
s.addText("Kết luận", { placeholder: "title" });
plate(s, 0.6, 1.35, 12.1, 1.35, C.background1, "message");
text(s, [R("N(0, I) là một "), B("tín hiệu huấn luyện", { color: C.accent2 }), R(" tốt, nhưng không phải "),
  B("tính chất hình học", { color: C.accent1 }), R(" giải thích vì sao đặc trưng tốt.")],
0.9, 1.45, 11.5, 1.15, { fontSize: 26, valign: "middle" });
const concl = [
  ["H1", C.accent2, 0.6, "Đẳng hướng chỉ tác động qua regularization. Đặc trưng thật bất đẳng hướng, và điều đó giúp few-shot (1-shot 53% → 20% khi whitening)."],
  ["H3", C.accent1, 6.8, "V-statistic co embedding về 1 − 1/n. U-statistic sửa bằng một dòng; có ích khi n nhỏ, ví dụ SIGReg theo từng thiết bị."],
];
for (const [tag, col, x, body] of concl) {
  plate(s, x, 2.95, 5.9, 2.35, C.background1, "card " + tag);
  text(s, tag, x + 0.3, 3.1, 1.2, 0.7, { fontSize: 36, bold: true, color: col, valign: "middle" });
  text(s, body, x + 0.3, 3.85, 5.3, 1.35, { fontSize: 19 });
}
plate(s, 0.6, 5.5, 12.1, 1.3, C.background1, "card H2 H4");
text(s, [B("Chi tiết trong báo cáo. "), B("H2: "), R("EP hơn 2M 1.8–3.6 điểm, nhưng Gauss hóa sau huấn luyện chỉ lấy lại dưới 10% khoảng cách. "),
  B("H4: "), R("loss dự đoán accuracy chỉ trong một cấu hình cố định.")],
0.9, 5.6, 11.5, 1.1, { fontSize: 18, valign: "middle" });
s.addNotes("~30 giây. Chốt thông điệp. Nhắc H2 và H4 mỗi cái một câu. Cảm ơn, mời câu hỏi.");

// ================================================================ 18. Backup
s = add("CONTENT", "Kết luận");
s.addText("Dự phòng · H2 và H4", { placeholder: "title" });
const th = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text1 }, align: "center" } });
const tr = (a, b, c, d) => [a, { text: b, options: { bold: true, align: "center" } },
  { text: c, options: { align: "center" } }, { text: d, options: { align: "center" } }];
s.addTable([
  [th("CIFAR-10, 100 epoch, 3 seed"), th("EP"), th("2M"), th("Δ")],
  tr("Backbone, linear", "87.28", "85.50", "+1.78"),
  tr("Backbone, kNN (cosine)", "86.53", "84.11", "+2.41"),
  tr("Backbone, kernel", "86.07", "83.90", "+2.17"),
  tr("Projector, linear", "84.67", "81.87", "+2.80"),
  tr("Projector, kNN (cosine)", "84.59", "81.04", "+3.55"),
  tr("Projector |excess kurtosis|", "0.33", "2.34", "−2.00"),
], { x: 0.6, y: 1.35, w: 7.3, colW: [3.6, 1.25, 1.25, 1.2], fontSize: 17, color: C.text1, rowH: 0.62,
  border: { type: "solid", pt: 0.75, color: HEX.accent4 }, valign: "middle", margin: 0.08, fill: { color: C.background1 } });
text(s, "p ≤ 0.007 cho mọi dòng (paired t-test qua seed).", 0.6, 5.85, 7.3, 0.4, { fontSize: 15, color: C.text2 });
plate(s, 8.2, 1.35, 4.5, 5.4);
text(s, [NL("H2: hình dạng có phải nguyên nhân?", { bold: true, fontSize: 19 }),
  NL("RBIG10 làm projector 2M gần Gauss như EP, nhưng kNN chỉ +0.25 (81.04 → 81.29): dưới 10% khoảng cách 3.6 điểm.", { fontSize: 17 }),
  NL(" ", { fontSize: 8 }),
  NL("H4: loss có dự đoán accuracy?", { bold: true, fontSize: 19 }),
  R("12 run EP: Spearman ρ = −0.94 (−0.985 sau chia λ^0.25). Gãy khi đổi estimator (n = 16: loss 0.9 vs 0.1, cùng 71–72%) và khi λ = 0 (loss ~10⁻⁶, accuracy 40%).", { fontSize: 17 })],
8.45, 1.55, 4.05, 5.0);
s.addNotes("Slide dự phòng cho câu hỏi về H2 và H4. Không trình bày nếu không được hỏi.");

// ---------------------------------------------------------------- write
(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
