// Builds the IEEE-conference-format paper (Word .docx) from the experiment results.
//   cd paper && npm install && node build_paper.js
// Inputs (all produced by scripts in ../scripts):
//   results_gos.json, results_v1.json   multi-seed aggregates (aggregate_seeds.py)
//   analysis.json                        per-class accuracy, timing, queries, calibration (paper_analysis.py)
//   results_extra.json                   component / threshold / strategy experiments (collect_extra.py)
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType, WidthType,
  BorderStyle, SectionType, TabStopType, LevelFormat, HeadingLevel, VerticalAlign, Footer, PageNumber,
} = require("docx");

const HERE = __dirname;
const load = (f) => JSON.parse(fs.readFileSync(path.join(HERE, f), "utf8"));
const loadOpt = (f) => (fs.existsSync(path.join(HERE, f)) ? load(f) : null);
const GOS = load("results_gos.json");
const V1 = load("results_v1.json");
const AN = load("analysis.json");
const EX = loadOpt("results_extra.json") || { components: {}, threshold: {}, strategies: {} };

const row = (R, k) => R.rows.find((r) => r.method === k);
const pm = (R, k, m = "acc") => `${row(R, k)[m + "_mean"].toFixed(1)} ± ${row(R, k)[m + "_std"].toFixed(1)}`;
const mean = (R, k, m = "acc") => row(R, k)[m + "_mean"].toFixed(1);
const r1 = (R, k) => Number(mean(R, k));
const dd = (a, b, Ra = GOS, Rb = GOS) => (r1(Ra, a) - r1(Rb, b)).toFixed(1);
const comp = (R, better, base) => R.comparisons.find((c) => c.better === better && c.baseline === base);
const fmtp = (p) => (p < 0.001 ? "< 0.001" : p.toFixed(3));
const f1 = (x) => (x === undefined || x === null ? "–" : Number(x).toFixed(1));
const sgn = (x) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(1);
const PC = (k) => AN.per_class[k].map((v) => (v * 100).toFixed(1));

// ---------------------------------------------------------------- references (numbered in order of first citation)
const REF = {
  prasad: 'D. K. Prasad, D. Rajan, L. Rachmawati, E. Rajabally, and C. Quek, "Video processing from electro-optical sensors for object detection and tracking in a maritime environment: A survey," *IEEE Trans. Intell. Transp. Syst.*, vol. 18, no. 8, pp. 1993-2016, 2017.',
  marvel: 'E. Gundogdu, B. Solmaz, V. Yücesoy, and A. Koç, "MARVEL: A large-scale image dataset for maritime vessels," in *Proc. Asian Conf. Comput. Vis. (ACCV)*, 2016, pp. 165-180.',
  seaships: 'Z. Shao, W. Wu, Z. Wang, W. Du, and C. Li, "SeaShips: A large-scale precisely annotated dataset for ship detection," *IEEE Trans. Multimedia*, vol. 20, no. 10, pp. 2593-2604, 2018.',
  leclerc: 'M. Leclerc, R. Tharmarasa, M. C. Florea, A.-C. Boury-Brisset, T. Kirubarajan, and N. Duclos-Hindié, "Ship classification using deep learning techniques for maritime target tracking," in *Proc. Int. Conf. Inf. Fusion (FUSION)*, 2018, pp. 737-744.',
  pan: 'S. J. Pan and Q. Yang, "A survey on transfer learning," *IEEE Trans. Knowl. Data Eng.*, vol. 22, no. 10, pp. 1345-1359, 2010.',
  tobin: 'J. Tobin, R. Fong, A. Ray, J. Schneider, W. Zaremba, and P. Abbeel, "Domain randomization for transferring deep neural networks from simulation to the real world," in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2017, pp. 23-30.',
  tremblay: 'J. Tremblay *et al.*, "Training deep networks with synthetic data: Bridging the reality gap by domain randomization," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)*, 2018, pp. 969-977.',
  richter: 'S. R. Richter, V. Vineet, S. Roth, and V. Koltun, "Playing for data: Ground truth from computer games," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2016, pp. 102-118.',
  synthia: 'G. Ros, L. Sellart, J. Materzynska, D. Vazquez, and A. M. Lopez, "The SYNTHIA dataset: A large collection of synthetic images for semantic segmentation of urban scenes," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 3234-3243.',
  rareplanes: 'J. Shermeyer, T. Hossler, A. Van Etten, D. Hogan, R. Lewis, and D. Kim, "RarePlanes: Synthetic data takes flight," in *Proc. IEEE Winter Conf. Appl. Comput. Vis. (WACV)*, 2021, pp. 207-217.',
  bendavid: 'S. Ben-David, J. Blitzer, K. Crammer, A. Kulesza, F. Pereira, and J. W. Vaughan, "A theory of learning from different domains," *Mach. Learn.*, vol. 79, no. 1-2, pp. 151-175, 2010.',
  wangdeng: 'M. Wang and W. Deng, "Deep visual domain adaptation: A survey," *Neurocomputing*, vol. 312, pp. 135-153, 2018.',
  dann: 'Y. Ganin and V. Lempitsky, "Unsupervised domain adaptation by backpropagation," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2015, pp. 1180-1189.',
  adda: 'E. Tzeng, J. Hoffman, K. Saenko, and T. Darrell, "Adversarial discriminative domain adaptation," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2017, pp. 7167-7176.',
  cdan: 'M. Long, Z. Cao, J. Wang, and M. I. Jordan, "Conditional adversarial domain adaptation," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2018, pp. 1640-1650.',
  mcd: 'K. Saito, K. Watanabe, Y. Ushiku, and T. Harada, "Maximum classifier discrepancy for unsupervised domain adaptation," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 3723-3732.',
  dan: 'M. Long, Y. Cao, J. Wang, and M. I. Jordan, "Learning transferable features with deep adaptation networks," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2015, pp. 97-105.',
  coral: 'B. Sun and K. Saenko, "Deep CORAL: Correlation alignment for deep domain adaptation," in *Proc. Eur. Conf. Comput. Vis. Workshops (ECCVW)*, 2016, pp. 443-450.',
  adabn: 'Y. Li, N. Wang, J. Shi, J. Liu, and X. Hou, "Revisiting batch normalization for practical domain adaptation," arXiv:1603.04779, 2016.',
  cyclegan: 'J.-Y. Zhu, T. Park, P. Isola, and A. A. Efros, "Unpaired image-to-image translation using cycle-consistent adversarial networks," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 2223-2232.',
  cycada: 'J. Hoffman *et al.*, "CyCADA: Cycle-consistent adversarial domain adaptation," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2018, pp. 1989-1998.',
  fda: 'Y. Yang and S. Soatto, "FDA: Fourier domain adaptation for semantic segmentation," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2020, pp. 4085-4095.',
  pseudolabel: 'D.-H. Lee, "Pseudo-label: The simple and efficient semi-supervised learning method for deep neural networks," in *Proc. ICML Workshop Challenges Represent. Learn.*, 2013.',
  meanteacher: 'A. Tarvainen and H. Valpola, "Mean teachers are better role models: Weight-averaged consistency targets improve semi-supervised deep learning results," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2017, pp. 1195-1204.',
  fixmatch: 'K. Sohn *et al.*, "FixMatch: Simplifying semi-supervised learning with consistency and confidence," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2020, pp. 596-608.',
  remixmatch: 'D. Berthelot *et al.*, "ReMixMatch: Semi-supervised learning with distribution alignment and augmentation anchoring," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2020.',
  settles: 'B. Settles, "Active learning literature survey," Univ. Wisconsin-Madison, Madison, WI, USA, Comput. Sci. Tech. Rep. 1648, 2009.',
  gal: 'Y. Gal, R. Islam, and Z. Ghahramani, "Deep Bayesian active learning with image data," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2017, pp. 1183-1192.',
  coreset: 'O. Sener and S. Savarese, "Active learning for convolutional neural networks: A core-set approach," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2018.',
  badge: 'J. T. Ash, C. Zhang, A. Krishnamurthy, J. Langford, and A. Agarwal, "Deep batch active learning by diverse, uncertain gradient lower bounds," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2020.',
  aada: 'J.-C. Su, Y.-H. Tsai, K. Sohn, B. Liu, S. Maji, and M. Chandraker, "Active adversarial domain adaptation," in *Proc. IEEE Winter Conf. Appl. Comput. Vis. (WACV)*, 2020, pp. 739-748.',
  clue: 'V. Prabhu, A. Chandrasekaran, K. Saenko, and J. Hoffman, "Active domain adaptation via clustering uncertainty-weighted embeddings," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021, pp. 8505-8514.',
  gradcam: 'R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 618-626.',
  gradcampp: 'A. Chattopadhay, A. Sarkar, P. Howlader, and V. N. Balasubramanian, "Grad-CAM++: Generalized gradient-based visual explanations for deep convolutional networks," in *Proc. IEEE Winter Conf. Appl. Comput. Vis. (WACV)*, 2018, pp. 839-847.',
  gos: '"Game of Deep Learning: Ship datasets," Kaggle, 2019. [Online]. Available: https://www.kaggle.com/datasets/arpitjain007/game-of-deep-learning-ship-datasets',
  resnet: 'K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770-778.',
  imagenet: 'J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2009, pp. 248-255.',
  adamw: 'I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019.',
  sgdr: 'I. Loshchilov and F. Hutter, "SGDR: Stochastic gradient descent with warm restarts," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2017.',
  pytorch: 'A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep learning library," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2019, pp. 8024-8035.',
  guo: 'C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2017, pp. 1321-1330.',
  naeini: 'M. P. Naeini, G. F. Cooper, and M. Hauskrecht, "Obtaining well calibrated probabilities using Bayesian binning," in *Proc. AAAI Conf. Artif. Intell.*, 2015, pp. 2901-2907.',
  tsne: 'L. van der Maaten and G. Hinton, "Visualizing data using t-SNE," *J. Mach. Learn. Res.*, vol. 9, pp. 2579-2605, 2008.',
};
const ORDER = [];
const cite = (keys) => "[" + keys.split(",").map((k) => {
  k = k.trim();
  if (!REF[k]) throw new Error("unknown reference " + k);
  if (!ORDER.includes(k)) ORDER.push(k);
  return ORDER.indexOf(k) + 1;
}).join("], [") + "]";

// ---------------------------------------------------------------- page geometry (US Letter, IEEE conference)
const COL = 5040; // 3.5 in column width (DXA)
const GAP = 360;  // 0.25 in column gap
const FULL = 2 * COL + GAP;
const FONT = "Times New Roman";

// ---------------------------------------------------------------- inline markup: *italic* **bold** _{sub} ^{sup} [@key,key]
function runs(text, base = {}) {
  text = text.replace(/@@(\w+)@@/g, (_, k) => ({ COMPONENTS: componentsText, THRESHOLD: thresholdText, STRATEGIES: strategiesText })[k]());
  text = text.replace(/\[@([^\]]+)\]/g, (_, k) => cite(k));
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith("*")) out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    else if (t.startsWith("_")) out.push(new TextRun({ text: t.slice(2, -1), subScript: true, ...base }));
    else out.push(new TextRun({ text: t.slice(2, -1), superScript: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}
const P = (text, opts = {}) => new Paragraph({ children: runs(text), ...opts });
const P0 = (text) => P(text, { indent: { firstLine: 0 } });
let secN = 0, subN = 0;
const ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"];
const H1 = (t) => { subN = 0; return new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(`${ROMAN[secN++]}. ${t}`)] }); };
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(`${String.fromCharCode(65 + subN++)}. ${t}`)] });
const bullet = (text) => new Paragraph({ children: runs(text), numbering: { reference: "bul", level: 0 } });
const numbered = (text, ref) => new Paragraph({ children: runs(text), numbering: { reference: ref, level: 0 } });

function EQ(text, n) {
  return new Paragraph({
    indent: { firstLine: 0 }, spacing: { before: 60, after: 60 }, keepLines: true,
    tabStops: [{ type: TabStopType.CENTER, position: COL / 2 }, { type: TabStopType.RIGHT, position: COL }],
    children: [new TextRun("\t"), ...runs(text), new TextRun(`\t(${n})`)],
  });
}

// figures; wide figures span both columns (own single-column section)
let figN = 0;
const WIDE = Symbol("wide");
function figParas(file, caption, widthIn) {
  const buf = fs.readFileSync(path.join(HERE, "figures", file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const W = Math.round(widthIn * 96);
  figN++;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, indent: { firstLine: 0 }, keepNext: true, spacing: { before: 120 },
      children: [new ImageRun({ type: "png", data: buf, transformation: { width: W, height: Math.round(W * h / w) } })] }),
    new Paragraph({ alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 0 }, spacing: { before: 60, after: 160 },
      children: runs(`Fig. ${figN}. ${caption}`, { size: 16 }) }),
  ];
}
const FIG = (file, caption, widthIn = 3.45) => figParas(file, caption, widthIn);
const WFIG = (file, caption, widthIn = 7.0) => ({ [WIDE]: figParas(file, caption, widthIn) });

// tables: IEEE style (caption above, horizontal rules only)
let tabN = 0;
const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const LINE = { style: BorderStyle.SINGLE, size: 6, color: "000000" };
function TAB(title, header, body, widths, note, opts = {}) {
  tabN++;
  const left = opts.leftCols || 1;
  const cell = (t, i, isHead, isLast) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    margins: { top: 15, bottom: 15, left: 50, right: 50 },
    verticalAlign: VerticalAlign.CENTER,
    borders: { top: isHead ? LINE : NONE, bottom: isHead || isLast ? LINE : NONE, left: NONE, right: NONE },
    children: [new Paragraph({ alignment: i < left ? AlignmentType.LEFT : AlignmentType.CENTER, indent: { firstLine: 0 },
      keepNext: !isLast, children: runs(String(t), { size: 16, bold: isHead }) })],
  });
  const rows = [new TableRow({ tableHeader: true, cantSplit: true, children: header.map((t, i) => cell(t, i, true, false)) })];
  body.forEach((r, j) => rows.push(new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, false, j === body.length - 1)) })));
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, indent: { firstLine: 0 }, keepNext: true, spacing: { before: 160 },
      children: [new TextRun({ text: `TABLE ${ROMAN[tabN - 1]}`, size: 16, smallCaps: true })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, indent: { firstLine: 0 }, keepNext: true, spacing: { after: 60 },
      children: [new TextRun({ text: title, size: 16, smallCaps: true })] }),
    new Table({ width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: widths, rows,
      alignment: AlignmentType.CENTER,
      borders: { top: NONE, bottom: NONE, left: NONE, right: NONE, insideHorizontal: NONE, insideVertical: NONE } }),
    new Paragraph({ indent: { firstLine: 0 }, spacing: { before: 40, after: 160 }, children: note ? runs(note, { size: 14 }) : [] }),
  ];
}

// algorithm box: one bordered cell with numbered lines
function ALGO(title, lines) {
  const B = { style: BorderStyle.SINGLE, size: 6, color: "000000" };
  const paras = [new Paragraph({ indent: { firstLine: 0 }, spacing: { after: 40 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "000000", space: 2 } },
    children: runs(title, { size: 16 }) })];
  let n = 0;
  for (const l of lines) {
    const ind = (l.match(/^ */)[0].length / 2) * 220;
    const t = l.trim();
    const numbered = !t.startsWith("Input") && !t.startsWith("Output");
    paras.push(new Paragraph({ indent: { left: ind + (numbered ? 300 : 0), hanging: numbered ? 300 : 0 },
      tabStops: [{ type: TabStopType.LEFT, position: ind + 300 }],
      children: runs((numbered ? `${++n}:\t` : "") + t, { size: 16 }) }));
  }
  return [
    new Table({ width: { size: COL, type: WidthType.DXA }, columnWidths: [COL],
      rows: [new TableRow({ children: [new TableCell({ width: { size: COL, type: WidthType.DXA },
        margins: { top: 60, bottom: 60, left: 100, right: 100 }, borders: { top: B, bottom: B, left: NONE, right: NONE },
        children: paras })] })] }),
    new Paragraph({ indent: { firstLine: 0 }, spacing: { after: 120 }, children: [] }),
  ];
}

// ---------------------------------------------------------------- numbers used in the text
const C_uda_src = comp(GOS, "uda_full", "source_only");
const C_uda_few = comp(GOS, "uda_full", "target_fewshot_100lbl");
const C_hyb_few = comp(GOS, "active_hybrid_100lbl", "target_fewshot_100lbl");
const C_hyb_ft = comp(GOS, "active_hybrid_100lbl", "source_finetune_100lbl");
const tax_gain = dd("uda_full", "uda_full", GOS, V1);
const gapClosed = ((r1(GOS, "active_hybrid_100lbl") - r1(GOS, "source_only")) / (r1(GOS, "target_oracle") - r1(GOS, "source_only")) * 100).toFixed(0);
const Q = AN.queries;
const qShare = (s, c) => (Q[s][3][c] / Q[s][3].reduce((a, b) => a + b, 0) * 100).toFixed(0);
const T = AN.times;
const REL = AN.reliability;

// extra experiments (seed 0 unless stated)
const CMP = EX.components;
const full0 = CMP.full ? CMP.full.uda_full : r1(GOS, "uda_full");
const compRow = (key, label, desc) => {
  const c = CMP[key];
  if (!c || c.uda_full === undefined) return [label, desc, "–", "–"];
  return [label, desc, f1(c.uda_full), sgn(c.uda_full - full0)];
};
const compDelta = (key) => (CMP[key] && CMP[key].uda_full !== undefined ? CMP[key].uda_full - full0 : null);
const TH = EX.threshold;
const thRow = (t) => (TH[t] ? [t, f1(TH[t].acc), f1(TH[t].f1), TH[t].ece.toFixed(3),
  TH[t].mask == null ? "–" : (TH[t].mask * 100).toFixed(1), TH[t].pl_acc == null ? "–" : (TH[t].pl_acc * 100).toFixed(1)] : [t, "–", "–", "–", "–", "–"]);
const ST = EX.strategies;
const stCell = (s, n) => (ST[s] && ST[s][n] && ST[s][n].n ? `${ST[s][n].mean.toFixed(1)} ± ${ST[s][n].std.toFixed(1)}` : "–");
const stMean = (s, n) => (ST[s] && ST[s][n] && ST[s][n].n ? ST[s][n].mean : null);

// ---------------------------------------------------------------- front matter
const title = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, indent: { firstLine: 0 },
    children: [new TextRun({ text: "Label-Efficient Sim-to-Real Transfer for Maritime Vessel Classification with Domain Adaptation, Self-Training and Active Learning", size: 48 })] }),
  ...[["First A. Author", 22, false], ["Dept. of Computer Science and Engineering", 20, true], ["University Name", 20, true],
     ["City, Country", 20, true], ["author@university.edu", 20, false]].map(([t, s, it]) =>
    new Paragraph({ alignment: AlignmentType.CENTER, indent: { firstLine: 0 }, children: [new TextRun({ text: t, size: s, italics: it })] })),
  new Paragraph({ indent: { firstLine: 0 }, spacing: { after: 360 }, children: [] }),
];

const abstract = [
  new Paragraph({ alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 0 }, spacing: { after: 120 }, children: [
    new TextRun({ text: "Abstract", bold: true, italics: true, size: 18 }),
    new TextRun({ text: "—Deep vessel classifiers need large labelled image collections, which are slow and costly to obtain for maritime and naval imagery. " +
      "We study how far a classifier trained on procedurally rendered synthetic ships can be transferred to real photographs while keeping manual labelling to a minimum. " +
      "The proposed pipeline combines (i) domain randomisation and Fourier domain adaptation at the image level, (ii) conditional adversarial and correlation-alignment feature adaptation, " +
      "(iii) mean-teacher self-training with confidence thresholding and distribution alignment, and (iv) a hybrid uncertainty-diversity active-learning query that spends a small annotation budget. " +
      `On the five-class Game of Ships benchmark, the unsupervised pipeline raises real-image accuracy from ${mean(GOS, "source_only")}% (synthetic training only) to ${pm(GOS, "uda_full")}% without a single real label, ` +
      `outperforming a network trained on 100 labelled real images (${pm(GOS, "target_fewshot_100lbl")}%). ` +
      `With 100 actively selected labels (2.1% of the unlabelled pool) it reaches ${pm(GOS, "active_hybrid_100lbl")}%, compared with ${pm(GOS, "source_finetune_100lbl")}% for conventional fine-tuning with the same budget and ${mean(GOS, "target_oracle")}% for full supervision on 4,689 labels. ` +
      `Grad-CAM inspection exposed a label-semantics mismatch between the renderer and the target taxonomy; aligning the synthetic class definitions improved zero-label accuracy by ${tax_gain} points and reduced the standard deviation across seeds from ${row(V1, "uda_full").acc_std.toFixed(1)} to ${row(GOS, "uda_full").acc_std.toFixed(1)} points. ` +
      "We further report component and hyper-parameter ablations, a comparison of query strategies, calibration and feature-space analyses. All results are averaged over three seeds, and the complete pipeline runs on a 4 GB laptop GPU.", bold: true, size: 18 }),
  ] }),
  new Paragraph({ alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 0 }, spacing: { after: 120 }, children: [
    new TextRun({ text: "Index Terms", bold: true, italics: true, size: 18 }),
    new TextRun({ text: "—sim-to-real transfer, synthetic data, unsupervised domain adaptation, self-training, active learning, maritime vessel classification, explainability.", bold: true, size: 18 }),
  ] }),
];

// ---------------------------------------------------------------- body
const body = [
  H1("Introduction"),
  P("Automatic recognition of vessels in electro-optical imagery supports maritime surveillance, port management, search and rescue, fisheries control and naval situational awareness [@prasad,marvel]. " +
    "Convolutional neural networks (CNNs) achieve high accuracy on this task when trained on thousands of labelled photographs [@seaships,leclerc], but such labels are expensive. Images must be collected in many sea states, " +
    "lighting conditions and viewpoints, vessel categories often require expert knowledge to assign correctly, and for naval platforms data may be restricted, classified or simply unavailable. " +
    "Every new sensor, region or class definition can require a new labelling campaign."),
  P("Synthetic data offers an attractive alternative because a renderer produces unlimited images with perfect labels at no annotation cost [@richter,synthia,rareplanes]. However, a model trained only on rendered images " +
    "usually performs poorly on real photographs because of the *domain gap*: differences in texture, colour, illumination, clutter and sensor effects between simulation and reality [@tobin,tremblay]. " +
    "Transfer learning and domain adaptation [@pan,wangdeng] provide tools to reduce this gap, but they are usually studied on generic benchmarks, one technique at a time, and rarely with a realistic budget of human labels."),
  P("This paper investigates computational methods that transfer a vessel classifier from synthetic maritime scenes to real naval imagery while minimising the number of manually labelled real images. We address four research questions:"),
  numbered("*RQ1:* How much accuracy can be recovered on real photographs without any real labels?", "rq"),
  numbered("*RQ2:* How much does each adaptation component contribute, and how sensitive is the result to its key hyper-parameters?", "rq"),
  numbered("*RQ3:* When a small labelling budget is available, which images should a human annotate, and how does the result compare with conventional fine-tuning?", "rq"),
  numbered("*RQ4:* Can explainability methods reveal *why* transfer fails and guide the design of the synthetic data?", "rq"),
  P("To answer them we combine complementary techniques into a single staged pipeline and measure the contribution of each stage on real photographs. The main contributions are:"),
  bullet("A modular sim-to-real pipeline for vessel classification that chains image-level adaptation, feature-level alignment, mean-teacher self-training and active learning, evaluated as a progressive ablation (Section III)."),
  bullet(`An empirical study on real photographs over three seeds with paired statistics, showing that the unsupervised pipeline (0 real labels) already exceeds a model trained on 100 real labels, and that 100 actively chosen labels improve accuracy by ${dd("active_hybrid_100lbl", "source_finetune_100lbl")} points over standard fine-tuning (Section V).`),
  bullet("Leave-one-out component ablations, a pseudo-label threshold study and a comparison of four active-learning query strategies, which together show where the gains come from."),
  bullet("The finding, obtained through Grad-CAM explainability, that the *semantics* of synthetic classes matter as much as their appearance. Aligning the renderer with the target dataset's class definitions produced the largest single gain and greatly reduced variance. We relate this to the joint-error term of domain-adaptation theory [@bendavid]."),
  bullet("An open-source implementation that runs end to end in about 30-45 minutes per seed on a single 4 GB laptop GPU."),
  P("The rest of the paper is organised as follows. Section II reviews related work. Section III describes the renderer and the adaptation pipeline. Section IV presents the experimental setup and Section V the results. Section VI discusses practical implications and limitations, and Section VII concludes."),

  H1("Related Work"),
  H2("Synthetic Data for Visual Recognition"),
  P("Rendered data have been used to train detectors and segmentation networks for driving scenes [@richter,synthia] and overhead aircraft recognition [@rareplanes]. Domain randomisation [@tobin] instead trains on renders whose appearance is randomised so strongly that the real world appears as just another variation, " +
    "and Tremblay *et al.* [@tremblay] showed that randomised synthetic data can train object detectors for real images. Unlike photo-realistic game engines, procedural renderers are cheap to build and fully controllable, which makes it possible to study precisely which properties of the synthetic data matter. We exploit this control in our taxonomy experiment."),
  H2("Unsupervised Domain Adaptation"),
  P("Unsupervised domain adaptation (UDA) uses unlabelled target images to reduce the domain gap [@wangdeng]. Theory bounds the target error by the source error, a divergence between the domains and the error of the best joint hypothesis [@bendavid]. " +
    "Adversarial methods minimise the divergence term: DANN [@dann] learns domain-invariant features through a gradient reversal layer, ADDA [@adda] uses separate encoders, CDAN [@cdan] conditions the domain discriminator on classifier predictions, and MCD [@mcd] uses the disagreement of two classifiers. " +
    "Statistical approaches match feature moments, either with maximum mean discrepancy [@dan] or second-order statistics (Deep CORAL) [@coral]. AdaBN [@adabn] simply re-estimates batch-normalisation statistics on target data. " +
    "At the pixel level, CycleGAN-based methods [@cyclegan,cycada] translate source images into the target style, and Fourier domain adaptation (FDA) [@fda] achieves a similar effect without training by transferring the low-frequency amplitude spectrum of target images."),
  H2("Self-Training and Semi-Supervised Learning"),
  P("Self-training labels target images with the model's own confident predictions [@pseudolabel]. The mean teacher [@meanteacher] produces more stable targets with an exponential moving average of the weights, and FixMatch [@fixmatch] trains a strongly augmented view on pseudo-labels from a weakly augmented one. " +
    "Distribution alignment [@remixmatch] counteracts the collapse of pseudo-labels onto a few classes. These techniques are particularly effective after feature alignment, when the initial pseudo-labels are already reasonably accurate."),
  H2("Active Learning and Active Domain Adaptation"),
  P("Active learning chooses which samples to annotate [@settles]. Uncertainty sampling selects samples with high predictive entropy or a small margin, Bayesian approaches estimate model uncertainty [@gal], and the core-set approach [@coreset] selects samples that cover the feature space. " +
    "BADGE [@badge] combines uncertainty and diversity through gradient embeddings. Active domain adaptation selects target samples under a domain shift: AADA [@aada] weights uncertainty by a domain discriminator and CLUE [@clue] clusters uncertainty-weighted embeddings. " +
    "Our hybrid strategy follows the same principle with a simple entropy pre-filter followed by k-center selection, which adds no hyper-parameters beyond the candidate-pool size."),
  H2("Maritime Vessel Recognition"),
  P("Public maritime datasets include MARVEL [@marvel], SeaShips [@seaships], the Singapore Maritime Dataset [@prasad] and Game of Ships [@gos]. Deep CNNs are now the standard approach for vessel classification [@leclerc], but almost all published results assume a large labelled training set. " +
    "Few works study sim-to-real transfer for this domain, and we are not aware of a study that combines it with active learning under a realistic labelling budget."),
  H2("Explainability"),
  P("Class activation mapping methods such as Grad-CAM [@gradcam] and Grad-CAM++ [@gradcampp] highlight the image regions that drive a CNN's decision. They are mostly used for qualitative inspection. We use Grad-CAM both qualitatively and with a simple quantitative statistic, and show that it can expose errors in the *design of the training data* rather than only in the model."),

  H1("Method"),
  H2("Problem Setup"),
  P("We are given a labelled synthetic source set *D*_{s} = {(*x*_{i}^{s}, *y*_{i}^{s})}, an unlabelled pool of real images *D*_{t} = {*x*_{j}^{t}}, and an annotation budget of *B* real labels that may be spent in *R* rounds. " +
    "The goal is to maximise classification accuracy on a held-out real test set over *K* = 5 classes. The network consists of a feature extractor *G* (backbone and bottleneck) that produces a feature *f* = *G*(*x*), and a linear classifier *C* with prediction *p* = softmax(*C*(*f*)). An overview of the pipeline is given in Fig. 1."),
  ...FIG("fig_pipeline.png", "Overview of the proposed pipeline. Stages S1-S3 use only unlabelled real images; stage S4 requests a small number of human labels chosen by active learning."),
  H2("Theoretical Motivation"),
  P("For a hypothesis *h*, the target error ε_{t}(*h*) is bounded by [@bendavid]"),
  EQ("ε_{t}(*h*) ≤ ε_{s}(*h*) + ½ *d*_{HΔH}(*D*_{s}, *D*_{t}) + λ^{∗},", 1),
  P0("where ε_{s} is the source error, *d*_{HΔH} measures how well the two domains can be distinguished by classifiers in the hypothesis class, and λ^{∗} is the error of the best hypothesis on both domains together. " +
    "Image-level randomisation and feature alignment (S1-S2) reduce the divergence term, self-training (S3) and active labels (S4) further adapt the decision boundary to the target. " +
    "λ^{∗}, however, is a property of the *labelling functions*: if a synthetic class does not mean the same thing as the real class with the same name, no single classifier can be correct on both domains, λ^{∗} is large, and no amount of alignment can remove this error. This is exactly the failure that our taxonomy experiment exposes (Section V-D)."),
  H2("Procedural Renderer and Taxonomy Alignment"),
  P("A procedural renderer draws 128 × 128 scenes, rendered at twice the resolution and down-sampled for anti-aliasing. Every scene randomises the sky gradient, horizon height, sea colour, wave pattern, foam and wake at the waterline, " +
    "and the vessel's length (50-92% of the image width), position, heading (left or right) and vertical scale. Each class has its own parametric drawer, summarised in Table I, with randomised dimensions and colour palettes."),
  ...TAB("Class-specific cues of the procedural renderer",
    ["Class", "Drawn geometry (randomised)"],
    [["Cargo", "Long hull; stacked containers in 2-5 tiers with random colours; aft superstructure with funnel"],
     ["Carrier (gos)", "Tall slab-sided box hull; livery block; deck lines; bridge at the forward end; stern ramp"],
     ["Cruise", "White hull with coloured band; 3-5 stepped white decks with window rows; coloured funnel"],
     ["Military (gos)", "65%: grey surface combatant with sloped superstructure, mast, hangar, gun and missile boxes; 35%: aircraft carrier"],
     ["Tanker", "Low hull with red boot-top; pipe rack and manifolds along the deck; aft superstructure"],
     ["Carrier (v1)", "Aircraft carrier: flat flight deck, island superstructure, parked aircraft"]],
    [1150, 3890], "gos: taxonomy aligned with Game of Ships. v1: original renderer, used only in the taxonomy ablation, where military contains only surface combatants."),
  P("Our first renderer (denoted *v1*) drew aircraft carriers for the *carrier* class. Grad-CAM analysis (Section V-E) revealed that in the target dataset the *carrier* class denotes vehicle carriers (pure car and truck carriers), whereas aircraft carriers are labelled *military*. " +
    "The aligned renderer (*gos*) therefore draws a tall, slab-sided vehicle-carrier hull with a forward bridge and stern ramp for *carrier*, and draws an aircraft carrier for 35% of *military* samples. Fig. 2 compares both renderers with real images."),
  WFIG("fig_samples.png", "One example per class. Top: original synthetic renderer (v1). Middle: taxonomy-aligned renderer (gos). Bottom: real Game of Ships photographs. In the real data the carrier class contains vehicle carriers, not aircraft carriers, which are labelled military.", 5.6),
  H2("Image-Level Adaptation"),
  P("*Domain randomisation* (DR) is applied on the GPU to each synthetic batch. It consists of a random per-channel colour cast (±25%), colour jitter of brightness, contrast and saturation, fog or haze blended with a random grey-blue colour, " +
    "a random gamma between 0.7 and 1.3, Gaussian blur, simulated low resolution (down- and up-sampling by a factor of 0.35-0.8 with probability 0.4) and additive sensor noise. A strength parameter scales all ranges."),
  P("*Fourier domain adaptation* [@fda] replaces the low-frequency amplitude spectrum of a source image with that of a random real image while keeping the source phase, which carries most of the structural information:"),
  EQ("*x*^{s→t} = *F*^{−1}([*M*_{β} ∘ *A*(*x*^{t}) + (1 − *M*_{β}) ∘ *A*(*x*^{s}), *P*(*x*^{s})]),", 2),
  P0("where *A* and *P* are the amplitude and phase of the Fourier transform *F*, and *M*_{β} is a centred square mask covering a fraction β of the spectrum. We apply FDA with probability 0.5 and sample β uniformly from [0, 0.03] for each batch. " +
    "FDA transfers global colour, illumination and contrast statistics of real photographs, for example overcast skies and grey seas, without changing the ship's shape."),
  H2("Feature-Level Alignment"),
  P("A domain discriminator *D*, a two-layer perceptron, receives the outer product *f* ⊗ *p* of features and predictions (CDAN [@cdan]) through a gradient reversal layer [@dann]. The feature extractor is therefore trained to produce features from which the domain cannot be predicted, separately for each class:"),
  EQ("*L*_{adv} = −E_{s}[log *D*(*f* ⊗ *p*)] − E_{t}[log(1 − *D*(*f* ⊗ *p*))].", 3),
  P0("The reversal coefficient follows the usual schedule 2/(1 + exp(−10*q*)) − 1, where *q* is the training progress. In addition, the CORAL loss [@coral] aligns the feature covariance matrices *C*_{s} and *C*_{t} of the two domains:"),
  EQ("*L*_{coral} = ‖*C*_{s} − *C*_{t}‖_{F}^{2} / (4*d*^{2}),", 4),
  P0("where *d* is the feature dimension. CDAN aligns the joint distribution of features and predictions, while CORAL is a cheap, stable second-order constraint that complements it."),
  H2("Mean-Teacher Self-Training"),
  P("A teacher network with weights θ′ ← αθ′ + (1 − α)θ (α = 0.995) predicts class probabilities *q* on a weakly augmented real image (flip and small crop). The probabilities are rescaled by distribution alignment [@remixmatch], " +
    "i.e., multiplied by the ratio between a uniform prior and the running mean of the teacher's predictions and renormalised. Predictions with confidence above τ = 0.9 become pseudo-labels *ŷ* for a strongly augmented view of the same image (colour distortion, blur and cutout):"),
  EQ("*L*_{st} = E_{t}[1(max *q* ≥ τ) · CE(*p*(*x*_{strong}^{t}), *ŷ*)].", 5),
  P0("The teacher keeps its own batch-normalisation statistics computed on real images, which acts as a built-in form of AdaBN [@adabn], and the teacher, not the student, is used for evaluation. Before S3 begins, AdaBN is applied once so that the first pseudo-labels are as accurate as possible."),
  H2("Active Learning"),
  P("In each round, the hybrid strategy first keeps the 10*b* pool images with the highest predictive entropy, where *b* is the per-round budget, and then applies k-center greedy selection [@coreset] in the teacher's feature space, measured against the images already labelled. " +
    "This picks samples that are both uncertain and mutually diverse, avoiding the redundant batches that pure entropy sampling tends to produce. The selected images are sent to an annotator and added to the labelled set with a cross-entropy loss *L*_{lab}. " +
    "Our implementation supports a human annotator through a CSV round trip, in which queries are written to a file and training resumes once the label column is filled, and a simulated oracle used in the experiments."),
  H2("Training Objective and Stages"),
  P("The overall loss is"),
  EQ("*L* = *L*_{src} + λ_{adv}*L*_{adv} + λ_{coral}*L*_{coral} + λ_{st}*L*_{st} + λ_{lab}*L*_{lab},", 6),
  P0("where *L*_{src} is the cross-entropy on synthetic images. Terms are enabled progressively, as listed in Table II and Algorithm 1. Each stage starts from the previous stage's weights, so that the contribution of each component can be measured. Stages without a teacher are evaluated after AdaBN on the real pool."),
  ...TAB("Training stages and active loss terms",
    ["Stage", "Added component", "Losses", "Steps"],
    [["S0", "Synthetic only", "*L*_{src}", "1500"],
     ["S1", "DR + FDA", "*L*_{src}", "2000"],
     ["S2", "CDAN + CORAL", "+ *L*_{adv}, *L*_{coral}", "1500"],
     ["S3", "Mean-teacher self-training", "+ *L*_{st}", "2500"],
     ["S4", "Active learning, 4 × 25 labels", "+ *L*_{lab}", "4 × 800"]],
    [700, 2140, 1400, 800]),
  ...ALGO("**Algorithm 1.** Label-efficient sim-to-real transfer", [
    "Input: synthetic set *D*_{s}, real pool *D*_{t}, budget *b* per round, rounds *R*",
    "Train *G*, *C* on *D*_{s} with *L*_{src}  (S0)",
    "Re-initialise; train with DR and FDA using amplitudes of *D*_{t}  (S1)",
    "Add CDAN and CORAL losses on *D*_{s} ∪ *D*_{t}  (S2)",
    "Apply AdaBN on *D*_{t}; initialise teacher θ′ ← θ",
    "for each step of S3 do",
    "  pseudo-label weak views of *D*_{t} with θ′ (threshold τ)",
    "  update θ with *L*_{src} + λ_{adv}*L*_{adv} + λ_{st}*L*_{st}; θ′ ← αθ′ + (1 − α)θ",
    "*L* ← ∅",
    "for *r* = 1 to *R* do",
    "  *U* ← the 10*b* images of *D*_{t} \\ *L* with highest entropy",
    "  *Q* ← k-center-greedy(*U*, anchors *L*, *b*)",
    "  *L* ← *L* ∪ annotate(*Q*); continue training with Eq. (6)",
    "Output: teacher network θ′",
  ]),

  H1("Experimental Setup"),
  H2("Datasets"),
  P("*Target (real).* We use the Game of Ships dataset [@gos], which contains 6,252 labelled photographs in five classes: cargo, military, carrier, cruise and tanker. The images were collected from the web, show vessels at many scales, viewpoints and backgrounds, and include harbours, coastlines and other ships. " +
    "A stratified split assigns 75% of the images to an unlabelled pool (4,689 images, labels hidden from all adaptation stages) and 25% to the test set (1,563 images). Table III gives the class distribution. The test set is used only for evaluation."),
  ...TAB("Dataset statistics",
    ["Class", "Synthetic train / test", "Real pool", "Real test"],
    [["Cargo", "500 / 100", "1,590", "530"], ["Carrier", "500 / 100", "687", "229"], ["Cruise", "500 / 100", "624", "208"],
     ["Military", "500 / 100", "875", "292"], ["Tanker", "500 / 100", "913", "304"], ["**Total**", "**2,500 / 500**", "**4,689**", "**1,563**"]],
    [1200, 1500, 1170, 1170]),
  P("*Source (synthetic).* The renderer produces 500 training and 100 test images per class for each taxonomy. The synthetic test set is used to monitor whether adaptation degrades performance on the source domain."),
  H2("Implementation Details"),
  P("The backbone is a ResNet-18 [@resnet] pre-trained on ImageNet [@imagenet], followed by a 256-dimensional bottleneck with batch normalisation and dropout 0.3. Images are resized to 112 × 112. " +
    "We use AdamW [@adamw] with linear warm-up over the first 5% of steps and cosine decay [@sgdr], and a backbone learning-rate multiplier of 0.1. The hyper-parameters are summarised in Table IV. They were set once, on the basis of the literature and a small proxy experiment, and were not tuned on the real test set. " +
    "Active learning runs 4 rounds of 25 labels (25, 50, 75 and 100 labels in total). Labels are supplied by a simulated oracle that reveals the hidden pool label, as is standard in active-learning studies. " +
    "The implementation uses PyTorch [@pytorch]; every experiment runs on a single NVIDIA RTX 3050 laptop GPU with 4 GB of memory."),
  ...TAB("Hyper-parameters",
    ["Setting", "Value"],
    [["Input size / batch size", "112 × 112 / 32 per domain"],
     ["Learning rate (S0, S1 / S2, S3 / S4)", "3 × 10^{−4} / 2 × 10^{−4} / 1 × 10^{−4}"],
     ["Backbone LR multiplier, weight decay", "0.1, AdamW default"],
     ["DR strength (S1-S2 / S3-S4)", "1.0 / 0.7"],
     ["FDA: β_{max}, probability", "0.03, 0.5"],
     ["λ_{adv} (S2 / S3-S4), λ_{coral}", "0.3 / 0.1, 1.0 (S2)"],
     ["λ_{st}, τ, EMA α", "1.0, 0.9, 0.995"],
     ["Active learning: rounds × budget, candidates", "4 × 25, 10*b*"],
     ["Baselines: few-shot / fine-tune / oracle steps", "800 / 800 / 3000"]],
    [2700, 2340]),
  H2("Baselines and Metrics"),
  P("We compare against (i) *real labels only*: the ImageNet-pretrained network trained only on 100 random labelled real images; (ii) *fine-tuning*: the synthetic-only model fine-tuned on the same 100 random real labels, the classic transfer-learning recipe; " +
    "(iii) *random active learning*: our pipeline with random instead of hybrid selection; and (iv) an *oracle* upper bound trained on all 4,689 labelled pool images. " +
    "We report accuracy, macro-averaged F1 and expected calibration error (ECE) with 15 equal-width bins [@naeini,guo]. The main experiments are repeated with seeds 0, 1 and 2, which change the network initialisation of new layers, the data order, the augmentations and the active-learning selection. " +
    "We report the mean ± sample standard deviation and use two-sided paired t-tests across seeds. With three seeds such tests have low power, so we also report how many seeds favour each method."),

  H1("Results"),
  H2("Main Results and Ablation (RQ1)"),
  P(`Table V lists all results with the aligned renderer. Training on synthetic images alone gives ${pm(GOS, "source_only")}% accuracy, well above the 20% of random guessing but far below the oracle. Each stage adds accuracy: AdaBN ${mean(GOS, "source_only+adabn")}%, DR + FDA ${mean(GOS, "dr_fda+adabn")}%, CDAN + CORAL ${mean(GOS, "dr_fda_align+adabn")}%, and mean-teacher self-training ${mean(GOS, "uda_full")}%. ` +
    `In total, unsupervised adaptation adds ${dd("uda_full", "source_only")} points without any real labels (3/3 seeds, *p* = ${fmtp(C_uda_src.p)}). Self-training and feature alignment contribute the largest gains (+${dd("uda_full", "dr_fda_align+adabn")} and +${dd("dr_fda_align+adabn", "dr_fda+adabn")} points). ` +
    `AdaBN alone, a parameter-free operation, already adds ${dd("source_only+adabn", "source_only")} points, which shows how much of the domain gap lies in low-level feature statistics. The fully unsupervised model is also very stable across seeds (standard deviation ${row(GOS, "uda_full").acc_std.toFixed(1)} points). ` +
    "The macro-F1 scores follow the same trend, so the gains are not caused by a bias towards the majority class."),
  ...TAB("Results on the real test set (mean ± std over 3 seeds)",
    ["Method", "Real labels", "Accuracy (%)", "Macro-F1 (%)", "ECE"],
    [["Synthetic only", "0", pm(GOS, "source_only"), pm(GOS, "source_only", "f1"), row(GOS, "source_only").ece_mean.toFixed(3)],
     ["+ AdaBN", "0", pm(GOS, "source_only+adabn"), pm(GOS, "source_only+adabn", "f1"), row(GOS, "source_only+adabn").ece_mean.toFixed(3)],
     ["+ DR + FDA", "0", pm(GOS, "dr_fda+adabn"), pm(GOS, "dr_fda+adabn", "f1"), row(GOS, "dr_fda+adabn").ece_mean.toFixed(3)],
     ["+ CDAN + CORAL", "0", pm(GOS, "dr_fda_align+adabn"), pm(GOS, "dr_fda_align+adabn", "f1"), row(GOS, "dr_fda_align+adabn").ece_mean.toFixed(3)],
     ["+ Self-training (UDA)", "0", `**${pm(GOS, "uda_full")}**`, `**${pm(GOS, "uda_full", "f1")}**`, row(GOS, "uda_full").ece_mean.toFixed(3)],
     ["Real labels only", "100", pm(GOS, "target_fewshot_100lbl"), pm(GOS, "target_fewshot_100lbl", "f1"), row(GOS, "target_fewshot_100lbl").ece_mean.toFixed(3)],
     ["Fine-tuning", "100", pm(GOS, "source_finetune_100lbl"), pm(GOS, "source_finetune_100lbl", "f1"), row(GOS, "source_finetune_100lbl").ece_mean.toFixed(3)],
     ["Ours, random AL", "100", pm(GOS, "active_random_100lbl"), pm(GOS, "active_random_100lbl", "f1"), row(GOS, "active_random_100lbl").ece_mean.toFixed(3)],
     ["Ours, hybrid AL", "100", `**${pm(GOS, "active_hybrid_100lbl")}**`, `**${pm(GOS, "active_hybrid_100lbl", "f1")}**`, row(GOS, "active_hybrid_100lbl").ece_mean.toFixed(3)],
     ["Oracle (all labels)", "4689", pm(GOS, "target_oracle"), pm(GOS, "target_oracle", "f1"), row(GOS, "target_oracle").ece_mean.toFixed(3)]],
    [1500, 640, 1080, 1080, 740],
    "Rows 2-4 are evaluated after AdaBN. AL = active learning. Best results with 0 and 100 labels in bold."),
  P("Table VI breaks accuracy down by class. Without adaptation, the network assigns many real cruise ships, carriers and tankers to the military class (Fig. 3), and tanker accuracy is only 6%. " +
    "Adaptation mainly fixes carrier, cruise and military, which reach about 90% without labels and are close to the oracle. Cargo and tanker remain the hardest classes; they are discussed in Section V-F."),
  ...TAB("Per-class accuracy (%) on the real test set, mean of 3 seeds",
    ["Method", "Cargo", "Carrier", "Cruise", "Military", "Tanker"],
    [["Synthetic only", ...PC("source_only")], ["+ AdaBN", ...PC("source_only+adabn")], ["+ DR + FDA", ...PC("dr_fda+adabn")],
     ["+ CDAN + CORAL", ...PC("dr_fda_align+adabn")], ["+ Self-training", ...PC("uda_full")], ["Ours, 100 labels", ...PC("active_hybrid_100lbl")],
     ["Real labels only", ...PC("target_fewshot_100lbl")], ["Fine-tuning", ...PC("source_finetune_100lbl")], ["Oracle", ...PC("target_oracle")]],
    [1440, 720, 720, 720, 720, 720]),
  ...FIG("fig_confusion.png", "Row-normalised confusion matrices (%) on the real test set, summed over 3 seeds.", 3.3),

  H2("Component Ablation and Sensitivity (RQ2)"),
  P("The progressive ablation measures what each stage adds *on top of* the previous ones. To measure what each component contributes *within* the full unsupervised pipeline, we remove one component at a time and retrain the affected stages (seed 0). Table VII reports the accuracy after self-training (S3)."),
  ...TAB("Leave-one-out ablation of the unsupervised pipeline (seed 0)",
    ["Variant", "Removed", "Acc. (%)", "Δ"],
    [["Full UDA pipeline", "–", f1(full0), "–"],
     compRow("no_fda", "w/o FDA", "Fourier amplitude transfer"),
     compRow("no_dr", "w/o DR", "appearance randomisation"),
     compRow("no_align", "w/o S2", "CDAN + CORAL"),
     compRow("no_distalign", "w/o DA", "distribution alignment")],
    [1500, 1800, 900, 840], "Δ: change in accuracy relative to the full pipeline (percentage points). DA = distribution alignment in S3."),
  P("@@COMPONENTS@@"),
  P("Table VIII varies the confidence threshold τ of self-training. A lower threshold accepts more pseudo-labels (higher mask rate) at the cost of lower pseudo-label accuracy, and a higher threshold accepts fewer but cleaner pseudo-labels. @@THRESHOLD@@"),
  ...TAB("Sensitivity to the pseudo-label threshold τ (seed 0)",
    ["τ", "Acc. (%)", "Macro-F1", "ECE", "Mask (%)", "PL acc. (%)"],
    ["0.7", "0.8", "0.9", "0.95"].map(thRow),
    [600, 900, 900, 840, 900, 900], "Mask: fraction of real images in the last training window whose pseudo-label was accepted. PL acc.: accuracy of accepted pseudo-labels (measured with the hidden labels, for analysis only)."),
  P(`Fig. 4 shows the training dynamics. During self-training, the fraction of accepted pseudo-labels rises from about 50% to ${(AN.selftrain_final.mask * 100).toFixed(0)}% while their accuracy stays at about ${(AN.selftrain_final.pl_acc * 100).toFixed(0)}%, i.e., the teacher labels more and more of the real pool without becoming less reliable. ` +
    `During feature alignment, the accuracy of the domain discriminator falls from above 80% towards ${(AN.align_final_d_acc * 100).toFixed(0)}%, which shows that the features become harder to separate by domain, although they do not become fully indistinguishable (50%).`),
  ...FIG("fig_dynamics.png", "Training dynamics for three seeds. Left: mask rate (solid) and accuracy of accepted pseudo-labels (dashed) during self-training. Right: domain-discriminator accuracy during feature alignment; 50% means the domains cannot be distinguished."),

  H2("Label Efficiency (RQ3)"),
  P(`Fig. 5 plots accuracy against the number of labelled real images. Without labels, our pipeline already outperforms the real-labels-only baseline trained on 100 images (+${dd("uda_full", "target_fewshot_100lbl")} points, 3/3 seeds, *p* = ${fmtp(C_uda_few.p)}). ` +
    `With 100 hybrid-selected labels, accuracy reaches ${pm(GOS, "active_hybrid_100lbl")}%, which beats the real-labels-only baseline by ${dd("active_hybrid_100lbl", "target_fewshot_100lbl")} points (*p* = ${fmtp(C_hyb_few.p)}) and fine-tuning by ${dd("active_hybrid_100lbl", "source_finetune_100lbl")} points (*p* = ${fmtp(C_hyb_ft.p)}), each in all three seeds. ` +
    `With only 2.1% of the pool labelled, the model closes ${gapClosed}% of the gap between synthetic-only training and full supervision. The first 25 labels give the largest improvement (+${dd("active_hybrid_25lbl", "uda_full")} points), and the curve is still rising at 100 labels, so larger budgets would yield further gains.`),
  ...FIG("fig_label_efficiency.png", "Real-test accuracy against the number of manually labelled real images (mean ± std over 3 seeds; shaded bands show the std). Markers at 100 labels are the conventional baselines."),
  P("Table IX compares four query strategies, all starting from the same unsupervised model: random, entropy (most uncertain), k-center (most diverse) and our hybrid. @@STRATEGIES@@"),
  ...TAB("Accuracy (%) of active-learning query strategies (3 seeds)",
    ["Strategy", "25", "50", "75", "100"],
    [["Random", ...["25", "50", "75", "100"].map((n) => stCell("random", n))],
     ["Entropy", ...["25", "50", "75", "100"].map((n) => stCell("entropy", n))],
     ["k-center", ...["25", "50", "75", "100"].map((n) => stCell("kcenter", n))],
     ["Hybrid (ours)", ...["25", "50", "75", "100"].map((n) => stCell("hybrid", n))]],
    [1240, 950, 950, 950, 950], "Column headers give the cumulative number of labelled real images."),
  P(`Fig. 6 shows which classes each strategy asks the annotator to label. Random selection follows the class distribution of the pool. The hybrid strategy instead concentrates on the classes that the unsupervised model finds difficult: ${qShare("hybrid", 0)}% of its labels are cargo ships and ${qShare("hybrid", 4)}% tankers, ` +
    `while only ${qShare("hybrid", 1)}% are carriers, which the model already recognises with 94% accuracy. This is the intended behaviour of uncertainty-based selection, and it explains why the largest per-class gains with labels occur for cargo (+${(AN.per_class.active_hybrid_100lbl[0] * 100 - AN.per_class.uda_full[0] * 100).toFixed(1)} points) and tanker (+${(AN.per_class.active_hybrid_100lbl[4] * 100 - AN.per_class.uda_full[4] * 100).toFixed(1)} points).`),
  ...FIG("fig_queries.png", "Class distribution of the 100 labels requested by random and hybrid selection (mean of 3 seeds), compared with the true class shares of the pool.", 3.0),

  H2("Effect of Taxonomy Alignment (RQ4)"),
  P(`Table X compares the original renderer (v1) with the aligned renderer (gos). Alignment raises zero-label accuracy from ${pm(V1, "uda_full")}% to ${pm(GOS, "uda_full")}% and makes training far more reliable: with v1, self-training on mislabelled carrier evidence led to very different outcomes per seed (${row(V1, "uda_full").per_seed.join(", ")}%), a standard deviation of ${row(V1, "uda_full").acc_std.toFixed(1)} points. ` +
    "The effect is concentrated in the carrier class, whose accuracy after unsupervised adaptation rises from 41.0% to 94.0%. With v1, the unsupervised model did not beat the real-labels-only baseline; with gos, it does. " +
    `Even with 100 active labels, the v1 pipeline remains ${dd("active_hybrid_100lbl", "active_hybrid_100lbl", GOS, V1)} points behind, and hybrid selection no longer outperforms random selection. Labels cannot fully repair a source domain whose class definitions contradict the target, which is consistent with the λ^{∗} term of Eq. (1).`),
  ...TAB("Original (v1) vs. aligned (gos) synthetic taxonomy",
    ["Method", "Labels", "v1 acc. (%)", "gos acc. (%)"],
    [["Synthetic only", "0", pm(V1, "source_only"), pm(GOS, "source_only")],
     ["+ AdaBN", "0", pm(V1, "source_only+adabn"), pm(GOS, "source_only+adabn")],
     ["+ DR + FDA", "0", pm(V1, "dr_fda+adabn"), pm(GOS, "dr_fda+adabn")],
     ["+ CDAN + CORAL", "0", pm(V1, "dr_fda_align+adabn"), pm(GOS, "dr_fda_align+adabn")],
     ["UDA (S3)", "0", pm(V1, "uda_full"), `**${pm(GOS, "uda_full")}**`],
     ["Ours, random AL", "100", pm(V1, "active_random_100lbl"), pm(GOS, "active_random_100lbl")],
     ["Ours, hybrid AL", "100", pm(V1, "active_hybrid_100lbl"), `**${pm(GOS, "active_hybrid_100lbl")}**`],
     ["Carrier class, synthetic only", "0", "3.8", "40.8"],
     ["Carrier class, UDA", "0", "41.0", "94.0"]],
    [2100, 640, 1150, 1150],
    "Carrier-class rows give the per-class accuracy averaged over 3 seeds."),

  H2("Explainability with Grad-CAM"),
  P("Fig. 7 shows Grad-CAM [@gradcam] heatmaps of the last convolutional stage for one real test image per class. The synthetic-only model often attends to sky, background structures or image borders, for example in the military example, where attention lies on the crane at the image edge, and in the tanker example, where it lies on the sky. " +
    "After feature alignment and self-training, attention moves onto the hull and superstructure. To quantify this, we measure the *central energy*, the fraction of heatmap mass inside the central 60% × 60% window (0.36 for a uniform map), over the whole test set. " +
    "It increases from 0.423 (synthetic only) to 0.473 (CDAN + CORAL) and 0.501 (self-training), and is higher for correctly classified images (0.509) than for errors (0.484). " +
    "Inspecting such maps for the v1 model is what revealed the carrier mismatch described above: the v1 model classified only 4% of real carriers correctly, assigning most of them to military (36%), cargo (31%) and tanker (22%). Inspecting these images and their heatmaps showed that the real carrier class consists of tall, slab-sided vehicle carriers, none of which resembled the aircraft carriers the renderer had drawn."),
  WFIG("fig_gradcam.png", "Grad-CAM heatmaps (red = high importance) on real test images, seed 0. Labels below each map give the prediction (green = correct, red = wrong). Columns 2-3 are evaluated after AdaBN.", 4.6),
  P("Fig. 8 visualises the bottleneck features of synthetic and real test images with t-SNE [@tsne]. With synthetic training only, real images of different classes are mixed inside the synthetic clusters. " +
    "After alignment and self-training, the real images form compact class-specific clusters, each located next to the synthetic cluster of the same class. The classes are separated, which is what matters for classification, even though the two domains are not perfectly superimposed."),
  WFIG("fig_tsne.png", "t-SNE of bottleneck features for 400 synthetic (o) and 400 real (x) test images per panel, coloured by true class (seed 0).", 7.0),

  H2("Error Analysis, Calibration and Cost"),
  P(`Per-class accuracy with 100 labels is highest for carrier, cruise and military (90-92%) and lowest for cargo (${PC("active_hybrid_100lbl")[0]}%) and tanker (${PC("active_hybrid_100lbl")[4]}%). The confusion matrices (Fig. 3) show that most remaining errors are cargo-tanker confusions: both are large merchant hulls with an aft superstructure, ` +
    "and they differ mainly in deck equipment (containers versus pipe racks) that is small at 112 × 112 pixels and often invisible when a cargo ship sails empty. Even the oracle confuses 17% of tankers with cargo ships. Higher input resolution and finer synthetic deck detail are the most promising remedies."),
  P(`The adapted models are over-confident. Their ECE (0.15-0.21) is higher than that of the supervised baselines (0.03-0.07), and the reliability diagram (Fig. 9) lies below the diagonal: the unsupervised model has a mean confidence of ${(REL.uda_full.mean_conf * 100).toFixed(0)}% but an accuracy of ${(REL.uda_full.acc * 100).toFixed(0)}%. ` +
    "This is a known side effect of training on hard pseudo-labels, which sharpens predictions. Post-hoc temperature scaling [@guo] fitted on the few labelled real images is a simple remedy when calibrated scores are needed, for example to decide when to defer to a human operator."),
  ...FIG("fig_reliability.png", "Reliability diagram on the real test set (seed 0). Points below the dotted diagonal indicate over-confidence.", 2.9),
  P(`Adaptation did not harm performance on the source domain: every adapted model still classifies ${(AN.sim_acc.uda_full * 100).toFixed(0)}% of the synthetic test images correctly. ` +
    `In contrast, the oracle trained only on real images reaches only ${(AN.sim_acc.target_oracle * 100).toFixed(1)}% on synthetic images, which confirms that the domain gap is substantial in both directions.`),
  P(`Table XI lists the training time of each stage on seed 0. The unsupervised stages S0-S3 take about ${Math.round((T.source_only + T.dr_fda + T.dr_fda_align + T.uda_full) / 60)} minutes in total and each active-learning round about ${Math.round(T.active_hybrid_r1 / 60 * 10) / 10} minutes, so a human annotator would wait only a few minutes between labelling rounds.`),
  ...TAB("Training time per stage (mean of 3 seeds, RTX 3050 4 GB)",
    ["Stage", "Steps", "Time (s)"],
    [["S0 synthetic only", "1500", Math.round(T.source_only)], ["S1 DR + FDA", "2000", Math.round(T.dr_fda)], ["S2 CDAN + CORAL", "1500", Math.round(T.dr_fda_align)],
     ["S3 self-training", "2500", Math.round(T.uda_full)], ["S4 one active round", "800", Math.round((T.active_hybrid_r1 + T.active_hybrid_r2 + T.active_hybrid_r3 + T.active_hybrid_r4) / 4)],
     ["Oracle baseline", "3000", Math.round(T.target_oracle)]],
    [2600, 1100, 1340], "Times include data loading; two seeds shared the GPU with another job, so they are upper bounds."),

  H1("Discussion and Limitations"),
  H2("Practical Guidelines"),
  P("The results suggest a simple recipe for practitioners who need a vessel classifier for a new sensor or region but have few labels:"),
  bullet("Verify that every synthetic class means the same as the real class with the same name, for example by inspecting Grad-CAM maps and misclassified real images of a first model. In our study this step was worth more than any single adaptation technique."),
  bullet("Always apply AdaBN; it is free and recovered about 10 points."),
  bullet("Use feature alignment followed by mean-teacher self-training before asking for any labels. This alone exceeded training on 100 real labels."),
  bullet("Spend the first labels on the classes the adapted model finds uncertain. Even 25 labels gave a clear improvement."),
  bullet("Calibrate the final model if its confidence scores will be used for decisions."),
  H2("Limitations and Threats to Validity"),
  P("This study has limitations. It uses one real dataset with five coarse classes and low-resolution inputs; naval applications often require finer categories, for example frigate versus destroyer, and other modalities such as infrared or synthetic aperture radar. " +
    "The renderer is simple compared with game engines, so more realistic simulators may reduce the gap further, although they cost more to build. Annotation was simulated by an oracle; real annotators make mistakes and need more time for uncertain images, which active learning tends to select. " +
    "Three seeds give limited statistical power, particularly for the comparison of query strategies, and the leave-one-out and threshold studies use a single seed. Finally, the hyper-parameters were fixed in advance rather than tuned, so the reported numbers are not an upper bound on what the pipeline can achieve."),
  H2("Ethical Considerations"),
  P("Vessel recognition has civilian uses, such as maritime safety, search and rescue and environmental monitoring, and military uses. The methods here classify ship types from public photographs and do not identify individuals. " +
    "Reducing labelling cost can make such systems easier to deploy, so deployments should keep a human in the loop, especially given the over-confidence reported above."),

  H1("Conclusion"),
  P(`We presented a label-efficient sim-to-real pipeline for maritime vessel classification that combines domain randomisation, Fourier domain adaptation, conditional adversarial and correlation alignment, mean-teacher self-training and hybrid active learning. ` +
    `Without any real labels it reaches ${mean(GOS, "uda_full")}% accuracy on real photographs, more than a network trained on 100 labelled real images. With 100 actively selected labels it reaches ${mean(GOS, "active_hybrid_100lbl")}%, compared with ${mean(GOS, "target_oracle")}% using all 4,689 labels. ` +
    "Aligning the semantics of synthetic classes with the target taxonomy, a problem revealed by Grad-CAM, was the most important design decision. Future work will address finer naval categories, higher resolutions, object detection, infrared and radar imagery, and calibration-aware self-training. " +
    "The code, configuration files and scripts to reproduce every number in this paper are publicly available."),
];

// ---------------------------------------------------------------- data-dependent paragraphs
function componentsText() {
  const items = [["no_fda", "FDA"], ["no_dr", "domain randomisation"], ["no_align", "CDAN + CORAL alignment"], ["no_distalign", "distribution alignment"]]
    .map(([k, n]) => [n, compDelta(k)]).filter(([, d]) => d !== null);
  if (!items.length) return "Results of this experiment are pending.";
  const worst = items.reduce((a, b) => (b[1] < a[1] ? b : a));
  const harmful = items.filter(([, d]) => d < -0.5).map(([n, d]) => `${n} (${sgn(d)} points)`);
  const neutral = items.filter(([, d]) => d >= -0.5).map(([n, d]) => `${n} (${sgn(d)})`);
  let s = `Removing ${worst[0]} causes the largest drop (${sgn(worst[1])} points), so it is the most important single component of the unsupervised pipeline. `;
  if (harmful.length > 1) s += `Removing ${harmful.join(", ")} also lowers accuracy. `;
  if (neutral.length) s += `Removing ${neutral.join(" or ")} changes accuracy by less than half a point${neutral.some((x) => x.includes("+")) ? " or slightly improves it" : ""}, so these components are not essential on this dataset; with a single seed, differences of about one point are within the seed-to-seed variation. `;
  return s + "The components overlap in function, for example DR and FDA both change image appearance, so removing one is partly compensated by the others.";
}
function thresholdText() {
  const ts = ["0.7", "0.8", "0.9", "0.95"].filter((t) => TH[t]);
  if (ts.length < 2) return "Results of this experiment are pending.";
  const best = ts.reduce((a, b) => (TH[b].acc > TH[a].acc ? b : a));
  const lo = Math.min(...ts.map((t) => TH[t].acc)), hi = Math.max(...ts.map((t) => TH[t].acc));
  return `Accuracy varies between ${lo.toFixed(1)}% and ${hi.toFixed(1)}% over the tested range, with the best value at τ = ${best}. ` +
    (hi - lo < 2.5 ? "The method is therefore not sensitive to this choice, and the default τ = 0.9 is a safe setting." :
      "The threshold therefore matters, and a held-out labelled set, even a small one, is useful to choose it.");
}
function strategiesText() {
  const s100 = ["random", "entropy", "kcenter", "hybrid"].map((s) => [s, stMean(s, "100")]).filter(([, v]) => v !== null);
  if (s100.length < 3) return "Results of this experiment are pending.";
  const best = s100.reduce((a, b) => (b[1] > a[1] ? b : a));
  const name = { random: "random", entropy: "entropy", kcenter: "k-center", hybrid: "hybrid" };
  const ent = stMean("entropy", "100"), kc = stMean("kcenter", "100"), hy = stMean("hybrid", "100"), rnd = stMean("random", "100");
  let s = `At 100 labels, ${name[best[0]]} selection performs best (${best[1].toFixed(1)}%). `;
  if (ent !== null && kc !== null) {
    s += `Entropy sampling reaches ${ent.toFixed(1)}% and k-center ${kc.toFixed(1)}%, compared with ${rnd.toFixed(1)}% for random selection. `;
    s += hy >= Math.max(ent, kc) ? "Combining uncertainty and diversity is better than either criterion alone. " :
      "Combining both criteria does not beat the best single criterion on this dataset. ";
  }
  return s + "All differences between strategies are small compared with the gain from adaptation itself, and with three seeds they are not statistically significant; selection strategy is a second-order effect once the unsupervised model is strong.";
}

const refsBlock = () => [
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("References")] }),
  ...ORDER.map((k, i) => new Paragraph({
    alignment: AlignmentType.JUSTIFIED, indent: { left: 400, hanging: 400 }, spacing: { after: 40 },
    tabStops: [{ type: TabStopType.LEFT, position: 400 }],
    children: [new TextRun({ text: `[${i + 1}]\t`, size: 16 }), ...runs(REF[k], { size: 16 })],
  })),
];


// ---------------------------------------------------------------- assemble sections (wide figures get a 1-column section)
const page = { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1440, left: 900, right: 900 } };
const footer = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, indent: { firstLine: 0 },
  children: [new TextRun({ children: [PageNumber.CURRENT], size: 16 })] })] });
const two = (children, first = false) => ({ properties: { page, type: first ? SectionType.CONTINUOUS : SectionType.CONTINUOUS,
  column: { count: 2, space: GAP, equalWidth: true } }, footers: { default: footer }, children });
const one = (children) => ({ properties: { page, type: SectionType.CONTINUOUS, column: { count: 1 } }, footers: { default: footer }, children });

const sections = [{ properties: { page }, footers: { default: footer }, children: title }];
let cur = [...abstract];
for (const el of [...body, ...refsBlock()]) {
  if (el && el[WIDE]) {
    sections.push(two(cur));
    sections.push(one(el[WIDE]));
    cur = [];
  } else cur.push(el);
}
sections.push(two(cur));

const doc = new Document({
  creator: "MaritimeSim2Real",
  title: "Label-Efficient Sim-to-Real Transfer for Maritime Vessel Classification",
  styles: {
    default: { document: { run: { font: FONT, size: 20 },
      paragraph: { alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 202 }, spacing: { before: 0, after: 0, line: 240 } } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 20, smallCaps: true, bold: false, color: "000000" },
        paragraph: { alignment: AlignmentType.CENTER, indent: { firstLine: 0 }, spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 20, italics: true, bold: false, color: "000000" },
        paragraph: { alignment: AlignmentType.LEFT, indent: { firstLine: 0 }, spacing: { before: 120, after: 60 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 288, hanging: 200 } } } }] },
    { reference: "rq", levels: [{ level: 0, format: LevelFormat.NONE, text: "", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 288, hanging: 0 } } } }] },
  ] },
  sections,
});

Packer.toBuffer(doc).then((buf) => {
  const out = process.env.PAPER_OUT || path.join(HERE, "MaritimeSim2Real_IEEE_paper.docx");
  fs.writeFileSync(out, buf);
  console.log("saved", out, "| references:", ORDER.length, "| figures:", figN, "| tables:", tabN);
});
