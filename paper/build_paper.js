// Builds the IEEE-conference-format paper (Word .docx) from the experiment results.
//   cd paper && npm install docx && node build_paper.js
// Numbers are read from results_gos.json / results_v1.json (copies of runs/*_multiseed/multiseed.json).
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType, WidthType,
  BorderStyle, SectionType, TabStopType, LevelFormat, HeadingLevel, VerticalAlign,
} = require("docx");

const HERE = __dirname;
const load = (f) => JSON.parse(fs.readFileSync(path.join(HERE, f), "utf8"));
const GOS = load("results_gos.json");
const V1 = load("results_v1.json");
const row = (R, k) => R.rows.find((r) => r.method === k);
const pm = (R, k, m = "acc") => `${row(R, k)[m + "_mean"].toFixed(1)} ± ${row(R, k)[m + "_std"].toFixed(1)}`;
const mean = (R, k, m = "acc") => row(R, k)[m + "_mean"].toFixed(1);
const comp = (R, better, base) => R.comparisons.find((c) => c.better === better && c.baseline === base);

// ---------------------------------------------------------------- page geometry (US Letter, IEEE conference)
const COL = 5040; // 3.5 in column width (DXA)
const GAP = 360;  // 0.25 in column gap
const FONT = "Times New Roman";

// ---------------------------------------------------------------- inline markup: *italic* **bold** _{sub} ^{sup}
function runs(text, base = {}) {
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
const ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"];
const H1 = (t) => { subN = 0; return new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(`${ROMAN[secN++]}. ${t}`)] }); };
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(`${String.fromCharCode(65 + subN++)}. ${t}`)] });
const bullet = (text) => new Paragraph({ children: runs(text), numbering: { reference: "contrib", level: 0 }, indent: { left: 288, hanging: 288 } });

// equation: centred body, right-aligned number
function EQ(text, n) {
  return new Paragraph({
    indent: { firstLine: 0 }, spacing: { before: 60, after: 60 },
    tabStops: [{ type: TabStopType.CENTER, position: COL / 2 }, { type: TabStopType.RIGHT, position: COL }],
    children: [new TextRun("\t"), ...runs(text), new TextRun(`\t(${n})`)],
  });
}

// figures: column width, height from the PNG header
let figN = 0;
function FIG(file, caption, widthIn = 3.45) {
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

// tables: IEEE style (caption above, horizontal rules only)
let tabN = 0;
const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const LINE = { style: BorderStyle.SINGLE, size: 6, color: "000000" };
function TAB(title, header, body, widths, note) {
  tabN++;
  const cell = (t, i, isHead, isLast) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    margins: { top: 20, bottom: 20, left: 60, right: 60 },
    verticalAlign: VerticalAlign.CENTER,
    borders: { top: isHead ? LINE : NONE, bottom: isHead || isLast ? LINE : NONE, left: NONE, right: NONE },
    children: [new Paragraph({ alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, indent: { firstLine: 0 },
      children: runs(String(t), { size: 16, bold: isHead }) })],
  });
  const rows = [new TableRow({ tableHeader: true, children: header.map((t, i) => cell(t, i, true, false)) })];
  body.forEach((r, j) => rows.push(new TableRow({ children: r.map((t, i) => cell(t, i, false, j === body.length - 1)) })));
  const out = [
    new Paragraph({ alignment: AlignmentType.CENTER, indent: { firstLine: 0 }, keepNext: true, spacing: { before: 160 },
      children: [new TextRun({ text: `TABLE ${ROMAN[tabN - 1]}`, size: 16, smallCaps: true })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, indent: { firstLine: 0 }, keepNext: true, spacing: { after: 60 },
      children: [new TextRun({ text: title, size: 16, smallCaps: true })] }),
    new Table({ width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: widths, rows,
      borders: { top: NONE, bottom: NONE, left: NONE, right: NONE, insideHorizontal: NONE, insideVertical: NONE } }),
  ];
  out.push(new Paragraph({ indent: { firstLine: 0 }, spacing: { before: 40, after: 160 },
    children: note ? runs(note, { size: 14 }) : [] }));
  return out;
}

// ---------------------------------------------------------------- numbers used in the text
const C_uda_src = comp(GOS, "uda_full", "source_only");
const C_uda_few = comp(GOS, "uda_full", "target_fewshot_100lbl");
const C_hyb_few = comp(GOS, "active_hybrid_100lbl", "target_fewshot_100lbl");
const C_hyb_ft = comp(GOS, "active_hybrid_100lbl", "source_finetune_100lbl");
const r1 = (R, k) => Number(mean(R, k));
const dd = (a, b, Ra = GOS, Rb = GOS) => (r1(Ra, a) - r1(Rb, b)).toFixed(1);
const tax_gain = dd("uda_full", "uda_full", GOS, V1);
const fmtp = (p) => (p < 0.001 ? "< 0.001" : p.toFixed(3));

// ---------------------------------------------------------------- content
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
      "All results are averaged over three seeds, and the complete pipeline runs on a 4 GB laptop GPU.", bold: true, size: 18 }),
  ] }),
  new Paragraph({ alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 0 }, spacing: { after: 120 }, children: [
    new TextRun({ text: "Index Terms", bold: true, italics: true, size: 18 }),
    new TextRun({ text: "—sim-to-real transfer, synthetic data, unsupervised domain adaptation, self-training, active learning, maritime vessel classification, explainability.", bold: true, size: 18 }),
  ] }),
];

const body = [
  H1("Introduction"),
  P("Automatic recognition of vessels in electro-optical imagery supports maritime surveillance, port management, search and rescue, and naval situational awareness [14], [15]. " +
    "Convolutional neural networks achieve high accuracy on this task when trained on thousands of labelled photographs, but such labels are expensive: images must be collected in many sea states, " +
    "lighting conditions and viewpoints, and correct vessel categories often require expert knowledge. For naval platforms, data may also be restricted or simply unavailable."),
  P("Synthetic data offers an attractive alternative because a renderer produces unlimited images with perfect labels at no annotation cost. However, a model trained only on rendered images " +
    "usually performs poorly on real photographs because of the *domain gap*: differences in texture, colour, illumination, clutter and sensor effects between simulation and reality [1], [2]. " +
    "This paper investigates computational methods that close this gap while minimising the number of manually labelled real images."),
  P("We combine complementary techniques into a single staged pipeline and measure the contribution of each stage on real photographs. The main contributions are:"),
  bullet("A modular sim-to-real pipeline for vessel classification that chains image-level adaptation, feature-level alignment, mean-teacher self-training and active learning, evaluated as a progressive ablation."),
  bullet(`An empirical study on real photographs over three seeds with paired statistics, showing that the unsupervised pipeline (0 real labels) already exceeds a model trained on 100 real labels, and that 100 actively chosen labels improve accuracy by ${dd("active_hybrid_100lbl", "source_finetune_100lbl")} points over standard fine-tuning.`),
  bullet("The finding, obtained through Grad-CAM explainability, that the *semantics* of synthetic classes matter as much as their appearance: aligning the renderer with the target dataset's class definitions produced the largest single gain and greatly reduced variance."),
  bullet("An open-source implementation that runs end to end in about 30 minutes per seed on a single 4 GB laptop GPU."),

  H1("Related Work"),
  H2("Synthetic Data and Domain Randomisation"),
  P("Domain randomisation trains on renders whose appearance is randomised so strongly that the real world appears as just another variation [1]. Tremblay *et al.* [2] showed that randomised synthetic data can train object detectors for real images. We apply image-space randomisation to procedural ship renders."),
  H2("Unsupervised Domain Adaptation"),
  P("Unsupervised domain adaptation (UDA) uses unlabelled target images. DANN [3] learns domain-invariant features through a gradient reversal layer, and CDAN [4] conditions the domain discriminator on classifier predictions. " +
    "Statistical approaches match feature moments, either with maximum mean discrepancy [6] or second-order statistics (Deep CORAL) [5]. AdaBN [7] re-estimates batch-normalisation statistics on target data, " +
    "and Fourier domain adaptation (FDA) [8] transfers the low-frequency amplitude spectrum of target images to source images."),
  H2("Self-Training"),
  P("Self-training labels target images with the model's own confident predictions. The mean teacher [9] produces more stable targets with an exponential moving average of the weights, and FixMatch [10] trains a strongly augmented view on pseudo-labels from a weakly augmented one. " +
    "Distribution alignment [18] counteracts the collapse of pseudo-labels onto a few classes."),
  H2("Active Learning"),
  P("Active learning chooses which samples to annotate. Uncertainty sampling selects samples with high predictive entropy, while the core-set approach [11] selects samples that cover the feature space. " +
    "CLUE [12] combines both for active domain adaptation. Our hybrid strategy follows the same principle with a simple entropy pre-filter followed by k-center selection."),
  H2("Maritime Vessel Recognition and Explainability"),
  P("Public maritime datasets include MARVEL [15], the Singapore Maritime Dataset [14] and Game of Ships [19]. Few works study sim-to-real transfer for this domain. Grad-CAM [13] highlights the image regions that drive a CNN's decision; we use it both qualitatively and with a simple quantitative statistic."),

  H1("Method"),
  H2("Problem Setup"),
  P("We are given a labelled synthetic source set *D*_{s} = {(*x*_{i}^{s}, *y*_{i}^{s})}, an unlabelled pool of real images *D*_{t} = {*x*_{j}^{t}}, and an annotation budget of *B* real labels. " +
    "The goal is to maximise classification accuracy on a held-out real test set over *K* = 5 classes. The network consists of a backbone and bottleneck *G* that produce a feature *f* = *G*(*x*), and a linear classifier *C* with prediction *p* = softmax(*C*(*f*)). An overview is given in Fig. 1."),
  ...FIG("fig_pipeline.png", "Overview of the proposed pipeline. Stages S1-S3 use only unlabelled real images; stage S4 requests a small number of human labels chosen by active learning."),
  H2("Procedural Renderer and Taxonomy Alignment"),
  P("A procedural renderer draws 128 × 128 scenes with randomised sky gradient, horizon height, sea texture, wave state, wake and vessel geometry. Each class has its own parametric drawer: " +
    "*cargo* ships carry container stacks, *cruise* ships have multiple white decks with rows of windows, *tankers* have a long low hull with deck piping and an aft superstructure, and *military* vessels have grey hulls, sloped superstructures and armament."),
  P("Our first renderer (denoted *v1*) drew aircraft carriers for the *carrier* class. Grad-CAM analysis (Section V-D) revealed that in the target dataset the *carrier* class denotes vehicle carriers (pure car and truck carriers), whereas aircraft carriers are labelled *military*. " +
    "The aligned renderer (*gos*) therefore draws a tall, slab-sided vehicle-carrier hull with a forward bridge and stern ramp for *carrier*, and draws an aircraft carrier for 35% of *military* samples. Fig. 2 compares both renderers with real images."),
  ...FIG("fig_samples.png", "One example per class. Top: original synthetic renderer (v1). Middle: taxonomy-aligned renderer (gos). Bottom: real Game of Ships photographs. Note the carrier column: the real class contains vehicle carriers, not aircraft carriers."),
  H2("Image-Level Adaptation"),
  P("*Domain randomisation* (DR) applies random colour casts, colour jitter, haze, gamma changes, blur, simulated low resolution and sensor noise to each synthetic batch. " +
    "*Fourier domain adaptation* [8] replaces the low-frequency amplitude spectrum of a source image with that of a random real image while keeping the source phase:"),
  EQ("*x*^{s→t} = *F*^{−1}([*M*_{β} ∘ *A*(*x*^{t}) + (1 − *M*_{β}) ∘ *A*(*x*^{s}), *P*(*x*^{s})]),", 1),
  P0("where *A* and *P* are the amplitude and phase of the Fourier transform *F*, and *M*_{β} is a centred square mask covering a fraction β = 0.03 of the spectrum."),
  H2("Feature-Level Alignment"),
  P("A domain discriminator *D* receives the outer product *f* ⊗ *p* (CDAN [4]) through a gradient reversal layer, so that the feature extractor learns features from which the domain cannot be predicted:"),
  EQ("*L*_{adv} = −E_{s}[log *D*(*f* ⊗ *p*)] − E_{t}[log(1 − *D*(*f* ⊗ *p*))].", 2),
  P0("In addition, the CORAL loss [5] aligns the feature covariances *C*_{s} and *C*_{t} of the two domains:"),
  EQ("*L*_{coral} = ‖*C*_{s} − *C*_{t}‖_{F}^{2} / (4*d*^{2}).", 3),
  H2("Mean-Teacher Self-Training"),
  P("A teacher network with weights θ′ = αθ′ + (1 − α)θ (α = 0.995) predicts on a weakly augmented real image. After distribution alignment, predictions with confidence above τ = 0.9 become pseudo-labels *ŷ* for a strongly augmented view of the same image:"),
  EQ("*L*_{st} = E_{t}[1(max *q* ≥ τ) · CE(*p*(*x*_{strong}^{t}), *ŷ*)].", 4),
  P0("The teacher keeps its own batch-normalisation statistics computed on real images, which acts as a built-in form of AdaBN [7]."),
  H2("Active Learning"),
  P("In each round, the hybrid strategy first keeps the 10*b* pool images with the highest predictive entropy, where *b* is the per-round budget, and then applies k-center greedy selection [11] in feature space, measured against the images already labelled. " +
    "This picks samples that are both uncertain and diverse. The selected images are sent to an annotator (a human, through a CSV round trip, or a simulated oracle) and added to the labelled set with a cross-entropy loss *L*_{lab}."),
  H2("Training Objective and Stages"),
  P("The overall loss is"),
  EQ("*L* = *L*_{src} + λ_{adv}*L*_{adv} + λ_{coral}*L*_{coral} + λ_{st}*L*_{st} + λ_{lab}*L*_{lab},", 5),
  P0("where *L*_{src} is the cross-entropy on synthetic images. Terms are enabled progressively, as listed in Table I. Each stage starts from the previous stage's checkpoint. Stages without a teacher are evaluated after AdaBN on the real pool."),
  ...TAB("Training stages and active loss terms",
    ["Stage", "Added component", "Losses", "Steps"],
    [["S0", "Synthetic only", "*L*_{src}", "1500"],
     ["S1", "DR + FDA", "*L*_{src}", "2000"],
     ["S2", "CDAN + CORAL", "+ *L*_{adv}, *L*_{coral}", "1500"],
     ["S3", "Mean-teacher self-training", "+ *L*_{st}", "2500"],
     ["S4", "Active learning, 4 × 25 labels", "+ *L*_{lab}", "4 × 800"]],
    [700, 2140, 1400, 800]),

  H1("Experimental Setup"),
  H2("Datasets"),
  P("*Target (real).* We use the Game of Ships dataset [19], which contains 6,252 labelled photographs in five classes: cargo, military, carrier, cruise and tanker. A stratified split assigns 75% of the images to an unlabelled pool (4,689 images, labels hidden from all adaptation stages) and 25% to the test set " +
    "(1,563 images: 530 cargo, 229 carrier, 208 cruise, 292 military, 304 tanker). The test set is used only for evaluation."),
  P("*Source (synthetic).* The renderer produces 500 training and 100 test images per class (2,500 and 500 in total) for each taxonomy."),
  H2("Implementation Details"),
  P("The backbone is an ImageNet-pretrained ResNet-18 [16] followed by a 256-dimensional bottleneck with dropout 0.3. Images are resized to 112 × 112. We use AdamW [20] with learning rate 3 × 10^{−4} for the head (2 × 10^{−4} for stages S2-S3, 1 × 10^{−4} for S4), a backbone learning-rate multiplier of 0.1, linear warm-up and cosine decay, and batch size 32 per domain. " +
    "Loss weights are λ_{adv} = 0.3 in S2 and 0.1 afterwards, and λ_{coral} = λ_{st} = λ_{lab} = 1. Active learning runs 4 rounds of 25 labels (25, 50, 75 and 100 labels in total). Labels are supplied by a simulated oracle that reveals the hidden pool label, as is standard in active-learning studies. " +
    "Every experiment runs on a single NVIDIA RTX 3050 laptop GPU with 4 GB of memory and takes about 30 minutes per seed, including all baselines."),
  H2("Baselines and Metrics"),
  P("We compare against (i) *real labels only*: the ImageNet-pretrained network trained only on 100 random labelled real images; (ii) *fine-tuning*: the synthetic-only model fine-tuned on the same 100 random real labels, the classic transfer-learning recipe; " +
    "(iii) *random active learning*: our pipeline with random instead of hybrid selection; and (iv) an *oracle* upper bound trained on all 4,689 labelled pool images. " +
    "We report accuracy, macro-F1 and expected calibration error (ECE, 15 bins) [17]. All experiments are repeated with seeds 0, 1 and 2. We report the mean ± sample standard deviation and use paired t-tests across seeds."),

  H1("Results"),
  H2("Main Results and Ablation"),
  P(`Table II lists all results with the aligned renderer. Training on synthetic images alone gives ${pm(GOS, "source_only")}% accuracy. Each stage adds accuracy: AdaBN ${mean(GOS, "source_only+adabn")}%, DR + FDA ${mean(GOS, "dr_fda+adabn")}%, CDAN + CORAL ${mean(GOS, "dr_fda_align+adabn")}%, and mean-teacher self-training ${mean(GOS, "uda_full")}%. ` +
    `In total, unsupervised adaptation adds ${dd("uda_full", "source_only")} points without any real labels (3/3 seeds, *p* = ${fmtp(C_uda_src.p)}). Self-training and feature alignment contribute the largest gains (+${dd("uda_full", "dr_fda_align+adabn")} and +${dd("dr_fda_align+adabn", "dr_fda+adabn")} points). The fully unsupervised model is also very stable across seeds (standard deviation ${row(GOS, "uda_full").acc_std.toFixed(1)} points).`),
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

  H2("Label Efficiency"),
  P(`Fig. 3 plots accuracy against the number of labelled real images. Without labels, our pipeline already outperforms the real-labels-only baseline trained on 100 images (+${dd("uda_full", "target_fewshot_100lbl")} points, 3/3 seeds, *p* = ${fmtp(C_uda_few.p)}). ` +
    `With 100 hybrid-selected labels, accuracy reaches ${pm(GOS, "active_hybrid_100lbl")}%, which beats the real-labels-only baseline by ${dd("active_hybrid_100lbl", "target_fewshot_100lbl")} points (*p* = ${fmtp(C_hyb_few.p)}) and fine-tuning by ${dd("active_hybrid_100lbl", "source_finetune_100lbl")} points (*p* = ${fmtp(C_hyb_ft.p)}), each in all three seeds. ` +
    `With only 2.1% of the pool labelled, the model closes ${((row(GOS, "active_hybrid_100lbl").acc_mean - row(GOS, "source_only").acc_mean) / (row(GOS, "target_oracle").acc_mean - row(GOS, "source_only").acc_mean) * 100).toFixed(0)}% of the gap between synthetic-only training and full supervision.`),
  ...FIG("fig_label_efficiency.png", "Real-test accuracy against the number of manually labelled real images (mean ± std over 3 seeds; shaded bands show the std). Markers at 100 labels are the conventional baselines."),
  P("Hybrid selection is ahead of random selection at every budget (+" + [25, 50, 75, 100].map((n) => dd(`active_hybrid_${n}lbl`, `active_random_${n}lbl`)).join(", +") +
    " points at 25, 50, 75 and 100 labels), but with three seeds the differences are not statistically significant (*p* ≥ " + Math.min(...[25, 50, 75, 100].map((n) => comp(GOS, `active_hybrid_${n}lbl`, `active_random_${n}lbl`).p)).toFixed(2) + "). " +
    "Most of the benefit therefore comes from adaptation itself, and active selection adds a smaller, consistent improvement."),

  H2("Effect of Taxonomy Alignment"),
  P(`Table III compares the original renderer (v1) with the aligned renderer (gos). Alignment raises zero-label accuracy from ${pm(V1, "uda_full")}% to ${pm(GOS, "uda_full")}% and makes training far more reliable: with v1, self-training on mislabelled carrier evidence led to very different outcomes per seed (${row(V1, "uda_full").per_seed.join(", ")}%), a standard deviation of ${row(V1, "uda_full").acc_std.toFixed(1)} points. ` +
    "The effect is concentrated in the carrier class, whose accuracy after unsupervised adaptation rises from 41.0% to 94.0%. With v1, the unsupervised model did not beat the real-labels-only baseline; with gos, it does."),
  ...TAB("Original (v1) vs. aligned (gos) synthetic taxonomy",
    ["Method", "Labels", "v1 acc. (%)", "gos acc. (%)"],
    [["Synthetic only", "0", pm(V1, "source_only"), pm(GOS, "source_only")],
     ["+ AdaBN", "0", pm(V1, "source_only+adabn"), pm(GOS, "source_only+adabn")],
     ["UDA (S3)", "0", pm(V1, "uda_full"), `**${pm(GOS, "uda_full")}**`],
     ["Ours, hybrid AL", "100", pm(V1, "active_hybrid_100lbl"), `**${pm(GOS, "active_hybrid_100lbl")}**`],
     ["Carrier class, synthetic only", "0", "3.8", "40.8"],
     ["Carrier class, UDA", "0", "41.0", "94.0"]],
    [2100, 640, 1150, 1150],
    "Carrier-class rows give the per-class accuracy averaged over 3 seeds."),

  H2("Explainability with Grad-CAM"),
  P("Fig. 4 shows Grad-CAM [13] heatmaps of the last convolutional stage for one real test image per class. The synthetic-only model often attends to sky, background structures or image borders, for example the military example, where attention lies on the crane at the image edge. " +
    "After feature alignment and self-training, attention moves onto the hull and superstructure. To quantify this, we measure the *central energy*, the fraction of heatmap mass inside the central 60% × 60% window (0.36 for a uniform map), over the whole test set. " +
    "It increases from 0.423 (synthetic only) to 0.473 (CDAN + CORAL) and 0.501 (self-training), and is higher for correctly classified images (0.509) than for errors (0.484). Inspecting such maps for the v1 model is what revealed the carrier mismatch described above."),
  ...FIG("fig_gradcam.png", "Grad-CAM heatmaps (red = high importance) on real test images, seed 0. Labels below each map give the prediction (green = correct, red = wrong). Columns 2-3 are evaluated after AdaBN.", 3.4),

  H2("Error Analysis and Calibration"),
  P("Per-class accuracy with 100 labels is highest for carrier, cruise and military (90-92%) and lowest for cargo (64%) and tanker (59%). The confusion matrix shows that most remaining errors are cargo-tanker confusions: both are large merchant hulls with an aft superstructure, " +
    "and they differ mainly in deck equipment that is small at 112 × 112 pixels. The adapted models are also over-confident: their ECE (0.15-0.21) is higher than that of the supervised baselines (0.03-0.07), because pseudo-label training sharpens predictions. " +
    "Post-hoc temperature scaling [17] on the labelled images is a simple remedy when calibrated scores are needed."),

  H1("Discussion and Limitations"),
  P("The results show that a simple procedural renderer, combined with standard adaptation techniques, can replace most manual labelling for coarse vessel classification. The taxonomy experiment shows a practical lesson: before adapting appearance, verify that each synthetic class means the same thing as the real class. " +
    "Explainability tools are an inexpensive way to detect such mismatches."),
  P("This study has limitations. It uses one real dataset with five classes and low-resolution inputs. The renderer is simple compared with game engines, so more realistic simulators may reduce the gap further. Annotation was simulated by an oracle, and three seeds give limited statistical power, " +
    "particularly for the comparison of hybrid and random active learning. Future work includes detection rather than classification, infrared and SAR imagery, finer naval categories, and calibration-aware self-training."),

  H1("Conclusion"),
  P(`We presented a label-efficient sim-to-real pipeline for maritime vessel classification. Without any real labels it reaches ${mean(GOS, "uda_full")}% accuracy on real photographs, more than a network trained on 100 labelled real images, and with 100 actively selected labels it reaches ${mean(GOS, "active_hybrid_100lbl")}%, compared with ${mean(GOS, "target_oracle")}% using all 4,689 labels. ` +
    "Aligning the semantics of synthetic classes with the target taxonomy, a problem revealed by Grad-CAM, was the most important design decision. The code, configuration files and scripts to reproduce every number in this paper are publicly available."),
];

const REFS = [
  'J. Tobin, R. Fong, A. Ray, J. Schneider, W. Zaremba, and P. Abbeel, "Domain randomization for transferring deep neural networks from simulation to the real world," in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2017, pp. 23-30.',
  'J. Tremblay *et al.*, "Training deep networks with synthetic data: Bridging the reality gap by domain randomization," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)*, 2018, pp. 969-977.',
  'Y. Ganin and V. Lempitsky, "Unsupervised domain adaptation by backpropagation," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2015, pp. 1180-1189.',
  'M. Long, Z. Cao, J. Wang, and M. I. Jordan, "Conditional adversarial domain adaptation," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2018, pp. 1640-1650.',
  'B. Sun and K. Saenko, "Deep CORAL: Correlation alignment for deep domain adaptation," in *Proc. Eur. Conf. Comput. Vis. Workshops (ECCVW)*, 2016, pp. 443-450.',
  'M. Long, Y. Cao, J. Wang, and M. I. Jordan, "Learning transferable features with deep adaptation networks," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2015, pp. 97-105.',
  'Y. Li, N. Wang, J. Shi, J. Liu, and X. Hou, "Revisiting batch normalization for practical domain adaptation," arXiv:1603.04779, 2016.',
  'Y. Yang and S. Soatto, "FDA: Fourier domain adaptation for semantic segmentation," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2020, pp. 4085-4095.',
  'A. Tarvainen and H. Valpola, "Mean teachers are better role models: Weight-averaged consistency targets improve semi-supervised deep learning results," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2017, pp. 1195-1204.',
  'K. Sohn *et al.*, "FixMatch: Simplifying semi-supervised learning with consistency and confidence," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2020, pp. 596-608.',
  'O. Sener and S. Savarese, "Active learning for convolutional neural networks: A core-set approach," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2018.',
  'V. Prabhu, A. Chandrasekaran, K. Saenko, and J. Hoffman, "Active domain adaptation via clustering uncertainty-weighted embeddings," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021, pp. 8505-8514.',
  'R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 618-626.',
  'D. K. Prasad, D. Rajan, L. Rachmawati, E. Rajabally, and C. Quek, "Video processing from electro-optical sensors for object detection and tracking in a maritime environment: A survey," *IEEE Trans. Intell. Transp. Syst.*, vol. 18, no. 8, pp. 1993-2016, 2017.',
  'E. Gundogdu, B. Solmaz, V. Yücesoy, and A. Koç, "MARVEL: A large-scale image dataset for maritime vessels," in *Proc. Asian Conf. Comput. Vis. (ACCV)*, 2016, pp. 165-180.',
  'K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770-778.',
  'C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2017, pp. 1321-1330.',
  'D. Berthelot *et al.*, "ReMixMatch: Semi-supervised learning with distribution alignment and augmentation anchoring," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2020.',
  '"Game of Deep Learning: Ship datasets," Kaggle, 2019. [Online]. Available: https://www.kaggle.com/datasets/arpitjain007/game-of-deep-learning-ship-datasets',
  'I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019.',
];
const refs = [
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("References")] }),
  ...REFS.map((r, i) => new Paragraph({
    alignment: AlignmentType.JUSTIFIED, indent: { left: 400, hanging: 400 }, spacing: { after: 40 },
    tabStops: [{ type: TabStopType.LEFT, position: 400 }],
    children: [new TextRun({ text: `[${i + 1}]\t`, size: 16 }), ...runs(r, { size: 16 })],
  })),
];

// ---------------------------------------------------------------- document
const page = { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1440, left: 900, right: 900 } };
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
  numbering: { config: [{ reference: "contrib", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 288, hanging: 288 } } } }] }] },
  sections: [
    { properties: { page }, children: title },
    { properties: { page, type: SectionType.CONTINUOUS, column: { count: 2, space: GAP, equalWidth: true } },
      children: [...abstract, ...body, ...refs] },
  ],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(HERE, "MaritimeSim2Real_IEEE_paper.docx");
  fs.writeFileSync(out, buf);
  console.log("saved", out);
});
