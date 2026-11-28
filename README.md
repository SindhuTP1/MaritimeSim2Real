# MaritimeSim2Real

Computational methods for transferring vessel-recognition models trained on **synthetic maritime
environments** to **real naval imagery**, while keeping the number of manually labelled real images
as small as possible.

The project is a complete, runnable deep-learning pipeline (PyTorch):

1. a procedural **maritime scene renderer** (source domain), with 5 vessel classes;
2. a family of **unsupervised domain adaptation** methods that use *unlabelled* real images;
3. **active learning** that spends a small annotation budget on the most informative real images;
4. a benchmark harness with ablations, label-efficiency baselines, calibration and t-SNE diagnostics.

## Results on real ship photos

Tested on **1,563 real photographs** (Game of Ships dataset) that the model never saw during training.
Mean ± std over 3 training runs.

| Method | Real labels used | Accuracy on real photos |
|---|---:|---:|
| Trained on synthetic pictures only | 0 | 42.2 ± 1.5 % |
| **Our method (domain adaptation + self-training)** | **0** | **67.7 ± 0.4 %** |
| Trained on real photos only | 100 | 62.9 ± 2.3 % |
| Synthetic pre-training + fine-tuning | 100 | 67.2 ± 1.6 % |
| **Our method + active learning** | **100** | **75.8 ± 1.5 %** |
| Trained on all real labels (upper limit) | 4,689 | 90.2 ± 0.4 % |

With only 100 labelled real photos (about 2% of the pool), the model closes 70% of the gap between
synthetic-only training and full supervision. Grad-CAM showed that the synthetic "carrier" class was drawn as an
aircraft carrier while the real class means car carriers; fixing the drawings added about 10 points.

![Accuracy vs labels](paper/figures/fig_label_efficiency.png)

## Dashboard

`streamlit run dashboard.py` (or double-click `run_dashboard.bat`) opens a local web page at http://localhost:8501:

| Tab | What it does |
|---|---|
| Overview | Why the results are real-world, the 4 steps, synthetic vs real ships |
| Results | Accuracy chart, all methods, accuracy per ship type, and the results of your own training runs |
| Real photo test | Real test photos with the model's answers, and a filterable table of all 1,563 predictions |
| Try your own photo | Upload a ship photo, pick any trained model: predicted type, confidence and a Grad-CAM heatmap |
| Explainability | Grad-CAM across training stages and a t-SNE feature plot |
| Data | Dataset status, set up the data from a Kaggle zip or the Kaggle API, synthetic vs real examples per class |
| Train | Start and stop training from the browser, with a live progress bar and per-stage accuracy |
| Label | Human-in-the-loop: label the real photos the model is least sure about, then continue training |

The results tabs work straight after cloning. "Try your own photo" needs a trained model,
because model files are too large for GitHub.

## How to run (simple steps)

```bash
# 1. install
python -m venv .venv
.venv\Scripts\activate                     # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt            # for an NVIDIA GPU, first install the CUDA build of torch from pytorch.org

# 2. check everything works (~5 s)
pytest -q tests

# 3. small demo, no download needed (~2 min)
python scripts/generate_data.py --preset quick
python scripts/run_pipeline.py --config configs/quick.yaml

# 4. real ship photos: download + split + synthetic data in one command
python scripts/download_real_data.py                     # Kaggle API (~/.kaggle/kaggle.json)
#   or: python scripts/download_real_data.py --zip archive.zip    (zip downloaded from kaggle.com)

# 5a. quick real-photo run, works on a CPU (MobileNetV3, small balanced subset)
python scripts/run_pipeline.py --config configs/real_lite.yaml
# 5b. full real-photo run used for the results above (ResNet-18, GPU, ~30-45 min)
python scripts/run_pipeline.py --config configs/real_gameofships.yaml
# 5c. human-in-the-loop: you label the photos (easiest from the dashboard Train + Label tabs)
python scripts/run_pipeline.py --config configs/real_human.yaml

# 6. predict the class of your own ship photos
python scripts/predict.py --config configs/real_gameofships.yaml \
    --checkpoint runs/real_gos/checkpoints/active_hybrid_r4.pt --images D:/my_ship_photos

# 7. open the dashboard (or double-click run_dashboard.bat)
streamlit run dashboard.py
```

Results appear in `runs/<experiment>/summary.md` and `results.png`. If a run stops, run the same command again
and it continues from the last finished stage.

---

## Method

```
 synthetic renders (labelled)          real images (unlabelled pool)        few real labels
          │                                     │                                 ▲
          ▼                                     │                                 │ annotate (human / CSV)
 ┌───────────────────────┐   amplitude spectra  │                                 │
 │ Domain randomisation  │◄─────────────────────┤                     ┌───────────┴───────────┐
 │ + Fourier Domain Adapt│                      │                     │ Active learning query │
 └──────────┬────────────┘                      │                     │ uncertainty×diversity │
            ▼                                   ▼                     └───────────▲───────────┘
 ┌─────────────────────────────────────────────────────────────┐                  │
 │ CNN backbone → bottleneck f → classifier                    │──── teacher ─────┘
 │   L_src  CE on synthetic                                    │
 │   L_adv  CDAN/DANN discriminator through gradient reversal  │
 │   L_coral second-order feature statistics alignment         │
 │   L_st   mean-teacher pseudo-labels on real (FixMatch)      │
 │   L_lab  CE on the few actively-labelled real images        │
 └─────────────────────────────────────────────────────────────┘
```

| Component | File | Purpose | Real labels needed |
|---|---|---|---|
| Procedural renderer | `sim2real/data/synthetic.py` | Unlimited labelled synthetic vessels with randomised geometry, palette, horizon, sea state, wake | 0 |
| Domain randomisation | `sim2real/data/transforms.py` | Colour casts, haze/fog, gamma, blur, low-res, sensor noise on renders, so the net ignores simulator cues | 0 |
| Fourier Domain Adaptation (FDA) | `sim2real/adaptation.py` | Swap low-frequency amplitude spectrum of renders with that of real images (Yang & Soatto 2020) | 0 |
| AdaBN | `sim2real/adaptation.py` | Re-estimate BatchNorm statistics on real images (Li et al. 2016) | 0 |
| DANN / CDAN | `sim2real/models.py` | Adversarial domain-invariant features via gradient reversal; CDAN conditions on predictions | 0 |
| Deep CORAL / MMD | `sim2real/adaptation.py` | Statistical feature alignment | 0 |
| Mean-teacher self-training | `sim2real/adaptation.py`, `trainer.py` | EMA teacher on weak views produces confident pseudo-labels for strongly augmented student views; distribution alignment against class collapse; teacher keeps target-specific BN | 0 |
| Active learning | `sim2real/active.py` | `hybrid` = entropy pre-filter + k-center core-set diversity; also `entropy`, `margin`, `kcenter`, `random` | small budget |
| Human-in-the-loop | `sim2real/active.py` (`CSVAnnotator`) | Writes queries to CSV, resumes once a human fills in labels | - |

### Experimental protocol (`sim2real/pipeline.py`)

A progressive ablation. Each row adds one component and is evaluated on a held-out, labelled **real** test set:

| key | description |
|---|---|
| `source_only` | trained on synthetic renders only |
| `source_only+adabn` | + target BatchNorm statistics |
| `dr_fda+adabn` | domain randomisation + FDA |
| `dr_fda_align+adabn` | + CDAN adversarial + CORAL alignment |
| `uda_full` | + mean-teacher self-training: **zero real labels** |
| `active_<strategy>_<N>lbl` | + N actively queried real labels (several rounds), `hybrid` vs `random` |
| `target_fewshot_<N>lbl` | baseline: train only on N real labels |
| `source_finetune_<N>lbl` | baseline: classic transfer, fine-tune the source model on N random real labels |
| `target_oracle` | upper bound: every real training image labelled |

Metrics: accuracy, macro-F1, expected calibration error (ECE), per-class accuracy, confusion matrix,
synthetic-domain accuracy (to watch for forgetting), and a label-efficiency curve.

---

## Quick start

```bash
pip install -r requirements.txt
pytest -q tests                                          # unit tests (~5 s)

python scripts/generate_data.py --preset quick           # tiny dataset
python scripts/run_pipeline.py --config configs/quick.yaml   # smoke test, ~1-2 min CPU

python scripts/generate_data.py                          # 5 classes: 500 sim/class + real-proxy pool & test
python scripts/run_pipeline.py --config configs/default.yaml
python scripts/visualize_features.py --config configs/default.yaml --run runs/demo_sim2realproxy \
       --stages source_only dr_fda_align uda_full
```

Outputs land in `runs/<experiment>/`: `results.json`, `summary.md`, `results.png` (ablation bar chart and
label-efficiency curve), `tsne.png`, `log.txt` and `checkpoints/*.pt`. Stages are checkpointed, so an
interrupted run resumes where it stopped (`resume: true`).

Override any config value from the CLI:

```bash
python scripts/run_pipeline.py --config configs/default.yaml \
    --set experiment=entropy_s1 seed=1 active.strategy=entropy stages.self_train.threshold=0.9
```

Inference on new images:

```bash
python scripts/predict.py --config configs/default.yaml \
    --checkpoint runs/demo_sim2realproxy/checkpoints/active_hybrid_r3.pt --images path/to/images
```

---

## Real-photo experiments (Game of Ships), multi-seed statistics and explainability

```bash
# 1. real target data (Kaggle "Game of Deep Learning: Ship datasets", folder with train.csv + images/)
python scripts/prepare_gameofships.py --root D:/datasets/gameofships/train --out data/real
# 2. synthetic source whose class semantics match the real labels
#    (Game of Ships: carrier = vehicle carrier; aircraft carriers are labelled military)
python scripts/generate_data.py --out data/synthetic_gos --no-real-proxy --taxonomy gos
# 3. three seeds + aggregation (mean ± std, paired comparisons, plots)
python scripts/run_seeds.py --config configs/real_gameofships.yaml --seeds 0 1 2
python scripts/aggregate_seeds.py --runs runs/real_gos_s0 runs/real_gos_s1 runs/real_gos_s2 --out runs/real_gos_multiseed
# 4. Grad-CAM heatmaps across stages
python scripts/gradcam.py --config configs/real_gameofships.yaml --run runs/real_gos_s0
```

### Research paper (IEEE format, Word)

`paper/MaritimeSim2Real_IEEE_paper.docx` is generated from the experiment results:

```bash
python scripts/aggregate_seeds.py --runs runs/real_gameofships runs/real_gameofships_s1 runs/real_gameofships_s2 --out runs/real_v1_multiseed
copy runs\real_gos_multiseed\multiseed.json paper\results_gos.json
copy runs\real_v1_multiseed\multiseed.json  paper\results_v1.json
python scripts/paper_figures.py --out paper/figures
cd paper && npm install && node build_paper.js
```

`configs/real_gameofships_v1.yaml` reproduces the original, *misaligned* taxonomy (synthetic "carrier" drawn
as an aircraft carrier) as an ablation. Grad-CAM inspection exposed this mismatch.

| New component | File |
|---|---|
| Taxonomy-aligned renderer (`--taxonomy gos / v1`) | `sim2real/data/synthetic.py` |
| Grad-CAM + central-energy statistic | `sim2real/explain.py`, `scripts/gradcam.py` |
| Multi-seed runner and aggregation (t-test, error bars) | `scripts/run_seeds.py`, `scripts/aggregate_seeds.py` |
| Paper figures | `scripts/paper_figures.py` |

## Using real naval imagery

The default target domain is a **real-proxy**: renders with overcast palettes, textures, coastline clutter,
haze, reflections, weathering, camera tilt, blur, sensor noise and JPEG artefacts. It creates a measurable
domain gap so every method can be exercised and tested offline. **It is not real data, so results on it are
not claims about real-world performance.**

For actual experiments, use `configs/real_target_example.yaml`:

```
data/real/pool/*.jpg             # unlabelled real images (any number)
data/real/test/<class>/*.jpg     # small labelled real test set, used only for evaluation
```

* Class names match the public *Game of Ships* dataset (Cargo, Military, Carrier, Cruise, Tankers). MARVEL
  or crops from the Singapore Maritime Dataset can be remapped to the same folder layout.
* With `active.annotation: csv`, each round writes `runs/<exp>/annotations/queries_roundN.csv`. Fill in the
  `label` column and re-run the same command. Finished stages are reloaded from checkpoints.
* For real photographs, switch to an ImageNet-pretrained `resnet50` (`model.pretrained: true`), use a lower
  backbone learning rate (`backbone_lr_mult: 0.1`) and `img_size: 128` or larger. A GPU is recommended.
* If you already have a real game-engine or simulator (Unity, Unreal, AirSim, Gazebo/VRX), drop its renders into
  `source_train/<class>/` in place of the procedural renderer. Nothing else changes.

## Project layout

```
sim2real/
  data/synthetic.py    procedural renderer (sim + real-proxy styles)
  data/datasets.py     image-folder datasets, cached uint8 tensors, unlabelled folders
  data/real.py         Kaggle download, train/test split, lite subset
  data/transforms.py   batched GPU/CPU augmentations: weak, strong, domain randomisation
  models.py            SmallResNet / ResNets / MobileNetV3, bottleneck, DANN/CDAN discriminator, GRL
  adaptation.py        FDA, CORAL, MMD, entropy, AdaBN, EMA teacher, distribution alignment
  active.py            query strategies, k-center greedy, oracle and CSV annotators
  trainer.py           single configurable training loop (all losses)
  evaluate.py          accuracy, macro-F1, ECE, confusion matrix
  pipeline.py          staged experiment, baselines, reports, plots
  explain.py           Grad-CAM and central-energy statistic
scripts/               download_real_data, generate_data, prepare_gameofships, run_pipeline, run_seeds, aggregate_seeds,
                       predict, real_test_predictions, gradcam, visualize_features, paper figures
dashboard.py           Streamlit dashboard (results, data, training, labelling, live prediction)
run_dashboard.bat      double-click launcher for the dashboard
results/               predictions for every real test photo, sample gallery
paper/                 IEEE-format paper, its figures and result files
configs/               quick (smoke test), real_lite (CPU), real_gameofships (GPU), real_human (you label), others
tests/                 unit tests for every component
```

## References

* Tobin et al., *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World*, IROS 2017
* Ganin & Lempitsky, *Unsupervised Domain Adaptation by Backpropagation*, ICML 2015 (DANN)
* Long et al., *Conditional Adversarial Domain Adaptation*, NeurIPS 2018 (CDAN)
* Sun & Saenko, *Deep CORAL*, ECCV-W 2016; Long et al., *Learning Transferable Features with DAN*, ICML 2015 (MMD)
* Li et al., *Revisiting Batch Normalization for Practical Domain Adaptation*, 2016 (AdaBN)
* Yang & Soatto, *FDA: Fourier Domain Adaptation for Semantic Segmentation*, CVPR 2020
* Tarvainen & Valpola, *Mean Teachers*, NeurIPS 2017; Sohn et al., *FixMatch*, NeurIPS 2020
* Sener & Savarese, *Active Learning for CNNs: A Core-Set Approach*, ICLR 2018
* Prabhu et al., *Active Domain Adaptation via Clustering Uncertainty-weighted Embeddings (CLUE)*, ICCV 2021
