"""MaritimeSim2Real dashboard: results on real ship photos and a live ship-type predictor.

  streamlit run dashboard.py

Reads the experiment results in paper/ and results/, and (for live prediction) the trained
checkpoint runs/real_gos_s0/checkpoints/active_hybrid_r4.pt.
"""
import json
import os
import re

import numpy as np
import pandas as pd
import streamlit as st
import torch
import yaml
from PIL import Image

from sim2real.explain import GradCAM
from sim2real.models import Sim2RealNet

ROOT = os.path.dirname(os.path.abspath(__file__))
P = lambda *a: os.path.join(ROOT, *a)  # noqa: E731
CONFIG = P("configs", "real_gameofships.yaml")
CANDIDATES = [P("runs", "real_gos_s0", "checkpoints", "active_hybrid_r4.pt"),  # scripts/run_seeds.py
              P("runs", "real_gos", "checkpoints", "active_hybrid_r4.pt")]     # scripts/run_pipeline.py
CHECKPOINT = next((c for c in CANDIDATES if os.path.exists(c)), CANDIDATES[0])

st.set_page_config(page_title="Ship Classifier: Sim-to-Real", page_icon="🚢", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data
def load_results():
    gos = json.load(open(P("paper", "results_gos.json")))
    v1 = json.load(open(P("paper", "results_v1.json")))
    an = json.load(open(P("paper", "analysis.json")))
    return {r["method"]: r for r in gos["rows"]}, {r["method"]: r for r in v1["rows"]}, an, gos["comparisons"]


@st.cache_data
def load_predictions():
    f = P("results", "real_test_predictions.csv")
    return pd.read_csv(f) if os.path.exists(f) else None


def run_config(run_dir):
    """Config a run was trained with (saved in its results.json), else the main real-photo config."""
    f = os.path.join(run_dir, "results.json")
    if os.path.exists(f):
        cfg = json.load(open(f)).get("config")
        if cfg:
            return cfg
    return yaml.safe_load(open(CONFIG))


def model_choices():
    """{label: checkpoint path} for the best checkpoint of every run that has one."""
    out = {}
    if os.path.exists(CHECKPOINT):
        out["Main model (ResNet-18, 100 real labels)"] = CHECKPOINT
    runs_dir = P("runs")
    for run in sorted(os.listdir(runs_dir)) if os.path.isdir(runs_dir) else []:
        ck = os.path.join(runs_dir, run, "checkpoints")
        if not os.path.isdir(ck) or os.path.abspath(ck) == os.path.dirname(CHECKPOINT):
            continue
        pts = [f for f in os.listdir(ck) if f.endswith(".pt")]
        act = sorted(f for f in pts if f.startswith("active_hybrid_r"))
        best = act[-1] if act else ("uda_full.pt" if "uda_full.pt" in pts else None)
        if best:
            out[f"{run} / {best[:-3]}"] = os.path.join(ck, best)
    return out


@st.cache_resource
def load_model(ckpt=CHECKPOINT, mtime=0.0):
    if not os.path.exists(ckpt):
        return None, None, None
    cfg = run_config(os.path.dirname(os.path.dirname(ckpt)))
    m = cfg["model"]
    classes = cfg["data"]["classes"]
    net = Sim2RealNet(len(classes), m["backbone"], False, m["bottleneck_dim"], m["dropout"])
    sd = torch.load(ckpt, map_location="cpu")
    net.load_state_dict(sd["teacher"] if sd.get("teacher") is not None else sd["model"])
    return net.eval(), classes, cfg["data"]["img_size"]


# ------------------------------------------------------------------ background jobs (training, data setup)
JOBS_LOG = P("runs", "_jobs")
TRAIN_PRESETS = {
    "Quick real-photo run (MobileNet, works on CPU, ~10-20 min)": "configs/real_lite.yaml",
    "You label the photos (human-in-the-loop, MobileNet)": "configs/real_human.yaml",
    "Full real-photo run (ResNet-18, GPU, ~30-45 min)": "configs/real_gameofships.yaml",
    "Tiny synthetic demo (~2 min)": "configs/quick.yaml",
}


@st.cache_resource
def job_registry():
    return {}  # name -> {"proc": Popen, "log": path, "what": str}; lives as long as the dashboard server


def start_job(name, args, what):
    import subprocess
    import sys
    os.makedirs(JOBS_LOG, exist_ok=True)
    log = os.path.join(JOBS_LOG, f"{name}.log")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with open(log, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen([sys.executable, "-u", *args], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, creationflags=flags)
    job_registry()[name] = {"proc": proc, "log": log, "what": what}


def job(name):
    j = job_registry().get(name)
    if j is None:
        log = os.path.join(JOBS_LOG, f"{name}.log")
        return {"running": False, "log": log if os.path.exists(log) else None, "what": None, "code": None}
    code = j["proc"].poll()
    return {"running": code is None, "log": j["log"], "what": j["what"], "code": code}


def stop_job(name):
    j = job_registry().get(name)
    if j and j["proc"].poll() is None:
        j["proc"].terminate()


def read_log(path, tail=4000):
    if not path or not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()[-tail:]


R, V1, AN, COMP = load_results()
acc = lambda k, d=R: d[k]["acc_mean"]  # noqa: E731
std = lambda k, d=R: d[k]["acc_std"]  # noqa: E731
CLASSES = ["cargo", "carrier", "cruise", "military", "tanker"]

# ------------------------------------------------------------------ header
st.title("🚢 Ship Classifier: from Synthetic Pictures to Real Photos")
st.markdown(
    f"Tested on **1,563 real ship photos**, the model is right **{acc('active_hybrid_100lbl'):.1f}%** of the time "
    f"with only **100 hand-labelled photos**, and **{acc('uda_full'):.1f}%** with **none**.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Real test photos", "1,563", help="Game of Ships photos the model never trained on")
c2.metric("Accuracy, 0 real labels", f"{acc('uda_full'):.1f}%",
          f"{acc('uda_full') - acc('source_only'):+.1f} vs synthetic only")
c3.metric("Accuracy, 100 real labels", f"{acc('active_hybrid_100lbl'):.1f}%",
          f"{acc('active_hybrid_100lbl') - acc('source_finetune_100lbl'):+.1f} vs normal fine-tuning")
c4.metric("Accuracy, all 4,689 labels", f"{acc('target_oracle'):.1f}%", help="Upper limit: every real photo labelled")

tabs = st.tabs(["📋 Overview", "📈 Results", "🖼️ Real photo test", "🔍 Try your own photo", "🔥 Explainability",
                "🗂️ Data", "▶️ Train", "✍️ Label"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    st.subheader("Are these real-world results?")
    st.success("**Yes.** Every accuracy is measured on real photographs. Synthetic (computer-drawn) pictures are "
               "used only for training, never for testing.")
    a, b, c, d = st.columns(4)
    a.info("**1. Learn from synthetic**\n\n2,500 computer-drawn ships with known types")
    b.info("**2. Adapt with real photos**\n\n4,689 real photos, no labels used")
    c.info("**3. Ask for a few labels**\n\n100 real photos labelled by a person")
    d.success("**4. Test on real photos**\n\n1,563 separate real photos")
    st.subheader("Synthetic vs real ships")
    st.image(P("paper", "figures", "fig_samples.png"),
             caption="Top: original drawings. Middle: corrected drawings. Bottom: real photos.", width="stretch")
    st.subheader("How the method works")
    st.image(P("paper", "figures", "fig_pipeline.png"), width="stretch")

# ------------------------------------------------------------------ results
with tabs[1]:
    st.subheader("Accuracy on real photos as labels are added")
    curve = pd.DataFrame({
        "Real labels": [0, 25, 50, 75, 100],
        "Smart selection (ours)": [acc("uda_full")] + [acc(f"active_hybrid_{n}lbl") for n in (25, 50, 75, 100)],
        "Random selection": [acc("uda_full")] + [acc(f"active_random_{n}lbl") for n in (25, 50, 75, 100)],
    }).set_index("Real labels")
    st.line_chart(curve, y_label="Accuracy on real photos (%)")
    st.caption(f"For comparison with 100 labels: real photos only {acc('target_fewshot_100lbl'):.1f}%, "
               f"normal fine-tuning {acc('source_finetune_100lbl'):.1f}%. All real labels: {acc('target_oracle'):.1f}%.")

    st.subheader("Every method compared (average of 3 runs)")
    names = [("source_only", "Synthetic only", 0), ("source_only+adabn", "+ AdaBN", 0),
             ("dr_fda+adabn", "+ Randomisation + FDA", 0), ("dr_fda_align+adabn", "+ Feature alignment", 0),
             ("uda_full", "+ Self-training (ours, 0 labels)", 0),
             ("target_fewshot_100lbl", "Real photos only", 100), ("source_finetune_100lbl", "Fine-tuning", 100),
             ("active_random_100lbl", "Ours + random labels", 100), ("active_hybrid_100lbl", "Ours + smart labels", 100),
             ("target_oracle", "All real labels", 4689)]
    tbl = pd.DataFrame([{"Method": n, "Real labels": lab, "Accuracy (%)": round(acc(k), 1), "± std": round(std(k), 1),
                         "Macro-F1 (%)": round(R[k]["f1_mean"], 1)} for k, n, lab in names])
    st.dataframe(tbl, hide_index=True, width="stretch",
                 column_config={"Accuracy (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f")})

    left, right = st.columns(2)
    with left:
        st.subheader("Accuracy by ship type (%)")
        pc = pd.DataFrame({n: [round(v * 100, 1) for v in AN["per_class"][k]] for k, n in
                           [("source_only", "Synthetic only"), ("uda_full", "Ours, 0 labels"),
                            ("active_hybrid_100lbl", "Ours, 100 labels"), ("target_oracle", "All real labels")]},
                          index=[c.capitalize() for c in CLASSES])
        st.dataframe(pc, width="stretch")
        st.caption("Cargo and tanker ships are the hardest to tell apart.")
    with right:
        st.subheader("Fixing the class definitions")
        tx = pd.DataFrame([{"Model": n, "Original drawings (%)": round(acc(k, V1), 1), "Corrected drawings (%)": round(acc(k), 1)}
                           for k, n in [("source_only", "Synthetic only"), ("uda_full", "Ours, 0 labels"),
                                        ("active_hybrid_100lbl", "Ours, 100 labels")]])
        st.dataframe(tx, hide_index=True, width="stretch")
        st.caption('In the real data "carrier" means car carriers, not aircraft carriers.')
    st.subheader("Which ships get mixed up")
    st.image(P("paper", "figures", "fig_confusion.png"), width=650)

# ------------------------------------------------------------------ real photo test
with tabs[2]:
    df = load_predictions()
    st.subheader("Real test photos and what the model said")
    if os.path.exists(P("results", "real_gallery.jpg")):
        st.image(P("results", "real_gallery.jpg"), caption="24 random real test photos. Green = correct, red = wrong.",
                 width="stretch")
    if df is None:
        st.warning("results/real_test_predictions.csv not found. Run scripts/real_test_predictions.py first.")
    else:
        ok = (df["correct"] == 1).mean() * 100
        st.markdown(f"In this run the model classified **{int(df['correct'].sum()):,} of {len(df):,}** real photos "
                    f"correctly (**{ok:.1f}%**).")
        f1, f2 = st.columns(2)
        cls = f1.selectbox("Ship type", ["All"] + CLASSES)
        res = f2.selectbox("Result", ["All photos", "Correct only", "Wrong only"])
        view = df.copy()
        if cls != "All":
            view = view[view["true_class"] == cls]
        if res != "All photos":
            view = view[view["correct"] == (1 if res == "Correct only" else 0)]
        view = view.assign(confidence=(view["confidence"] * 100).round(0), correct=view["correct"].map({1: "✅", 0: "❌"}))
        st.caption(f"{len(view):,} photos")
        st.dataframe(view.rename(columns={"file": "Photo", "true_class": "True type", "predicted_class": "Model says",
                                          "confidence": "Confidence (%)", "correct": "Correct?"}),
                     hide_index=True, width="stretch", height=380)

# ------------------------------------------------------------------ live prediction
with tabs[3]:
    st.subheader("Upload a ship photo")
    choices = model_choices()
    pick = st.selectbox("Model", list(choices) or ["(none)"], key="model_pick")
    ck = choices.get(pick, CHECKPOINT)
    net, classes, size = load_model(ck, os.path.getmtime(ck) if os.path.exists(ck) else 0.0)
    if net is None:
        st.warning(f"Trained model not found at {os.path.relpath(CHECKPOINT, ROOT)}. Train it first with "
                   "`python scripts/run_pipeline.py --config configs/real_gameofships.yaml`.")
    else:
        files = st.file_uploader("JPG or PNG photos of ships", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        for f in files or []:
            img = Image.open(f).convert("RGB")
            x = torch.from_numpy(np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255).permute(2, 0, 1)[None]
            gc = GradCAM(net)
            cam, probs = gc(x)
            gc.remove()
            p = probs[0].detach().numpy()
            k = int(p.argmax())
            a, b, c = st.columns([1, 1, 1.2])
            a.image(img, caption=f.name, width="stretch")
            heat = (np.asarray(Image.fromarray((cam[0].detach().numpy() * 255).astype(np.uint8)).resize(img.size)) / 255.0)
            import matplotlib.cm as cm
            overlay = (0.55 * np.asarray(img) / 255 + 0.45 * cm.jet(heat)[..., :3]).clip(0, 1)
            b.image(overlay, caption="Where the model looked (red = important)", width="stretch")
            c.markdown(f"### {classes[k].capitalize()}")
            c.markdown(f"Confidence: **{p[k] * 100:.1f}%**")
            c.bar_chart(pd.DataFrame({"Probability (%)": (p * 100).round(1)}, index=[n.capitalize() for n in classes]),
                        horizontal=True)
            st.divider()

# ------------------------------------------------------------------ explainability
with tabs[4]:
    st.subheader("Where the model looks at each training stage")
    st.image(P("paper", "figures", "fig_gradcam.png"), width="stretch",
             caption="Red areas drove the decision. After adaptation the model looks at the ship, not the sky or edges.")
    st.subheader("Features of synthetic (o) and real (x) photos")
    st.image(P("paper", "figures", "fig_tsne.png"), width="stretch")


# ------------------------------------------------------------------ your own runs (added to Results)
with tabs[1]:
    st.divider()
    st.subheader("Your training runs")
    runs_dir = P("runs")
    mine = [r for r in (sorted(os.listdir(runs_dir)) if os.path.isdir(runs_dir) else [])
            if os.path.exists(os.path.join(runs_dir, r, "results.json"))]
    if not mine:
        st.info("No runs yet. Start one on the ▶️ Train tab.")
    else:
        run = st.selectbox("Run", mine, index=mine.index("real_lite") if "real_lite" in mine else 0, key="my_run")
        res = json.load(open(os.path.join(runs_dir, run, "results.json")))["results"]
        rows = [{"Method": k, "Real labels": v["n_target_labels"], "Accuracy (%)": round(v["acc"] * 100, 1),
                 "Macro-F1 (%)": round(v["macro_f1"] * 100, 1)} for k, v in res.items() if not k.startswith("_")]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"Accuracy (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f")})

# ------------------------------------------------------------------ data
with tabs[5]:
    from sim2real.data import real as realdata
    st.subheader("Datasets on this computer")
    syn = P("data", "synthetic_gos", "sim", "train")
    rows = []
    for name, root, note in [("Real photos (full)", P("data", "real"), "Game of Ships, used by the full run"),
                             ("Real photos (lite)", P("data", "real_lite"), "small balanced subset for quick runs")]:
        c = realdata.counts(root)
        rows.append({"Dataset": name, "Pool (unlabelled)": sum(c.get("pool", {}).values()),
                     "Test (labelled)": sum(c.get("test", {}).values()), "Note": note})
    n_syn = sum(len(os.listdir(os.path.join(syn, c))) for c in CLASSES if os.path.isdir(os.path.join(syn, c)))
    rows.append({"Dataset": "Synthetic ships (training)", "Pool (unlabelled)": 0, "Test (labelled)": n_syn,
                 "Note": "computer-drawn pictures with labels"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    ready = bool(realdata.counts(P("data", "real_lite")).get("test")) and os.path.isdir(syn)
    if ready:
        st.success("Data is ready. Go to the ▶️ Train tab.")
    else:
        st.warning("Data is missing. Set it up below.")

    st.subheader("Set up the data")
    dj = job("data")
    a, b = st.columns(2)
    with a:
        st.markdown("**Option 1: upload the Kaggle zip**  \nDownload *Game of Deep Learning: Ship datasets* from "
                    "kaggle.com in your browser, then upload the zip here.")
        up = st.file_uploader("Kaggle zip", type=["zip"], key="zip_up")
        if st.button("Prepare from zip", disabled=up is None or dj["running"]):
            os.makedirs(P("data", "raw"), exist_ok=True)
            zp = P("data", "raw", "upload.zip")
            with open(zp, "wb") as f:
                f.write(up.getbuffer())
            start_job("data", ["scripts/download_real_data.py", "--zip", zp], "data setup")
            st.rerun()
    with b:
        st.markdown("**Option 2: Kaggle API**  \nNeeds `pip install kaggle` and your token in "
                    "`~/.kaggle/kaggle.json` (kaggle.com → Settings → API → Create New Token).")
        if st.button("Download with Kaggle API", disabled=dj["running"]):
            start_job("data", ["scripts/download_real_data.py"], "data setup")
            st.rerun()
    if dj["log"]:
        st.caption("Running…" if dj["running"] else "Last data setup log")
        st.code(read_log(dj["log"]) or "(starting)", language=None)

    st.subheader("Synthetic vs real, per class")
    cls = st.radio("Class", CLASSES, horizontal=True, key="data_cls", format_func=str.capitalize)
    rng = np.random.default_rng(st.session_state.get("data_seed", 0))
    for label, root in (("Synthetic", os.path.join(syn, cls)), ("Real", P("data", "real", "test", cls))):
        if os.path.isdir(root):
            files = sorted(os.listdir(root))
            pick = rng.choice(files, min(6, len(files)), replace=False)
            st.markdown(f"**{label}**")
            cols = st.columns(6)
            for col, f in zip(cols, pick):
                col.image(Image.open(os.path.join(root, f)).convert("RGB").resize((160, 120)))
    if st.button("🎲 Show other examples"):
        st.session_state["data_seed"] = st.session_state.get("data_seed", 0) + 1
        st.rerun()

# ------------------------------------------------------------------ train
STEP_RE = re.compile(r"\[(\S+)\]\s+(\d+)/(\d+)")


def training_monitor():
    tj = job("train")
    if not tj["log"]:
        st.info("No training started yet.")
        return
    log = read_log(tj["log"], tail=200000)
    if tj["running"]:
        st.markdown(f"**Running:** {tj['what']}")
    elif tj["code"] is not None:
        st.markdown(f"**Finished:** {tj['what']} (exit code {tj['code']})")
    steps = STEP_RE.findall(log)
    if steps and tj["running"]:
        stage, i, n = steps[-1]
        st.progress(min(int(i) / int(n), 1.0), text=f"Stage {stage}: step {i} of {n}")
    done = [ln.strip()[4:] for ln in log.splitlines() if ln.startswith("==> ")]
    if done:
        st.markdown("**Finished stages (accuracy on the real test photos)**")
        st.code("\n".join(done), language=None)
    if "annotation queries" in log and not tj["running"]:
        st.warning("The model is waiting for your labels. Open the ✍️ Label tab.")
    with st.expander("Full log"):
        st.code(log[-6000:] or "(starting)", language=None)


with tabs[6]:
    st.subheader("Train a model from the browser")
    tj = job("train")
    preset = st.radio("Experiment", list(TRAIN_PRESETS), key="preset", disabled=tj["running"])
    cfg_path = TRAIN_PRESETS[preset]
    if not tj["running"]:
        if st.button("▶️ Start training", type="primary"):
            start_job("train", ["scripts/run_pipeline.py", "--config", cfg_path], preset)
            st.rerun()
        st.caption("Finished stages are saved, so starting the same experiment again continues where it stopped.")
    elif st.button("⏹️ Stop training"):
        stop_job("train")
        st.rerun()
    st.fragment(run_every=3 if tj["running"] else None)(training_monitor)()

# ------------------------------------------------------------------ label (human in the loop)
with tabs[7]:
    st.subheader("Label the photos the model is unsure about")
    st.markdown("Start **You label the photos** on the ▶️ Train tab. Each round the model picks the real photos it "
                "finds hardest and stops; label them here, save, then press **Continue training**.")
    ann = P("runs", "real_human", "annotations")
    files = sorted((f for f in os.listdir(ann) if f.startswith("queries_round")),
                   key=lambda f: int(f[len("queries_round"):-4])) if os.path.isdir(ann) else []
    if not files:
        st.info("No questions yet.")
    else:
        latest = os.path.join(ann, files[-1])
        qdf = pd.read_csv(latest, dtype=str).fillna("")
        todo = int((qdf["label"].str.strip() == "").sum())
        st.markdown(f"**{files[-1]}**: {len(qdf)} photos, {todo} still unlabelled. Rounds so far: {len(files)}.")
        chosen = {}
        cols = st.columns(4)
        opts = [""] + CLASSES
        for k, row in qdf.iterrows():
            img_path = row["path"] if os.path.isabs(row["path"]) else P(row["path"])
            with cols[k % 4]:
                if os.path.exists(img_path):
                    st.image(Image.open(img_path).convert("RGB").resize((240, 180)))
                cur = row["label"].strip()
                chosen[k] = st.selectbox(f"Photo {k + 1}", opts, index=opts.index(cur) if cur in opts else 0,
                                         key=f"lab_{files[-1]}_{k}", format_func=lambda o: o.capitalize() or "Choose…")
        all_done = all(chosen.values())
        c1, c2 = st.columns(2)
        if c1.button("💾 Save labels"):
            qdf["label"] = [chosen[k] for k in range(len(qdf))]
            qdf.to_csv(latest, index=False)
            st.success("Saved.")
        if c2.button("▶️ Continue training", type="primary", disabled=not all_done or job("train")["running"]):
            qdf["label"] = [chosen[k] for k in range(len(qdf))]
            qdf.to_csv(latest, index=False)
            start_job("train", ["scripts/run_pipeline.py", "--config", "configs/real_human.yaml"],
                      "You label the photos (human-in-the-loop, MobileNet)")
            st.success("Training continues with your labels. Watch it on the ▶️ Train tab.")
        if not all_done:
            st.caption("Label every photo to continue.")
