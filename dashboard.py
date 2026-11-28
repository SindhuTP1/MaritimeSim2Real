"""MaritimeSim2Real dashboard: results on real ship photos and a live ship-type predictor.

  streamlit run dashboard.py

Reads the experiment results in paper/ and results/, and (for live prediction) the trained
checkpoint runs/real_gos_s0/checkpoints/active_hybrid_r4.pt.
"""
import json
import os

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


@st.cache_resource
def load_model():
    if not os.path.exists(CHECKPOINT):
        return None, None, None
    cfg = yaml.safe_load(open(CONFIG))
    m = cfg["model"]
    classes = cfg["data"]["classes"]
    net = Sim2RealNet(len(classes), m["backbone"], False, m["bottleneck_dim"], m["dropout"])
    sd = torch.load(CHECKPOINT, map_location="cpu")
    net.load_state_dict(sd["teacher"] if sd.get("teacher") is not None else sd["model"])
    return net.eval(), classes, cfg["data"]["img_size"]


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

tabs = st.tabs(["📋 Overview", "📈 Results", "🖼️ Real photo test", "🔍 Try your own photo", "🔥 Explainability"])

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
    net, classes, size = load_model()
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
