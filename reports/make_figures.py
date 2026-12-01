"""Builds the report figures from saved results. Usage: python reports/make_figures.py"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd
from src.config import FIG_DIR, REPORT_DIR

FIG_DIR.mkdir(parents=True, exist_ok=True)
C = {"data": "#DCEBF7", "train": "#E3F1E0", "art": "#FFF1CC", "serve": "#F6E0E6", "mon": "#E8E2F4"}


def box(ax, x, y, w, h, text, color, fs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec="#333", lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, x1, y1, x2, y2, label=None, style="-|>", ls="-"):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle=style, lw=1.0, color="#333", ls=ls))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, label, fontsize=6.3, ha="center", color="#444")


# ---- Architecture diagram ----
fig, ax = plt.subplots(figsize=(10, 5.2), dpi=170); ax.set_xlim(0, 10); ax.set_ylim(0, 5.4); ax.axis("off")
ax.text(1.25, 5.15, "OFFLINE TRAINING", fontsize=8, weight="bold", ha="center")
ax.text(5.0, 5.15, "ARTIFACT STORE", fontsize=8, weight="bold", ha="center")
ax.text(8.4, 5.15, "ONLINE / BATCH SERVING", fontsize=8, weight="bold", ha="center")
box(ax, 0.1, 4.1, 2.3, 0.75, "Kaggle train.csv\n(243,787 subscribers, 18.1% churn)\n+ unlabelled test.csv (104,480)", C["data"])
box(ax, 0.1, 2.95, 2.3, 0.85, "data_pipeline.py\nclean -> stratified split\ntrain 70 | val 15 | test 15", C["train"])
box(ax, 0.1, 1.7, 2.3, 0.95, "train.py\nfit preprocessor on TRAIN only\nrule, weighted LogReg & HGB\npick on VAL PR-AUC, tune threshold", C["train"])
box(ax, 0.1, 0.55, 2.3, 0.85, "evaluate.py\nPR-AUC, F1-macro, Recall@P\nconfusion matrix, PR curves", C["train"])
arrow(ax, 1.25, 4.1, 1.25, 3.8); arrow(ax, 1.25, 2.95, 1.25, 2.65); arrow(ax, 1.25, 1.7, 1.25, 1.4)
box(ax, 3.7, 3.5, 2.6, 1.25, "artifacts/\nchurn_pipeline.joblib\n(preprocessor + model)\nmetadata.json (threshold,\nversion, known categories)", C["art"])
box(ax, 3.7, 1.95, 2.6, 1.0, "reference_profile.json\ntrain feature bins, null rates,\nscore distribution", C["art"])
arrow(ax, 2.4, 2.3, 3.7, 3.9, "serialize"); arrow(ax, 2.4, 2.1, 3.7, 2.4, "profile")
box(ax, 7.1, 4.05, 2.8, 0.8, "Input batch CSV (unseen)\nor JSON POST /predict", C["data"])
box(ax, 7.1, 2.95, 2.8, 0.8, "schemas.py validation\nvalid rows | rejected.csv + reason", C["serve"])
box(ax, 7.1, 1.75, 2.8, 0.9, "inference.py  ChurnScorer\nvectorised predict_proba\nfallback: heuristic rule", C["serve"])
box(ax, 7.1, 0.55, 2.8, 0.9, "Output CSV keyed by CustomerID\nprob, flag, risk band,\nscoring_mode, model_version", C["data"])
arrow(ax, 8.5, 4.05, 8.5, 3.75); arrow(ax, 8.5, 2.95, 8.5, 2.65); arrow(ax, 8.5, 1.75, 8.5, 1.45)
arrow(ax, 6.3, 4.1, 7.1, 2.25, "load once")
box(ax, 3.7, 0.2, 2.6, 1.3, "monitoring.py\nPSI + KS per feature,\nnull-rate & score drift\n-> WARN / ALERT ->\nretraining review", C["mon"])
arrow(ax, 5.0, 1.95, 5.0, 1.5); arrow(ax, 7.1, 0.9, 6.3, 0.85)
ax.text(6.7, 0.55, "scored batch\n+ inputs", fontsize=6.3, ha="center", color="#444")
arrow(ax, 3.7, 0.6, 2.4, 0.4, "retrain trigger", ls="--")
fig.tight_layout(); fig.savefig(FIG_DIR / "architecture.png"); plt.close(fig)

# ---- Stratified split / class balance ----
m = json.loads((REPORT_DIR / "metrics.json").read_text())["split"]
names = ["Train (70%)", "Validation (15%)", "Test (15%)"]
ns = [m["n_train"], m["n_val"], m["n_test"]]; rates = [m["pos_rate"][k] for k in ["train", "val", "test"]]
fig, ax = plt.subplots(figsize=(7.5, 2.6), dpi=170)
ax.barh(names, [n * (1 - r) for n, r in zip(ns, rates)], color="#9DC3E6", label="Retained (Churn=0)")
ax.barh(names, [n * r for n, r in zip(ns, rates)], left=[n * (1 - r) for n, r in zip(ns, rates)], color="#C00000",
        label="Churned (Churn=1)")
for i, (n, r) in enumerate(zip(ns, rates)):
    ax.text(n + 1500, i, f"n={n:,}  churn={r:.1%}", va="center", fontsize=7)
ax.invert_yaxis(); ax.set_xlim(0, max(ns) * 1.35); ax.set_xlabel("Subscribers")
ax.set_title("Stratified 70/15/15 split of train.csv: identical 18.1% churn rate in every partition", fontsize=9)
ax.legend(fontsize=7, loc="lower right"); ax.grid(axis="x", alpha=.3); fig.tight_layout()
fig.savefig(FIG_DIR / "data_split.png"); plt.close(fig)

# ---- Throughput / latency ----
b = json.loads((REPORT_DIR / "benchmark.json").read_text())
t = pd.DataFrame(b["vectorised_throughput"])
fig, axs = plt.subplots(1, 2, figsize=(8, 2.8), dpi=170)
axs[0].bar([f"{n:,}" for n in t.batch_size], t.records_per_s / 1000, color="#2E75B6")
for i, v in enumerate(t.records_per_s / 1000):
    axs[0].text(i, v + 0.8, f"{v:.1f}k", ha="center", fontsize=7)
axs[0].set_xlabel("Batch size (records)"); axs[0].set_ylabel("Thousand records / s"); axs[0].set_title("Vectorised scoring throughput", fontsize=9)
s = b["single_record_latency"]
axs[1].bar(["p50", "p95", "p99"], [s["p50_ms"], s["p95_ms"], s["p99_ms"]], color=["#70AD47", "#FFC000", "#C00000"])
for i, v in enumerate([s["p50_ms"], s["p95_ms"], s["p99_ms"]]):
    axs[1].text(i, v + 1, f"{v:.1f} ms", ha="center", fontsize=7)
axs[1].set_title(f"Single-record latency ({s['repeats']} requests)", fontsize=9); axs[1].set_ylabel("ms")
for a in axs: a.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(FIG_DIR / "performance.png"); plt.close(fig)

# ---- Drift ----
dd = pd.read_csv(REPORT_DIR / "drift_demo.csv")
fig, ax = plt.subplots(figsize=(8, 3.0), dpi=170)
x = range(len(dd)); w = .4
ax.bar([i - w / 2 for i in x], dd.psi_natural, w, label="Real unseen batch (Kaggle test.csv) vs train", color="#5B9BD5")
ax.bar([i + w / 2 for i in x], dd.psi_shock, w, label="Simulated shock batch", color="#ED7D31")
ax.axhline(0.10, ls="--", c="#BF9000", lw=1); ax.axhline(0.25, ls="--", c="#C00000", lw=1)
ax.set_yscale("log"); ax.set_ylim(1e-5, 20)
ax.text(-0.6, 0.06, "WARN 0.10", fontsize=6.5, ha="left", color="#BF9000")
ax.text(-0.6, 0.32, "ALERT 0.25", fontsize=6.5, ha="left", color="#C00000")
ax.set_xticks(list(x), dd.feature, rotation=40, ha="right", fontsize=6.5)
ax.set_ylabel("PSI (log scale)"); ax.set_title("Population Stability Index per feature vs training reference", fontsize=9)
ax.legend(fontsize=7, loc="upper center", ncol=2)
fig.tight_layout(); fig.savefig(FIG_DIR / "drift_psi.png"); plt.close(fig)
# Business value vs threshold (reports/business_cost.json from src.business_cost)
bc = json.loads((REPORT_DIR / "business_cost.json").read_text())
cur = bc["test_curve"]; st = bc["strategies"]
fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=150)
ax.plot([c["threshold"] for c in cur], [c["net_value"] / 1e3 for c in cur], color="#1f4e79", lw=2, label="Champion (test set)")
ax.axhline(0, color="grey", lw=0.8)
marks = [("Champion, F1-tuned threshold", "F1-tuned 0.562", "#2e7d32", "o"),
         ("Champion, cost-optimal threshold (from validation)", "cost-optimal 0.595 (val)", "#c62828", "*"),
         ("Champion, top 10% of scores", "top 10%", "#6a1b9a", "s")]
for k, lab, col, m in marks:
    v = st[k]; ax.scatter(v["threshold"], v["net_value"] / 1e3, color=col, marker=m, s=90 if m == "*" else 45, zorder=3,
                          label=f"{lab}: {v['net_value']/1e3:,.1f}k")
h = [v for k, v in st.items() if k.startswith("Heuristic")][0]
ax.axhline(h["net_value"] / 1e3, color="#ef6c00", ls="--", lw=1.2, label=f"Heuristic rule: {h['net_value']/1e3:,.1f}k")
ax.set_xlabel("Decision threshold on churn probability"); ax.set_ylabel("Net campaign value (thousands)")
a_ = bc["assumptions"]
ax.set_title(f"Net value vs threshold (contact {a_['contact_cost']:g} + credit {a_['offer_cost']:g}, "
             f"save rate {a_['success_rate']:.0%}, {a_['months']:g} months)", fontsize=9)
ax.set_ylim(bottom=max(min(c["net_value"] for c in cur) / 1e3, -60)); ax.legend(fontsize=7, loc="lower right"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG_DIR / "business_value.png", bbox_inches="tight"); plt.close(fig)
print("figures written")
