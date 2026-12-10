"""Make all report figures from results/*.csv  ->  results/figures/*.png"""
import sys, json, pathlib, collections
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
FIG = ROOT / "results" / "figures"; FIG.mkdir(exist_ok=True, parents=True)
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#52514e"]  # fixed-order categorical
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True,
                     "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})
TYPES = ["answerable", "partial", "unanswerable", "conflicting"]
SYS = ["bm25", "dense", "hybrid", "bm25+rerank", "dense+rerank", "hybrid+rerank"]
SYS_COL = {s: PAL[i] for i, s in enumerate(SYS)}
def save(name): plt.savefig(FIG / f"{name}.png"); plt.close(); print("fig", name)
def bar_labels(ax, fmt="{:.2f}", fs=8):
    for p in ax.patches:
        h = p.get_height()
        if h > 0 and not np.isnan(h): ax.annotate(fmt.format(h), (p.get_x() + p.get_width() / 2, h), ha="center", va="bottom", fontsize=fs, color=MUTED)

# ---------------------------------------------------------------- F1 architecture
def fig_architecture():
    fig, ax = plt.subplots(figsize=(10, 3.9)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
    def box(x, y, w, h, t, c, sub=""):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec=c, lw=1.6))
        ax.text(x + w / 2, y + h / 2 + (1.5 if sub else 0), t, ha="center", va="center", fontsize=9, fontweight="bold", color=INK)
        if sub: ax.text(x + w / 2, y + h / 2 - 2.6, sub, ha="center", va="center", fontsize=7, color=MUTED)
    def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
    box(1, 26, 16, 10, "Public documents", PAL[0], "40 Wikipedia articles")
    box(21, 26, 16, 10, "Chunker", PAL[0], "sentence-aware, offsets")
    box(41, 26, 18, 10, "Indexes", PAL[0], "BM25 + bge-small dense")
    box(63, 26, 16, 10, "Hybrid (RRF)", PAL[2], "rank fusion")
    box(83, 26, 15, 10, "Cross-encoder", PAL[2], "rerank top-30")
    box(83, 6, 15, 10, "Confidence gate", PAL[1], "abstain if score low")
    box(63, 6, 16, 10, "Conflict detector", PAL[1], "versions + NLI")
    box(41, 6, 18, 10, "LLM generator", PAL[5], "Qwen2.5 + prompt")
    box(1, 6, 36, 10, "Answer + sources", PAL[3], "abstains / flags conflicts")
    for a, b in [(17.5, 21), (37.5, 41), (59.5, 63), (79.5, 83)]: arr(a, 31, b, 31)
    arr(90.5, 26, 90.5, 16.5); arr(83, 11, 79.5, 11); arr(63, 11, 59.5, 11); arr(41, 11, 37.5, 11)
    ax.text(50, 1, "Evaluation harness measures every stage:  retrieval → context → generation → attribution", ha="center", fontsize=8.5, color=MUTED, style="italic")
    save("f01_architecture")

# ---------------------------------------------------------------- F2 dataset
def fig_dataset():
    qs = [json.loads(l) for l in open(ROOT / "data" / "qa.jsonl", encoding="utf-8")]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    cnt = collections.Counter(q["type"] for q in qs)
    ax[0].bar(TYPES, [cnt[t] for t in TYPES], color=PAL[:4], width=.6); bar_labels(ax[0], "{:.0f}", 9)
    ax[0].set_title("Questions per category", loc="left", fontsize=10); ax[0].set_ylim(0, 30)
    sc = collections.Counter(q.get("scope") for q in qs if q["type"] == "unanswerable")
    ev = collections.Counter(len(q["evidence"]) for q in qs if q["type"] != "unanswerable")
    ax[1].bar(["out-of-corpus\nentity", "missing\nattribute"], [sc["out_of_corpus"], sc["missing_attr"]], color=PAL[2], width=.5)
    bar_labels(ax[1], "{:.0f}", 9); ax[1].set_title("Unanswerable: easy vs hard negatives", loc="left", fontsize=10); ax[1].set_ylim(0, 20)
    plt.tight_layout(); save("f02_dataset")

# ---------------------------------------------------------------- retrieval
def fig_retrieval():
    pq = pd.read_csv(ROOT / "results" / "retrieval_per_question.csv"); pq = pq[pq.type != "unanswerable"]
    m = pq[pq.chunking == "c900"].groupby("system").mean(numeric_only=True).reindex(SYS)
    ks = [1, 3, 5, 10]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    for s in SYS:
        for a, pre in zip(ax, ["P", "R", "Cov"]):
            a.plot(ks, [m.loc[s, f"{pre}@{k}"] for k in ks], marker="o", ms=5, lw=2, color=SYS_COL[s], label=s)
    for a, t in zip(ax, ["Precision@K", "Recall@K (chunk-level)", "Evidence coverage@K"]):
        a.set_title(t, loc="left", fontsize=10); a.set_xticks(ks); a.set_xlabel("K"); a.set_ylim(0, 1.02)
    ax[0].legend(fontsize=7.5, loc="upper right"); plt.tight_layout(); save("f03_pr_at_k")
    fig, ax = plt.subplots(figsize=(8, 3.4)); x = np.arange(len(SYS)); w = .27
    for i, (c, lab) in enumerate([("MRR", "MRR"), ("nDCG@5", "nDCG@5"), ("DocR@5", "Doc recall@5")]):
        ax.bar(x + (i - 1) * w, m[c], w, color=PAL[i], label=lab)
    ax.set_xticks(x); ax.set_xticklabels(SYS, fontsize=8); ax.set_ylim(0, 1.05); ax.legend(ncol=3, loc="lower right"); ax.set_title("Ranking quality (chunk size 900)", loc="left", fontsize=10)
    save("f04_ranking")
    # chunking ablation (hybrid+rerank & hybrid)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    for s, col in [("dense", PAL[1]), ("hybrid", PAL[2]), ("hybrid+rerank", PAL[0])]:
        g = pq[pq.system == s].groupby("chunking").mean(numeric_only=True).reindex(["c400", "c900"]).dropna(how="all")
        for a, met in zip(ax, ["MRR", "Cov@5"]): a.plot(g.index, g[met], marker="o", lw=2, color=col, label=s)
    ax[0].set_title("MRR vs chunk size", loc="left", fontsize=10); ax[1].set_title("Evidence coverage@5 vs chunk size", loc="left", fontsize=10)
    for a in ax: a.set_ylim(0, 1.02); a.set_xticklabels(["400", "900"]); a.set_xlabel("chunk size (chars)")
    ax[0].legend(fontsize=8); plt.tight_layout(); save("f05_chunking")
    # by question type
    h = pq[(pq.chunking == "c900") & (pq.system == "hybrid+rerank")]
    fig, ax = plt.subplots(figsize=(7, 3.2)); g = pq[pq.chunking == "c900"].groupby(["system", "type"])["Cov@5"].mean().unstack().reindex(SYS)[["answerable", "partial", "conflicting"]]
    x = np.arange(len(SYS)); w = .27
    for i, t in enumerate(g.columns): ax.bar(x + (i - 1) * w, g[t], w, color=PAL[[0, 1, 3][i]], label=t)
    ax.set_xticks(x); ax.set_xticklabels(SYS, fontsize=8); ax.set_ylim(0, 1.05); ax.legend(ncol=3, loc="lower right"); ax.set_title("Evidence coverage@5 by question type", loc="left", fontsize=10)
    save("f06_retrieval_by_type")
    if "BothVersions@5" in pq:
        c = pq[(pq.chunking == "c900") & (pq.type == "conflicting")].groupby("system")[["CurrentVersion@5", "BothVersions@5"]].mean().reindex(SYS)
        fig, ax = plt.subplots(figsize=(7, 3.2)); x = np.arange(len(SYS))
        ax.bar(x - .2, c["CurrentVersion@5"], .38, color=PAL[0], label="newest version retrieved"); ax.bar(x + .2, c["BothVersions@5"], .38, color=PAL[1], label="both versions retrieved")
        ax.set_xticks(x); ax.set_xticklabels(SYS, fontsize=8); ax.set_ylim(0, 1.05); ax.legend(loc="lower right"); ax.set_title("Conflicting questions: can the conflict even be seen? (K=5)", loc="left", fontsize=10); save("f07_conflict_retrieval")
    # score distribution for the gate
    runs = json.load(open(ROOT / "results" / "retrieval_runs.json", encoding="utf-8")); allq = pd.read_csv(ROOT / "results" / "retrieval_per_question.csv")
    return pq

def fig_gate():
    f = ROOT / "results" / "gate_analysis.json"
    if not f.exists(): return
    d = json.load(open(f, encoding="utf-8")); fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    bins = np.linspace(min(d["unans"] + d["ans"]), max(d["unans"] + d["ans"]), 25)
    ax[0].hist(d["ans"], bins, color=PAL[0], alpha=.85, label="answerable / partial / conflicting"); ax[0].hist(d["unans"], bins, color=PAL[1], alpha=.85, label="unanswerable")
    ax[0].axvline(d["threshold"], color=INK, ls="--", lw=1.2); ax[0].set_xlabel("top-1 cross-encoder score"); ax[0].legend(fontsize=8); ax[0].set_title("Can retrieval confidence detect unanswerable questions?", loc="left", fontsize=9)
    ax[1].plot(d["thr_grid"], d["bal_acc"], color=PAL[2], lw=2); ax[1].axvline(d["threshold"], color=INK, ls="--", lw=1.2); ax[1].set_xlabel("threshold"); ax[1].set_ylabel("balanced accuracy (dev)"); ax[1].set_title(f"AUROC = {d['auroc']:.2f}", loc="left", fontsize=10)
    plt.tight_layout(); save("f08_gate")

# ---------------------------------------------------------------- generation
def load_gen():
    fs = sorted((ROOT / "results").glob("gen_eval_*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs]) if fs else None

def fig_generation():
    df = load_gen()
    if df is None: return
    for model, d in df.groupby("model"):
        cfgs = [c for c in ["naive", "hybrid_rerank", "advanced"] if c in set(d.config)]
        agg = d.groupby("config").agg(correct=("correct", "mean"), faith=("faithfulness", "mean"), ctxrel=("ctx_relevance", "mean"), halluc=("hallucinated_answer", "mean")).reindex(cfgs)
        fig, ax = plt.subplots(figsize=(8, 3.4)); x = np.arange(len(cfgs)); w = .2
        for i, (c, lab) in enumerate([("correct", "answer correctness"), ("faith", "faithfulness"), ("ctxrel", "context relevance"), ("halluc", "hallucination rate")]):
            ax.bar(x + (i - 1.5) * w, agg[c], w, color=PAL[i], label=lab)
        ax.set_xticks(x); ax.set_xticklabels(cfgs); ax.set_ylim(0, 1.05); ax.legend(ncol=2, fontsize=8, loc="upper right"); ax.set_title(f"Generation metrics ({model})", loc="left", fontsize=10); save(f"f09_generation_{model}")
        t = d.groupby(["config", "type"])["correct"].mean().unstack().reindex(cfgs)[TYPES]
        fig, ax = plt.subplots(figsize=(8, 3.3)); x = np.arange(len(TYPES)); w = .8 / len(cfgs)
        for i, c in enumerate(cfgs): ax.bar(x + (i - (len(cfgs) - 1) / 2) * w, t.loc[c], w, color=PAL[i], label=c)
        ax.set_xticks(x); ax.set_xticklabels(TYPES); ax.set_ylim(0, 1.05); ax.legend(fontsize=8); ax.set_title(f"Correct-answer rate by question type ({model})", loc="left", fontsize=10); save(f"f10_by_type_{model}")
        # attribution
        if "attribution" in d:
            cats = ["ok", "retrieval", "retrieval_induced", "generation_noise", "generation", "both"]
            colr = {"ok": "#cfd8dc", "retrieval": PAL[0], "retrieval_induced": PAL[4], "generation_noise": PAL[3], "generation": PAL[1], "both": PAL[5]}
            for c in cfgs:
                s = d[d.config == c]; tab = s.groupby(["type", "attribution"]).size().unstack(fill_value=0).reindex(columns=cats, fill_value=0).reindex(TYPES)
                tab = tab.div(tab.sum(1), axis=0)
                fig, ax = plt.subplots(figsize=(8, 3.2)); left = np.zeros(len(TYPES))
                for k in cats:
                    ax.barh(TYPES, tab[k], left=left, color=colr[k], label=k.replace("_", " "), edgecolor="white", lw=1.5); left += tab[k].values
                ax.invert_yaxis(); ax.set_xlim(0, 1); ax.legend(ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(.5, -.18)); ax.set_title(f"Where do answers fail? ({model}, {c})", loc="left", fontsize=10); ax.grid(axis="y", visible=False); save(f"f11_attribution_{model}_{c}")
            # oracle vs real
            if "oracle_correct" in d:
                g = d[d.config == "hybrid_rerank"].groupby("type").agg(real=("correct", "mean"), oracle=("oracle_correct", "mean")).reindex(TYPES)
                fig, ax = plt.subplots(figsize=(7, 3.2)); x = np.arange(4)
                ax.bar(x - .2, g.real, .38, color=PAL[0], label="retrieved context"); ax.bar(x + .2, g.oracle, .38, color=PAL[2], label="oracle (gold) context")
                ax.set_xticks(x); ax.set_xticklabels(TYPES); ax.set_ylim(0, 1.05); ax.legend(); ax.set_title(f"Real vs oracle context accuracy ({model})", loc="left", fontsize=10); save(f"f12_oracle_{model}")
        # error taxonomy
        e = d[(d.config == cfgs[-1]) & (d.correct == False)].gen_error.value_counts()
        if len(e):
            fig, ax = plt.subplots(figsize=(7, 3)); ax.barh(e.index[::-1], e.values[::-1], color=PAL[1]); ax.set_title(f"Generator error types ({model}, {cfgs[-1]})", loc="left", fontsize=10); ax.grid(axis="y", visible=False); save(f"f13_errors_{model}")

if __name__ == "__main__":
    fig_architecture(); fig_dataset(); fig_retrieval(); fig_gate(); fig_generation()
