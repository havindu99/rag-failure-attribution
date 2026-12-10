"""Run the whole study end to end, step by step (each step is resumable).
    python run_all.py --list
    python run_all.py --steps fetch,qa,retrieval            # no LLM needed
    python run_all.py --steps generate,evaluate,analysis,figures,report
    python run_all.py --all
Generation needs the GGUF models: python scripts/00_download_models.py --all"""
import argparse, os, subprocess, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parent; PY = sys.executable
S = lambda *a: [PY, *a]
STEPS = {
    "fetch":      [S("scripts/01_fetch_corpus.py"), S("scripts/01b_sanitize_archived.py")],
    "qa":         [S("scripts/02_build_qa.py")],
    "retrieval":  [S("scripts/03_retrieval_experiments.py")],
    "generate":   [S("scripts/04_generate.py", "--model", "qwen1.5b", "--config", c, "--mode", m) for c, m in
                   [("naive", "real"), ("hybrid_rerank", "real"), ("advanced", "real"), ("hybrid_rerank", "oracle"), ("hybrid_rerank", "empty")]],
    "evaluate":   [S("scripts/05_evaluate_generation.py", "--model", "qwen1.5b", "--configs", "naive,hybrid_rerank,advanced")],
    "analysis":   [S("scripts/07_analysis.py"), S("scripts/08_judge_validation.py"), S("scripts/09_verification.py")],
    "figures":    [S("scripts/06_make_figures.py")],
    "ablation3b": [S("scripts/04_generate.py", "--model", "qwen3b", "--config", "hybrid_rerank", "--mode", m, "--subset", "10") for m in ("real", "oracle")]
                  + [S("scripts/05_evaluate_generation.py", "--model", "qwen3b", "--configs", "hybrid_rerank")],
    "ablations":  [S("scripts/04_generate.py", "--model", "qwen1.5b", "--config", "hybrid_rerank", "--mode", "real", "--subset", "10", *x) for x in
                   (["--prompt", "strict"], ["--prompt", "fewshot"], ["--k", "2"], ["--k", "8"])]
                  + [S("scripts/05_evaluate_generation.py", "--configs", "hybrid_rerank+strict,hybrid_rerank+fewshot", "--out-suffix", "_promptabl"),
                     S("scripts/05_evaluate_generation.py", "--configs", "hybrid_rerank", "--k", "2", "--out-suffix", "_k2"),
                     S("scripts/05_evaluate_generation.py", "--configs", "hybrid_rerank", "--k", "8", "--out-suffix", "_k8"), S("scripts/10_ablations.py")],
    "tests":      [S("-m", "pytest", "-q", "tests")],
    "report":     [S("report/build_report.py")],
}
ORDER = ["fetch", "qa", "retrieval", "generate", "evaluate", "analysis", "figures", "ablation3b", "ablations", "report"]
ap = argparse.ArgumentParser(); ap.add_argument("--steps", default=""); ap.add_argument("--all", action="store_true"); ap.add_argument("--list", action="store_true")
a = ap.parse_args()
if a.list or not (a.steps or a.all): print("steps:", ", ".join(STEPS)); sys.exit(0)
for st in (ORDER if a.all else a.steps.split(",")):
    for cmd in STEPS[st]:
        print(f"\n=== [{st}] {' '.join(cmd[1:])}", flush=True)
        if subprocess.call(cmd, cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1"}) != 0: sys.exit(f"step failed: {st}")
