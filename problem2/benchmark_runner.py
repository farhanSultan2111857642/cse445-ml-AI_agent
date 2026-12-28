"""
benchmark_runner.py - Runs the experiments needed for the Problem #2 deliverables.

Modes:
  traces     Three multi-step agent runs (single/multi-tool, tool expansion,
             self-healing). Logs go to logs/trace_*.md and .json   -> Deliverable (2)
  benchmark  Task 2.3 benchmark prompt: the agent evaluates 3 algorithms on 2 datasets
             with cross-validation and writes a Markdown summary table.
             Saved to results/benchmark_summary.md
  direct     Same benchmark computed directly (no LLM) - ground truth used to check
             that the agent's Final Answer quotes the correct numbers.
  latency    WSL2 / Ollama latency benchmark for one or more local models.
             Saved to results/latency_benchmark.md                  -> report section
  all        Everything above.

Examples (inside WSL2, venv active, `ollama serve` running):
    python benchmark_runner.py --mode all
    python benchmark_runner.py --mode latency --models llama3.2:3b phi3 mistral --runs 5
    python benchmark_runner.py --mode direct          # works without Ollama
"""

import argparse
import json
import os
import platform
import statistics
import time
from datetime import datetime

import requests

from ml_tools import cross_validate_models
from react_agent import MODEL_NAME, OLLAMA_URL, run_agent_loop

os.makedirs("logs", exist_ok=True)
os.makedirs("results", exist_ok=True)

TRACE_TASKS = {
    "trace1_multi_tool_baseline": (
        "Analyze the breast_cancer dataset, train a Random Forest and a PyTorch MLP on it, "
        "compare their accuracies, and recommend the best model for clinical screening."),
    "trace2_tuning_and_pca": (
        "For the wine dataset: first tune an SVC with grid search, then check how much accuracy "
        "is lost when the data is reduced to 2 PCA components, and finally train a deep PyTorch "
        "classifier with dropout 0.3 and batch normalisation. Summarise which approach is best."),
    "trace3_self_healing": (
        "Reduce the iris dataset to 10 principal components with PCA and report the accuracy. "
        "Then train a deep PyTorch classifier on iris with lr=1000 and dropout=0.3. "
        "If any tool fails, diagnose the problem and fix it yourself."),
}

BENCHMARK_TASK = (
    "Benchmark three algorithms - logistic_regression, random_forest and svc - on two datasets, "
    "iris and breast_cancer, using 5-fold cross-validation. Use the cross_validate_models tool. "
    "Then write a Final Answer that contains a Markdown table (Dataset | Model | CV mean | Std) "
    "and a short statistical interpretation: which model is best per dataset, whether the "
    "differences are larger than the fold-to-fold standard deviation, and the bias-variance "
    "trade-offs between the models.")


def check_ollama(model):
    base = OLLAMA_URL.split("/api/")[0]
    try:
        tags = requests.get(f"{base}/api/tags", timeout=5).json()
    except Exception as e:                                   # noqa: BLE001
        raise SystemExit(f"Cannot reach Ollama at {base}. Start it with `ollama serve &`.\n{e}")
    names = [m["name"] for m in tags.get("models", [])]
    if not any(n == model or n.startswith(model + ":") or n.split(":")[0] == model for n in names):
        raise SystemExit(f"Model '{model}' not pulled. Run: ollama pull {model}\nAvailable: {names}")
    return names


REQUIRED_TOOLS = {
    "trace2_tuning_and_pca": ("tune_hyperparameters", "reduce_and_select_features", "train_deep_pytorch"),
    "trace3_self_healing": ("reduce_and_select_features", "train_deep_pytorch"),
}


def mode_traces(model):
    check_ollama(model)
    for name, task in TRACE_TASKS.items():
        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
        run_agent_loop(task, max_iterations=12, model=model, log_path=f"logs/{name}.md",
                       required_tools=REQUIRED_TOOLS.get(name, ()))


def mode_direct():
    res = json.loads(cross_validate_models(
        ["iris", "breast_cancer"], ["logistic_regression", "random_forest", "svc"], cv=5))
    text = ("# Benchmark ground truth (direct tool call, no LLM)\n\n"
            f"Generated {datetime.now():%Y-%m-%d %H:%M}\n\n" + res["markdown_table"] + "\n")
    with open("results/benchmark_ground_truth.md", "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return res


def mode_benchmark(model):
    check_ollama(model)
    truth = mode_direct()
    summary = run_agent_loop(BENCHMARK_TASK, max_iterations=8, model=model,
                             log_path="logs/trace4_benchmark.md")
    answer = summary["final_answer"] or "(the agent did not produce a Final Answer)"

    # Check that the numbers quoted by the LLM match the tool output
    quoted_ok = [r for r in truth["results"] if f"{r['cv_mean']:.4f}"[:5] in answer
                 or f"{r['cv_mean']:.3f}" in answer or f"{100 * r['cv_mean']:.1f}" in answer]
    with open("results/benchmark_summary.md", "w", encoding="utf-8") as f:
        f.write(f"# Agent benchmark summary\n\n- Model: {model}\n- Date: {datetime.now():%Y-%m-%d %H:%M}\n"
                f"- Agent steps: {summary['n_steps']}, tools: {summary['tools_called']}\n"
                f"- LLM time: {summary['llm_latency_total_sec']} s\n\n"
                f"## Agent Final Answer\n\n{answer}\n\n"
                f"## Ground-truth table from the tool\n\n{truth['markdown_table']}\n\n"
                f"## Faithfulness check\n\n{len(quoted_ok)} of {len(truth['results'])} CV means "
                f"from the tool were quoted correctly in the Final Answer.\n")
    print("\nSaved results/benchmark_summary.md")


def mode_latency(models, runs):
    prompt_short = "Answer in one sentence: what is cross-validation?"
    lines = ["# WSL2 / Ollama local LLM latency benchmark", "",
             f"- Date: {datetime.now():%Y-%m-%d %H:%M}",
             f"- Host: {platform.platform()} ({platform.machine()})",
             f"- Runs per model: {runs} (first run = cold start, reported separately)", "",
             "| Model | Cold start (s) | Warm latency mean ± sd (s) | Prompt tok/s | Generation tok/s | Gen tokens |",
             "|---|---|---|---|---|---|"]
    for model in models:
        check_ollama(model)
        # Unload the model so the first call measures a true cold start
        try:
            requests.post(OLLAMA_URL, json={"model": model, "keep_alive": 0}, timeout=60)
        except Exception:                                   # noqa: BLE001
            pass
        walls, ptps, gtps, gtoks, cold = [], [], [], [], None
        for i in range(runs + 1):
            t0 = time.time()
            r = requests.post(OLLAMA_URL, json={
                "model": model, "prompt": prompt_short, "stream": False,
                "options": {"temperature": 0.1, "num_predict": 128, "seed": 42}}, timeout=900).json()
            wall = time.time() - t0
            if i == 0:
                cold = wall
                continue
            walls.append(wall)
            ptps.append(r.get("prompt_eval_count", 0) / max(r.get("prompt_eval_duration", 1) / 1e9, 1e-9))
            gtps.append(r.get("eval_count", 0) / max(r.get("eval_duration", 1) / 1e9, 1e-9))
            gtoks.append(r.get("eval_count", 0))
        sd = statistics.stdev(walls) if len(walls) > 1 else 0.0
        row = (f"| {model} | {cold:.2f} | {statistics.mean(walls):.2f} ± {sd:.2f} | "
               f"{statistics.mean(ptps):.1f} | {statistics.mean(gtps):.1f} | {statistics.mean(gtoks):.0f} |")
        print(row)
        lines.append(row)
    lines += ["", "Cold start includes loading the quantised weights from disk into RAM/VRAM.",
              "Warm latency = total wall time of one /api/generate request after the model is loaded."]
    with open("results/latency_benchmark.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\nSaved results/latency_benchmark.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["traces", "benchmark", "direct", "latency", "all"],
                    default="all")
    ap.add_argument("--model", default=MODEL_NAME, help="model used by the agent")
    ap.add_argument("--models", nargs="+", default=None, help="models for latency mode")
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()
    if a.mode in ("direct",):
        mode_direct()
    if a.mode in ("latency", "all"):
        mode_latency(a.models or [a.model], a.runs)
    if a.mode in ("traces", "all"):
        mode_traces(a.model)
    if a.mode in ("benchmark", "all"):
        mode_benchmark(a.model)
