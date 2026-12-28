"""
react_agent.py - Local LLM ReAct agent controller (CSE 445, Assignment #3, Problem #2).

Loop:  Thought -> Action -> Action Input -> Observation -> ... -> Final Answer

The LLM (e.g. llama3.2:3b) runs locally in WSL2 through Ollama's REST API on
port 11434. No paid/external API is used.

Additions over the handout's baseline (Task 2.1 + Task 2.3):
  * Robust parsing: tolerant JSON (single quotes, Python True/False/None, trailing
    commas, code fences); ignores a "Final Answer" the model hallucinates in the
    same turn as an Action; fuzzy-matches misspelled tool names.
  * Self-healing error recovery: when a tool raises a shape mismatch, an invalid
    parameter or a NaN loss, the controller classifies the error, writes a
    diagnostic Observation with a concrete hint, and asks the LLM to reason about
    the failure and retry. If the LLM fails to fix the same tool twice, the
    controller applies a rule-based correction itself (e.g. lr / 10, clip
    n_components, drop unknown arguments) so the run never needs a human.
  * Per-step latency + token statistics from Ollama, and a Markdown execution log.

Usage (inside WSL2, with `ollama serve` running):
    python react_agent.py --task "Summarise the wine dataset and train an SVC on it."
    python react_agent.py --model mistral --log logs/my_trace.md
"""

import argparse
import difflib
import inspect
import json
import os
import re
import time
from datetime import datetime

import requests

from ml_tools import AVAILABLE_TOOLS, DATASETS, TOOL_DESCRIPTIONS

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
MODEL_NAME = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")

SYSTEM_PROMPT = f"""You are an expert Autonomous Machine Learning Assistant.
You solve machine learning problems by thinking step-by-step and invoking external tools.
You have access to the following tools:
{TOOL_DESCRIPTIONS}

To use a tool, you MUST strictly use this format (one tool per turn):
Thought: Describe your reasoning about what to do next.
Action: tool_name
Action Input: {{"param_name": "value"}}

Action Input must be valid JSON with double quotes. After Action Input, STOP and wait
for the Observation. Never write the Observation yourself.

If an Observation reports an ERROR, read the error type and hint, explain the cause in
your Thought, then call the tool again with corrected arguments.

When you have gathered all necessary observations, format your output as:
Thought: I have gathered all necessary experimental data.
Final Answer: Your comprehensive analytical response. Quote the actual numbers you
observed (mean accuracy, standard deviation) and discuss variance and trade-offs.

Begin!
"""

LAST_LLM_STATS = {}


# ---------------------------------------------------------------------------
# 1. Local LLM call (Ollama)
# ---------------------------------------------------------------------------
def query_local_llm(prompt: str, model: str = None, timeout: int = 600) -> str:
    """Send the full prompt to Ollama and return the generated text."""
    payload = {
        "model": model or MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1, "num_ctx": 8192,
                    "stop": ["Observation:", "\nObservation"]},
    }
    t0 = time.time()
    response = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    wall = time.time() - t0
    if response.status_code != 200:
        raise RuntimeError(f"Ollama error {response.status_code}: {response.text}")
    data = response.json()
    ns = 1e9
    LAST_LLM_STATS.clear()
    LAST_LLM_STATS.update({
        "wall_sec": round(wall, 3),
        "load_sec": round(data.get("load_duration", 0) / ns, 3),
        "prompt_tokens": data.get("prompt_eval_count", 0),
        "prompt_tok_per_sec": round(data.get("prompt_eval_count", 0) /
                                    max(data.get("prompt_eval_duration", 1) / ns, 1e-9), 1),
        "gen_tokens": data.get("eval_count", 0),
        "gen_tok_per_sec": round(data.get("eval_count", 0) /
                                 max(data.get("eval_duration", 1) / ns, 1e-9), 1),
    })
    return data.get("response", "")


# ---------------------------------------------------------------------------
# 2. Parsing helpers
# ---------------------------------------------------------------------------
def _extract_json_block(text: str):
    """Return the first balanced {...} block in text, or None."""
    start = text.find("{")
    if start == -1:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def parse_json_lenient(raw: str) -> dict:
    """Parse JSON that small LLMs often produce slightly wrongly."""
    raw = raw.strip().strip("`")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    fixed = raw
    fixed = re.sub(r"\bTrue\b", "true", fixed)
    fixed = re.sub(r"\bFalse\b", "false", fixed)
    fixed = re.sub(r"\bNone\b", "null", fixed)
    fixed = re.sub(r",\s*([}\]])", r"\1", fixed)            # trailing commas
    if '"' not in fixed:
        fixed = fixed.replace("'", '"')                       # single-quoted JSON
    return json.loads(fixed)


def parse_llm_output(text: str):
    """
    Returns (kind, payload, cleaned_text):
        ("action", (tool_name, kwargs_or_None, json_error), cleaned)
        ("final",  answer_text, cleaned)
        ("invalid", None, cleaned)
    If an Action appears before a Final Answer in the same turn, the Final Answer is a
    hallucination (no Observation yet), so the Action wins and the rest is discarded.
    """
    action_m = re.search(r"Action\s*:\s*`?([A-Za-z0-9_]+)`?", text)
    final_m = re.search(r"Final Answer\s*:", text)

    if action_m and (not final_m or action_m.start() < final_m.start()):
        tool = action_m.group(1).strip()
        input_m = re.search(r"Action Input\s*:\s*", text[action_m.end():])
        if not input_m:
            return "action", (tool, None, "No 'Action Input:' line found."), text
        after = text[action_m.end() + input_m.end():]
        block = _extract_json_block(after)
        if block is None:
            return "action", (tool, None, "Action Input did not contain a {...} JSON object."), text
        cut = text.find(block, action_m.end()) + len(block)
        cleaned = text[:cut]                                  # drop anything hallucinated after
        try:
            return "action", (tool, parse_json_lenient(block), None), cleaned
        except json.JSONDecodeError as e:
            return "action", (tool, None, f"Invalid JSON in Action Input: {e}"), cleaned

    if final_m:
        return "final", text[final_m.end():].strip(), text
    return "invalid", None, text


# ---------------------------------------------------------------------------
# 3. Self-healing: error classification and automatic correction
# ---------------------------------------------------------------------------
def classify_error(tool_name, kwargs, exc):
    """Return (error_type, hint) for a tool exception."""
    msg = str(exc)
    low = msg.lower()
    if isinstance(exc, FloatingPointError) or re.search(r"\bnan\b", low):
        lr = kwargs.get("lr", 0.01)
        return ("NaN loss (training diverged)",
                f"The learning rate {lr} is too large. Retry {tool_name} with lr={float(lr) / 10:g} "
                f"(10x smaller); keep the other arguments.")
    if "shape mismatch" in low or "n_components" in low or "features" in low and "between" in low:
        return ("Shape mismatch",
                "The requested number of components/features does not fit the data. "
                "Use load_dataset_summary to check n_features, then retry with a valid value.")
    if isinstance(exc, TypeError) and "unexpected keyword" in low:
        valid = list(inspect.signature(AVAILABLE_TOOLS[tool_name]).parameters)
        return ("Invalid parameter name",
                f"{msg}. Valid parameters for {tool_name} are: {valid}.")
    if isinstance(exc, TypeError) and "missing" in low:
        valid = list(inspect.signature(AVAILABLE_TOOLS[tool_name]).parameters)
        return ("Missing required parameter", f"{msg}. Parameters are: {valid}.")
    if "unknown dataset" in low or "not found" in low:
        return ("Invalid dataset", f"{msg} Use one of {list(DATASETS)}.")
    return ("Invalid parameter value", f"{msg} Correct this argument and retry.")


def auto_correct(tool_name, kwargs, exc):
    """
    Rule-based fallback used when the LLM fails to fix the same tool twice.
    Returns corrected kwargs, or None if no rule applies.
    """
    fixed = dict(kwargs)
    msg = str(exc)
    sig = inspect.signature(AVAILABLE_TOOLS[tool_name]).parameters

    if isinstance(exc, FloatingPointError) or re.search(r"\bnan\b", msg.lower()):
        fixed["lr"] = float(fixed.get("lr", 0.01)) / 10
        return fixed
    m = re.search(r"between 1 and (\d+)", msg) or re.search(r"choose 1\.\.(\d+)", msg)
    if m and "n_components" in fixed:
        fixed["n_components"] = int(m.group(1))
        return fixed
    if isinstance(exc, TypeError) and "unexpected keyword" in msg:
        return {k: v for k, v in fixed.items() if k in sig}
    if "dropout" in msg:
        fixed["dropout"] = 0.3
        return fixed
    if "batch_size" in msg:
        fixed["batch_size"] = 32
        return fixed
    m = re.search(r"cv must be between 2 and (\d+)", msg)
    if m:
        fixed["cv"] = min(5, int(m.group(1)))
        return fixed
    if "unknown dataset" in msg.lower():
        close = difflib.get_close_matches(str(fixed.get("dataset_name", "")), list(DATASETS), n=1)
        if close:
            fixed["dataset_name"] = close[0]
            return fixed
    # Last resort: fall back to the tool's defaults for every optional argument
    defaults_only = {k: v for k, v in fixed.items()
                     if k in sig and sig[k].default is inspect.Parameter.empty}
    return defaults_only if defaults_only != fixed else None


def run_tool(tool_name, kwargs):
    """Execute a tool; returns (ok, result_or_exception, seconds)."""
    t0 = time.time()
    try:
        return True, AVAILABLE_TOOLS[tool_name](**kwargs), time.time() - t0
    except Exception as e:                                   # noqa: BLE001
        return False, e, time.time() - t0


# ---------------------------------------------------------------------------
# 4. Agent loop
# ---------------------------------------------------------------------------
def run_agent_loop(user_query: str, max_iterations: int = 10, model: str = None,
                   llm_fn=None, log_path: str = None, verbose: bool = True,
                   max_llm_fix_attempts: int = 2, required_tools=()):
    """
    Run the ReAct loop. `llm_fn(prompt) -> str` can replace Ollama (used for offline tests).
    Returns a dict with the final answer, the trace, healing events and latency stats.
    """
    llm = llm_fn or (lambda p: query_local_llm(p, model=model))
    prompt = f"{SYSTEM_PROMPT}\nUser Query: {user_query}\n"
    trace, healing_events, llm_latencies = [], [], []
    failures = {}                       # tool_name -> consecutive failure count
    final_answer = None
    succeeded = set()                   # tools that returned a result
    log = [f"# ReAct Agent Execution Trace",
           f"- Date: {datetime.now():%Y-%m-%d %H:%M:%S}",
           f"- Model: {model or MODEL_NAME}",
           f"- Task: {user_query}", ""]

    def out(s=""):
        if verbose:
            print(s)
        log.append(s)

    for step in range(1, max_iterations + 1):
        out(f"\n## Step {step}")
        t0 = time.time()
        llm_output = llm(prompt)
        dt = time.time() - t0
        llm_latencies.append(dt)
        stats = dict(LAST_LLM_STATS) if llm_fn is None else {}
        kind, payload, cleaned = parse_llm_output(llm_output)
        out("```text\n" + cleaned.strip() + "\n```")
        out(f"*LLM latency: {dt:.2f}s"
            + (f", {stats.get('gen_tokens')} tokens at {stats.get('gen_tok_per_sec')} tok/s*"
               if stats else "*"))
        prompt += cleaned.rstrip() + "\n"
        entry = {"step": step, "llm_output": cleaned, "llm_sec": round(dt, 3), **stats}

        if kind == "final":
            missing = [t for t in required_tools if t not in succeeded]
            if missing:
                obs = (f"Observation: NOT COMPLETE - these tools have not run successfully: {missing}. "
                       "Call the next one now with all required arguments, including dataset_name.")
                out(obs)
                prompt += obs + "\n"
                trace.append({**entry, "observation": obs})
                continue
            final_answer = payload
            out("\n**>>> Task Completed Successfully!**")
            trace.append(entry)
            break

        if kind == "invalid":
            obs = ("Observation: FORMAT ERROR - your reply had neither 'Action:'+'Action Input:' "
                   "nor 'Final Answer:'. Use the required format.")
            out(obs)
            prompt += obs + "\n"
            trace.append({**entry, "observation": obs})
            continue

        tool_name, kwargs, parse_err = payload
        if tool_name not in AVAILABLE_TOOLS:
            close = difflib.get_close_matches(tool_name, list(AVAILABLE_TOOLS), n=1, cutoff=0.6)
            if close:
                healing_events.append({"step": step, "type": "tool name corrected",
                                       "from": tool_name, "to": close[0]})
                out(f"*[self-heal] Unknown tool '{tool_name}' mapped to '{close[0]}'.*")
                tool_name = close[0]
            else:
                obs = (f"Observation: ERROR - tool '{tool_name}' not recognised. "
                       f"Available tools: {list(AVAILABLE_TOOLS)}")
                out(obs)
                prompt += obs + "\n"
                trace.append({**entry, "observation": obs})
                continue

        if parse_err:
            obs = (f"Observation: ERROR (type: Action Input parsing) - {parse_err} "
                   f'Write Action Input as JSON, e.g. {{"dataset_name": "iris"}}.')
            out(obs)
            prompt += obs + "\n"
            trace.append({**entry, "observation": obs})
            continue

        ok, result, tsec = run_tool(tool_name, kwargs)
        if ok:
            failures[tool_name] = 0
            obs = f"Observation: {result}"
        else:
            err_type, hint = classify_error(tool_name, kwargs, result)
            failures[tool_name] = failures.get(tool_name, 0) + 1
            healing_events.append({"step": step, "tool": tool_name, "type": err_type,
                                   "args": kwargs, "error": str(result)})
            out(f"*[self-heal] {tool_name} failed ({err_type}): {result}*")

            if failures[tool_name] >= max_llm_fix_attempts:
                # The LLM did not manage to fix it - the controller corrects the call itself
                fixed = auto_correct(tool_name, kwargs, result)
                ok2, result2 = False, result
                for _attempt in range(4):           # e.g. lr/10 repeatedly until training is stable
                    if fixed is None:
                        break
                    ok2, result2, tsec = run_tool(tool_name, fixed)
                    if ok2:
                        break
                    fixed = auto_correct(tool_name, fixed, result2)
                if fixed is not None:
                    healing_events[-1]["auto_corrected_args"] = fixed
                    healing_events[-1]["auto_correction_ok"] = ok2
                    if ok2:
                        failures[tool_name] = 0
                        obs = (f"Observation: ERROR (type: {err_type}) - {str(result).rstrip('.')}. "
                               f"The controller automatically retried with corrected arguments "
                               f"{json.dumps(fixed)}. Result: {result2}")
                    else:
                        obs = (f"Observation: ERROR (type: {err_type}) - {str(result).rstrip('.')}. Automatic "
                               f"correction {json.dumps(fixed)} also failed: {result2}. "
                               f"Hint: {hint}")
                else:
                    obs = f"Observation: ERROR (type: {err_type}) - {str(result).rstrip('.')}. Hint: {hint}"
            else:
                obs = (f"Observation: ERROR (type: {err_type}) - {str(result).rstrip('.')}. Hint: {hint} "
                       "Think about why this failed, then retry with corrected arguments.")
        if ok or (healing_events and healing_events[-1].get("step") == step
                  and healing_events[-1].get("auto_correction_ok")):
            succeeded.add(tool_name)
        out(obs if len(obs) < 3000 else obs[:3000] + " ...")
        out(f"*Tool time: {tsec:.2f}s*")
        prompt += obs + "\n"
        trace.append({**entry, "tool": tool_name, "args": kwargs,
                      "tool_sec": round(tsec, 3), "observation": obs})
    else:
        out("\n**>>> Max iterations reached without a Final Answer.**")

    summary = {
        "task": user_query,
        "model": model or MODEL_NAME,
        "final_answer": final_answer,
        "n_steps": len(trace),
        "tools_called": [t["tool"] for t in trace if "tool" in t],
        "healing_events": healing_events,
        "llm_latency_total_sec": round(sum(llm_latencies), 2),
        "llm_latency_mean_sec": round(sum(llm_latencies) / max(len(llm_latencies), 1), 2),
        "trace": trace,
    }
    out("\n## Summary")
    out(f"- Steps: {summary['n_steps']}; tools called: {summary['tools_called']}")
    out(f"- Self-healing events: {len(healing_events)}")
    out(f"- Total LLM time: {summary['llm_latency_total_sec']}s "
        f"(mean {summary['llm_latency_mean_sec']}s per step)")

    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(log) + "\n")
        with open(os.path.splitext(log_path)[0] + ".json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)
        if verbose:
            print(f"\nLog written to {log_path}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Local LLM ReAct ML agent")
    ap.add_argument("--task", default=(
        "Analyze the breast_cancer dataset, train a Random Forest and a PyTorch MLP on it, "
        "compare their accuracies, and recommend the best model for clinical screening."))
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--log", default="logs/trace_default.md")
    args = ap.parse_args()
    run_agent_loop(args.task, max_iterations=args.max_steps, model=args.model, log_path=args.log)
