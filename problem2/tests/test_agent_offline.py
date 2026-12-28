"""
Offline test of the ReAct controller (no Ollama needed).

A scripted "fake LLM" replays typical small-model behaviour so the parsing and
self-healing paths can be checked with the REAL tools:
  - a hallucinated Final Answer in the same turn as an Action
  - Python-style JSON (single quotes, True)
  - a misspelled tool name
  - a NaN loss that the LLM fixes itself
  - a shape mismatch the LLM fails to fix twice -> controller auto-correction

Run from the problem2 folder:   python -m tests.test_agent_offline
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from react_agent import run_agent_loop  # noqa: E402

SCRIPT = [
    # 1. valid action + hallucinated final answer that must be ignored
    'Thought: First I inspect the dataset.\nAction: load_dataset_summary\n'
    'Action Input: {"dataset_name": "iris"}\nObservation: fake\nFinal Answer: done',
    # 2. NaN loss: lr far too high
    "Thought: Train a deep net.\nAction: train_deep_pytorch\n"
    "Action Input: {'dataset_name': 'iris', 'lr': 1e6, 'use_batchnorm': True, 'epochs': 30}",
    # 3. LLM fixes the learning rate itself
    'Thought: The loss diverged because lr was too high, so I reduce it.\n'
    'Action: train_deep_pytorch\nAction Input: {"dataset_name": "iris", "lr": 0.001, "epochs": 30}',
    # 4. shape mismatch: iris only has 4 features
    'Thought: Try PCA.\nAction: reduce_and_select_features\n'
    'Action Input: {"dataset_name": "iris", "method": "pca", "n_components": 10}',
    # 5. LLM makes the same mistake again -> controller auto-corrects
    'Thought: Retry PCA.\nAction: reduce_and_selct_features\n'
    'Action Input: {"dataset_name": "iris", "method": "pca", "n_components": 8}',
    # 6. final answer
    "Thought: I have gathered all necessary experimental data.\n"
    "Final Answer: The deep network reached high accuracy after lowering lr; "
    "PCA on iris works with at most 4 components.",
]


def fake_llm_factory():
    it = iter(SCRIPT)
    return lambda prompt: next(it)


if __name__ == "__main__":
    s = run_agent_loop("Offline self-healing test on iris", max_iterations=10,
                       llm_fn=fake_llm_factory(), log_path="logs/offline_selfheal_test.md",
                       verbose=True)
    types = [e["type"] for e in s["healing_events"]]
    assert s["final_answer"], "no final answer"
    assert s["tools_called"][0] == "load_dataset_summary"
    assert "NaN loss (training diverged)" in types
    assert "Shape mismatch" in types
    assert "tool name corrected" in types
    assert any(e.get("auto_correction_ok") for e in s["healing_events"])
    assert '"test_accuracy"' in s["trace"][2]["observation"]      # LLM's own lr fix worked
    print("\nALL OFFLINE CHECKS PASSED:", types)
