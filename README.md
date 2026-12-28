# CSE445 Assignment 3
Submitted by: Md. Farhan Sultan | 2111857642

Problem 1 includes code, output, graph and revised answers.
Problem 2 includes Python code, four live traces (Markdown and JSON), the offline scripted test, and a revised 4-page report. The results folder contains the actual WSL2 latency and benchmark outputs.

## Run locally (Ubuntu in WSL2)
Create a Python venv, install requirements.txt and ensure Ollama is serving llama3.2:3b.
From problem2:
- python -m tests.test_agent_offline
- python benchmark_runner.py --mode traces
- python benchmark_runner.py --mode benchmark
- python benchmark_runner.py --mode latency --models llama3.2:3b --runs 5

## Submission notes
The actual latency and benchmark results are included. Trace 3 did not complete self-correction and Trace 2 did not call the deep classifier. The offline test uses scripted LLM replies and is not a live autonomous recovery result. Repository: https://github.com/farhanSultan2111857642/cse445-ml-AI_agent.git The revised PDFs are the submission documents; the Markdown files are the original supplied editable sources.

## Change after the included logs
react_agent.py now rejects a Final Answer in Traces 2 and 3 until the required tools have run successfully (controller guard). The logs and report still describe the earlier runs; rerun the traces and update them.
