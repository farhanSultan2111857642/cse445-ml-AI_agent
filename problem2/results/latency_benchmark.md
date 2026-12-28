# WSL2 / Ollama local LLM latency benchmark

- Date: 2026-12-27 23:41
- Host: Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.35 (x86_64)
- Runs per model: 5 (first run = cold start, reported separately)

| Model | Cold start (s) | Warm latency mean ± sd (s) | Prompt tok/s | Generation tok/s | Gen tokens |
|---|---|---|---|---|---|
| llama3.2:3b | 38.49 | 11.34 ± 1.04 | 149.3 | 4.0 | 44 |

Cold start includes loading the quantised weights from disk into RAM/VRAM.
Warm latency = total wall time of one /api/generate request after the model is loaded.
