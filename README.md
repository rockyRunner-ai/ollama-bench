# 🏋️ ollama-bench

**Performance benchmark tool for Ollama** — measure token generation speed, prefill performance, TTFT (time to first token), and memory usage across progressive requests.

Built to help you **detect performance degradation** and **compare optimizations** with reproducible workloads.

## Features

- 📊 **Context Growth mode** — Accumulate conversation history to simulate real usage
- 🔄 **Sustained Load mode** — Repeat identical requests to test long-running stability
- 🔁 **Reproducible** — Fixed prompts, seed, and temperature for consistent results
- 📋 **JSON Export** — Save and load benchmark results for later comparison
- ⚖️ **Compare Mode** — Side-by-side comparison of two benchmark runs
- 📦 **Custom Workloads** — Load your own prompt sequences from JSON files
- 🎨 **Rich UI** — Beautiful terminal output with tables and sparklines

## Install

```bash
pip install -e .
```

## Quick Start

```bash
# Basic benchmark (10 rounds, context-growth)
ollama-bench --model qwen3-coder:30b

# Sustained load test (50 rounds)
ollama-bench --model llama3.1:8b --mode sustained --rounds 50

# Save results
ollama-bench --model qwen3-coder:30b --rounds 20 --output results.json

# Compare two runs
ollama-bench --compare before.json after.json
```

## Metrics

| Metric | Description | Source |
|--------|-------------|--------|
| **Gen t/s** | Token generation speed (tokens/second) | `eval_count / eval_duration × 1e9` |
| **Prefill t/s** | Prompt processing speed (tokens/second) | `prompt_eval_count / prompt_eval_duration × 1e9` |
| **TTFT (ms)** | Time to first token — how long until the model starts responding | `prompt_eval_duration` in ms |
| **Total (ms)** | End-to-end response time | `total_duration` in ms |
| **Mem (MB)** | Ollama process RSS memory | `psutil` process monitoring |

## Benchmark Modes

### Context Growth (default)
Each round adds to the conversation history. Input tokens grow progressively, simulating real multi-turn conversations:

```
Round 1:  ~300 input tokens  → measures baseline
Round 5:  ~2000 input tokens → measures degradation
Round 20: ~8000 input tokens → measures limits
```

### Sustained Load
Each round is independent (fresh context). Tests whether the Ollama process degrades over time under sustained use.

## Custom Workloads

```bash
ollama-bench --workload my_prompts.json
```

```json
{
  "prompts": [
    "Write a function to parse JSON...",
    "Add error handling...",
    "Write unit tests..."
  ]
}
```

## Usage Example

```
$ ollama-bench --model qwen3-coder:30b --rounds 5

╭──────────────────── 🏋️ ollama-bench ────────────────────╮
│ Model: qwen3-coder:30b                                    │
│ Mode: context-growth                                       │
│ Rounds: 5                                                  │
│ Seed: 42 | Temp: 0.0                                      │
╰──────────────────────────────────────────────────────────╯

┏━━━━━━━┳━━━━━━━━┳━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━┓
┃ Round ┃ In Tok ┃Out Tok ┃ Gen t/s ┃Prefill t/s┃TTFT(ms) ┃Total(ms) ┃ Mem(MB) ┃
┡━━━━━━━╇━━━━━━━━╇━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━┩
│   1   │    331 │   232  │   38.2  │    339.6  │    975  │   7211   │  19356  │
│   2   │    591 │   527  │   36.9  │   1934.2  │    306  │  14748   │  19357  │
│   3   │   1152 │   923  │   35.1  │   3266.7  │    353  │  26937   │  19358  │
│   4   │   2104 │   624  │   32.6  │   6098.8  │    345  │  19672   │  19356  │
│   5   │   2753 │  1071  │   27.3  │   8401.2  │    328  │  40304   │  19289  │
└───────┴────────┴────────┴─────────┴───────────┴─────────┴──────────┴─────────┘

╭───────────────────── 📊 Summary ─────────────────────╮
│ Gen speed: 38.2 → 27.3 t/s (▼28.5%)                   │
│ TTFT:      975 → 328 ms (avg: 461 ms)                 │
│ Memory:    19356 → 19289 MB (-66 MB)                   │
│ Sparkline: █▇▅▃                                        │
╰──────────────────────────────────────────────────────╯
```

## License

MIT
