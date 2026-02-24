"""CLI entry point for ollama-bench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import OllamaBenchmark, console


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="ollama-bench",
        description="Performance benchmark tool for Ollama — measure token speed, TTFT, and memory",
    )
    parser.add_argument(
        "--model", default="llama3.1:8b",
        help="Model to benchmark (default: llama3.1:8b)",
    )
    parser.add_argument(
        "--host", default="http://localhost:11434",
        help="Ollama server URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--rounds", type=int, default=10,
        help="Number of rounds (default: 10)",
    )
    parser.add_argument(
        "--mode", default="context-growth",
        choices=["context-growth", "sustained", "parallel-sweep"],
        help="Benchmark mode (default: context-growth)",
    )
    parser.add_argument(
        "--max-parallel", type=int, default=10,
        help="Max parallelism for parallel-sweep mode (default: 10)",
    )
    parser.add_argument(
        "--output", default=None,
        help="Save results to JSON file",
    )
    parser.add_argument(
        "--compare", nargs=2, metavar="FILE",
        help="Compare two result JSON files",
    )
    parser.add_argument(
        "--workload", default=None,
        help="Custom workload JSON file with {prompts: [...]}",
    )
    parser.add_argument(
        "--system-prompt", default=None,
        help="Path to system prompt text file (or inline text)",
    )
    parser.add_argument(
        "--system-prompt-label", default="default",
        help="Label for the system prompt in reports (default: default)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0,
        help="Temperature (default: 0.0 for reproducibility)",
    )

    args = parser.parse_args()

    # Compare mode
    if args.compare:
        report_a = OllamaBenchmark.load_report(args.compare[0])
        report_b = OllamaBenchmark.load_report(args.compare[1])
        OllamaBenchmark.compare_reports(report_a, report_b)
        return

    # Custom workload
    custom_prompts = None
    if args.workload:
        try:
            wl = json.loads(Path(args.workload).read_text(encoding="utf-8"))
            custom_prompts = wl.get("prompts")
            console.print(f"[dim]Loaded workload: {args.workload} ({len(custom_prompts)} prompts)[/dim]")
        except Exception as e:
            console.print(f"[red]Failed to load workload: {e}[/red]")
            return

    # System prompt
    system_prompt = ""
    if args.system_prompt:
        p = Path(args.system_prompt)
        if p.exists():
            system_prompt = p.read_text(encoding="utf-8")
        else:
            system_prompt = args.system_prompt

    bench = OllamaBenchmark(
        host=args.host,
        model=args.model,
        seed=args.seed,
        temperature=args.temperature,
    )

    try:
        if args.mode == "parallel-sweep":
            report = bench.run_parallel_sweep(max_parallel=args.max_parallel)
            if args.output:
                bench.save_parallel_report(report, args.output)
        elif args.mode == "sustained":
            report = bench.run_sustained(
                rounds=args.rounds,
                system_prompt=system_prompt,
                system_prompt_label=args.system_prompt_label,
            )
            if args.output:
                bench.save_report(report, args.output)
        else:
            report = bench.run_context_growth(
                prompts=custom_prompts,
                rounds=args.rounds,
                system_prompt=system_prompt,
                system_prompt_label=args.system_prompt_label,
            )
            if args.output:
                bench.save_report(report, args.output)
    finally:
        bench.close()


if __name__ == "__main__":
    main()
