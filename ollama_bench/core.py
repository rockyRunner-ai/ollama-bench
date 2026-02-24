"""Core benchmark engine for Ollama performance testing.

Measures token generation speed, prefill speed, TTFT, and memory usage
across progressive requests to detect performance degradation.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx
import psutil
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


# ─── Default workload prompts (deterministic sequence) ────────
DEFAULT_PROMPTS = [
    "Write a Python function called `merge_sorted_lists` that merges two sorted lists into one sorted list. Include type hints.",
    "Add comprehensive error handling to the function above. Handle cases like None inputs and non-list types.",
    "Write 5 unit tests for `merge_sorted_lists` using pytest. Cover edge cases like empty lists and single-element lists.",
    "Refactor the function to support merging N sorted lists using a heap-based approach. Keep backward compatibility.",
    "Add detailed docstrings (Google style) and inline comments explaining the algorithm complexity.",
    "Write a Python class `SortedCollection` that wraps a sorted list with methods: insert, remove, find, and range_query.",
    "Add `__iter__`, `__len__`, `__contains__`, and `__repr__` magic methods to `SortedCollection`.",
    "Write a binary search implementation that `SortedCollection.find` uses internally. Support custom key functions.",
    "Add serialization support to `SortedCollection`: `to_json()`, `from_json()`, and `to_csv()` methods.",
    "Write a performance comparison between `SortedCollection` and Python's built-in `bisect` module for 10K elements.",
    "Create a `LRUCache` class with O(1) get/put using a dict + doubly linked list. Include max_size parameter.",
    "Add TTL (time-to-live) support to `LRUCache`. Expired entries should be lazily evicted on access.",
    "Write a thread-safe version of `LRUCache` using `threading.Lock`. Ensure no deadlocks.",
    "Add metrics tracking to `LRUCache`: hit_rate, miss_rate, eviction_count, avg_access_time.",
    "Write a decorator `@cached(max_size=128, ttl=60)` that uses `LRUCache` to memoize function results.",
    "Create a simple HTTP rate limiter class using the token bucket algorithm. Support burst and sustained rates.",
    "Add a sliding window rate limiter as an alternative strategy. Compare the two approaches.",
    "Write an async version of the rate limiter that works with `asyncio`. Use `asyncio.Lock` for thread safety.",
    "Create a comprehensive benchmark comparing token bucket vs sliding window: throughput, fairness, and memory usage.",
    "Write a summary report of all the code written above. List all classes, their methods, and complexity analysis.",
]

SUSTAINED_PROMPT = (
    "Write a Python function that validates an email address using regex. "
    "Include type hints, error handling, docstring, and 3 example test cases."
)


@dataclass
class RoundResult:
    """Result metrics for a single benchmark round."""

    round_num: int
    prompt_tokens: int = 0
    output_tokens: int = 0
    gen_speed: float = 0.0       # tokens/sec (generation)
    prefill_speed: float = 0.0   # tokens/sec (prompt processing)
    ttft_ms: float = 0.0         # time to first token (ms)
    total_ms: float = 0.0        # total duration (ms)
    memory_mb: float = 0.0       # Ollama process RSS (MB)
    error: str = ""


@dataclass
class ParallelResult:
    """Result for one parallelism level in a parallel sweep."""

    parallelism: int
    avg_gen_speed: float = 0.0       # avg tokens/sec across all parallel requests
    total_throughput: float = 0.0    # total tokens/sec (all requests combined)
    avg_ttft_ms: float = 0.0
    avg_total_ms: float = 0.0
    wall_time_ms: float = 0.0       # actual wall clock for the entire batch
    memory_mb: float = 0.0
    errors: int = 0


@dataclass
class ParallelSweepReport:
    """Full report for a parallel sweep benchmark."""

    model: str
    max_parallel: int
    seed: int = 42
    temperature: float = 0.0
    timestamp: str = ""
    ollama_host: str = ""
    results: list[ParallelResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ParallelSweepReport:
        results = [ParallelResult(**r) for r in d.pop("results", [])]
        return cls(**d, results=results)


@dataclass
class BenchmarkReport:
    """Full benchmark report."""

    model: str
    mode: str
    system_prompt_label: str = ""
    rounds: int = 0
    seed: int = 42
    temperature: float = 0.0
    timestamp: str = ""
    ollama_host: str = ""
    results: list[RoundResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> BenchmarkReport:
        results = [RoundResult(**r) for r in d.pop("results", [])]
        return cls(**d, results=results)


class OllamaBenchmark:
    """Ollama performance benchmark runner."""

    def __init__(
        self,
        host: str = "http://localhost:11434",
        model: str = "llama3.1:8b",
        seed: int = 42,
        temperature: float = 0.0,
    ) -> None:
        self.host = host
        self.model = model
        self.seed = seed
        self.temperature = temperature
        self._client = httpx.Client(
            base_url=host,
            timeout=httpx.Timeout(connect=10.0, read=600.0, write=10.0, pool=10.0),
        )

    def close(self) -> None:
        self._client.close()

    def _get_ollama_memory_mb(self) -> float:
        """Get RSS memory of all ollama-related processes in MB."""
        total_rss = 0.0
        for proc in psutil.process_iter(["name", "cmdline"]):
            try:
                name = (proc.info.get("name") or "").lower()
                cmdline = " ".join(proc.info.get("cmdline") or []).lower()
                if "ollama" in name or "ollama" in cmdline:
                    mem = proc.memory_info()
                    total_rss += mem.rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return total_rss / (1024 * 1024)

    def _send_request(
        self, messages: list[dict[str, str]]
    ) -> tuple[dict, float]:
        """Send a non-streaming chat request and return metrics."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
            },
        }

        start = time.perf_counter()
        resp = self._client.post("/api/chat", json=payload)
        wall_ms = (time.perf_counter() - start) * 1000
        resp.raise_for_status()
        return resp.json(), wall_ms

    def _send_request_independent(
        self, messages: list[dict[str, str]]
    ) -> tuple[dict, float]:
        """Send a request using a fresh httpx client (thread-safe)."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
            },
        }

        client = httpx.Client(
            base_url=self.host,
            timeout=httpx.Timeout(connect=10.0, read=600.0, write=10.0, pool=10.0),
        )
        try:
            start = time.perf_counter()
            resp = client.post("/api/chat", json=payload)
            wall_ms = (time.perf_counter() - start) * 1000
            resp.raise_for_status()
            return resp.json(), wall_ms
        finally:
            client.close()

    def _extract_metrics(
        self, data: dict, wall_ms: float, memory_mb: float, round_num: int
    ) -> RoundResult:
        """Extract metrics from Ollama API response."""
        eval_count = data.get("eval_count", 0)
        eval_duration = data.get("eval_duration", 1)
        prompt_eval_count = data.get("prompt_eval_count", 0)
        prompt_eval_duration = data.get("prompt_eval_duration", 1)
        total_duration = data.get("total_duration", 0)

        gen_speed = eval_count / eval_duration * 1e9 if eval_duration > 0 else 0
        prefill_speed = (
            prompt_eval_count / prompt_eval_duration * 1e9
            if prompt_eval_duration > 0
            else 0
        )
        ttft_ms = prompt_eval_duration / 1e6

        return RoundResult(
            round_num=round_num,
            prompt_tokens=prompt_eval_count,
            output_tokens=eval_count,
            gen_speed=round(gen_speed, 2),
            prefill_speed=round(prefill_speed, 2),
            ttft_ms=round(ttft_ms, 1),
            total_ms=round(total_duration / 1e6, 1),
            memory_mb=round(memory_mb, 1),
        )

    # ─── Parallel sweep ──────────────────────────────────────

    def run_parallel_sweep(
        self, max_parallel: int = 10
    ) -> ParallelSweepReport:
        """Sweep parallelism from 1→max_parallel, measuring performance cliff."""
        report = ParallelSweepReport(
            model=self.model,
            max_parallel=max_parallel,
            seed=self.seed,
            temperature=self.temperature,
            timestamp=datetime.now().isoformat(),
            ollama_host=self.host,
        )

        prompt = SUSTAINED_PROMPT
        messages = [{"role": "user", "content": prompt}]

        console.print(
            Panel(
                f"[bold]Model:[/bold] {self.model}\n"
                f"[bold]Mode:[/bold] parallel-sweep (1 → {max_parallel})\n"
                f"[bold]Seed:[/bold] {self.seed} | Temp: {self.temperature}\n"
                f"[bold]System RAM:[/bold] {psutil.virtual_memory().total / (1024**3):.0f} GB",
                title="[bold magenta]🏋️ ollama-bench — Parallel Sweep[/bold magenta]",
                border_style="magenta",
            )
        )

        # Warm-up: single request to ensure model is loaded
        console.print("  [dim]Warming up (loading model)...[/dim]", end=" ")
        try:
            self._send_request(messages)
            console.print("[green]✓[/green]")
        except Exception as e:
            console.print(f"[red]✗ {e}[/red]")
            return report

        table = Table(show_header=True, header_style="bold cyan")
        table.add_column("P", justify="center", width=4)
        table.add_column("Avg Gen t/s", justify="right", width=12)
        table.add_column("Throughput t/s", justify="right", width=14)
        table.add_column("Avg TTFT(ms)", justify="right", width=12)
        table.add_column("Wall Time(ms)", justify="right", width=13)
        table.add_column("Mem(MB)", justify="right", width=9)
        table.add_column("Errors", justify="right", width=6)

        for p in range(1, max_parallel + 1):
            console.print(f"  [dim]Parallel {p}/{max_parallel}...[/dim]", end=" ")

            mem_before = self._get_ollama_memory_mb()
            wall_start = time.perf_counter()

            # Fire p requests concurrently
            results: list[tuple[dict, float]] = []
            errors = 0

            with ThreadPoolExecutor(max_workers=p) as pool:
                futures = [
                    pool.submit(self._send_request_independent, messages)
                    for _ in range(p)
                ]
                for fut in as_completed(futures):
                    try:
                        results.append(fut.result())
                    except Exception:
                        errors += 1

            wall_ms = (time.perf_counter() - wall_start) * 1000
            mem_after = self._get_ollama_memory_mb()

            # Aggregate metrics
            gen_speeds = []
            ttfts = []
            total_ms_list = []
            total_output_tokens = 0

            for data, _ in results:
                eval_count = data.get("eval_count", 0)
                eval_duration = data.get("eval_duration", 1)
                prompt_eval_duration = data.get("prompt_eval_duration", 1)
                total_duration = data.get("total_duration", 0)

                if eval_duration > 0:
                    gen_speeds.append(eval_count / eval_duration * 1e9)
                ttfts.append(prompt_eval_duration / 1e6)
                total_ms_list.append(total_duration / 1e6)
                total_output_tokens += eval_count

            avg_gen = sum(gen_speeds) / len(gen_speeds) if gen_speeds else 0
            throughput = total_output_tokens / (wall_ms / 1000) if wall_ms > 0 else 0
            avg_ttft = sum(ttfts) / len(ttfts) if ttfts else 0
            avg_total = sum(total_ms_list) / len(total_ms_list) if total_ms_list else 0
            memory = max(mem_before, mem_after)

            pr = ParallelResult(
                parallelism=p,
                avg_gen_speed=round(avg_gen, 2),
                total_throughput=round(throughput, 2),
                avg_ttft_ms=round(avg_ttft, 1),
                avg_total_ms=round(avg_total, 1),
                wall_time_ms=round(wall_ms, 1),
                memory_mb=round(memory, 1),
                errors=errors,
            )
            report.results.append(pr)

            # Color based on speed relative to baseline
            baseline = report.results[0].avg_gen_speed if report.results else avg_gen
            ratio = avg_gen / baseline if baseline > 0 else 1
            color = "green" if ratio > 0.8 else "yellow" if ratio > 0.5 else "red"
            err_str = f"[red]{errors}[/red]" if errors else "0"

            table.add_row(
                str(p),
                f"[{color}]{avg_gen:.1f}[/{color}]",
                f"{throughput:.1f}",
                f"{avg_ttft:.0f}",
                f"{wall_ms:.0f}",
                f"{memory:.0f}",
                err_str,
            )
            console.print(
                f"[{color}]{avg_gen:.1f} t/s[/{color}] | "
                f"Throughput: {throughput:.1f} t/s | "
                f"Mem: {memory:.0f} MB"
            )

        console.print()
        console.print(table)
        self._print_parallel_summary(report)
        return report

    @staticmethod
    def _print_parallel_summary(report: ParallelSweepReport) -> None:
        """Print summary of parallel sweep with cliff detection."""
        if not report.results:
            return

        first = report.results[0]
        speeds = [r.avg_gen_speed for r in report.results]
        mems = [r.memory_mb for r in report.results]
        throughputs = [r.total_throughput for r in report.results]

        # Find the cliff: where gen speed drops > 50% from baseline
        cliff_p = None
        for r in report.results:
            if first.avg_gen_speed > 0 and r.avg_gen_speed / first.avg_gen_speed < 0.5:
                cliff_p = r.parallelism
                break

        # Find peak throughput
        peak_tp = max(report.results, key=lambda r: r.total_throughput)

        cliff_msg = (
            f"[red]⚠ Performance cliff at P={cliff_p} "
            f"(gen speed < 50% of baseline)[/red]"
            if cliff_p
            else "[green]✓ No cliff detected in this range[/green]"
        )

        console.print(
            Panel(
                f"[bold]Baseline (P=1):[/bold] {first.avg_gen_speed:.1f} t/s | "
                f"Mem: {first.memory_mb:.0f} MB\n"
                f"[bold]Peak Throughput:[/bold] P={peak_tp.parallelism} → "
                f"{peak_tp.total_throughput:.1f} t/s\n"
                f"[bold]Memory Growth:[/bold] {first.memory_mb:.0f} → {mems[-1]:.0f} MB "
                f"(+{mems[-1] - first.memory_mb:.0f} MB)\n"
                f"{cliff_msg}\n"
                f"[bold]Gen Speed:[/bold]  {_make_sparkline(speeds)}\n"
                f"[bold]Throughput:[/bold] {_make_sparkline(throughputs)}\n"
                f"[bold]Memory:[/bold]     {_make_sparkline(mems)}",
                title="[bold cyan]📊 Parallel Sweep Summary[/bold cyan]",
                border_style="cyan",
            )
        )

    @staticmethod
    def save_parallel_report(report: ParallelSweepReport, path: str) -> None:
        Path(path).write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        console.print(f"[green]💾 Results saved to {path}[/green]")

    # ─── Context growth & sustained modes ─────────────────────

    def run_context_growth(
        self,
        prompts: list[str] | None = None,
        rounds: int = 20,
        system_prompt: str = "",
        system_prompt_label: str = "default",
    ) -> BenchmarkReport:
        """Run context growth benchmark — history accumulates each round."""
        prompts = (prompts or DEFAULT_PROMPTS)[:rounds]
        while len(prompts) < rounds:
            prompts.append(prompts[len(prompts) % len(DEFAULT_PROMPTS)])

        report = BenchmarkReport(
            model=self.model,
            mode="context-growth",
            system_prompt_label=system_prompt_label,
            rounds=rounds,
            seed=self.seed,
            temperature=self.temperature,
            timestamp=datetime.now().isoformat(),
            ollama_host=self.host,
        )

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        self._print_header(report)
        table = self._make_table()

        for i in range(rounds):
            messages.append({"role": "user", "content": prompts[i]})
            console.print(f"  [dim]Round {i+1}/{rounds}...[/dim]", end=" ")

            try:
                mem_before = self._get_ollama_memory_mb()
                data, wall_ms = self._send_request(messages)
                mem_after = self._get_ollama_memory_mb()

                assistant_content = data.get("message", {}).get("content", "")
                messages.append({"role": "assistant", "content": assistant_content})

                result = self._extract_metrics(data, wall_ms, max(mem_before, mem_after), i + 1)
                report.results.append(result)
                self._add_table_row(table, result)
                console.print(f"[green]✓[/green] {result.gen_speed:.1f} t/s")
            except Exception as e:
                report.results.append(RoundResult(round_num=i + 1, error=str(e)))
                console.print(f"[red]✗ {e}[/red]")
                messages.pop()

        console.print()
        console.print(table)
        self._print_summary(report)
        return report

    def run_sustained(
        self,
        prompt: str | None = None,
        rounds: int = 20,
        system_prompt: str = "",
        system_prompt_label: str = "default",
    ) -> BenchmarkReport:
        """Run sustained load benchmark — independent requests each round."""
        prompt = prompt or SUSTAINED_PROMPT

        report = BenchmarkReport(
            model=self.model,
            mode="sustained",
            system_prompt_label=system_prompt_label,
            rounds=rounds,
            seed=self.seed,
            temperature=self.temperature,
            timestamp=datetime.now().isoformat(),
            ollama_host=self.host,
        )

        self._print_header(report)
        table = self._make_table()

        for i in range(rounds):
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            console.print(f"  [dim]Round {i+1}/{rounds}...[/dim]", end=" ")

            try:
                mem_before = self._get_ollama_memory_mb()
                data, wall_ms = self._send_request(messages)
                mem_after = self._get_ollama_memory_mb()

                result = self._extract_metrics(data, wall_ms, max(mem_before, mem_after), i + 1)
                report.results.append(result)
                self._add_table_row(table, result)
                console.print(f"[green]✓[/green] {result.gen_speed:.1f} t/s")
            except Exception as e:
                report.results.append(RoundResult(round_num=i + 1, error=str(e)))
                console.print(f"[red]✗ {e}[/red]")

        console.print()
        console.print(table)
        self._print_summary(report)
        return report

    # ─── Display helpers ───────────────────────────────────────

    def _print_header(self, report: BenchmarkReport) -> None:
        console.print(
            Panel(
                f"[bold]Model:[/bold] {self.model}\n"
                f"[bold]Mode:[/bold] {report.mode}\n"
                f"[bold]Rounds:[/bold] {report.rounds}\n"
                f"[bold]Seed:[/bold] {self.seed} | Temp: {self.temperature}\n"
                f"[bold]Prompt:[/bold] {report.system_prompt_label}",
                title="[bold magenta]🏋️ ollama-bench[/bold magenta]",
                border_style="magenta",
            )
        )

    @staticmethod
    def _make_table() -> Table:
        table = Table(show_header=True, header_style="bold cyan")
        table.add_column("Round", justify="center", width=6)
        table.add_column("In Tok", justify="right", width=8)
        table.add_column("Out Tok", justify="right", width=8)
        table.add_column("Gen t/s", justify="right", width=9)
        table.add_column("Prefill t/s", justify="right", width=11)
        table.add_column("TTFT(ms)", justify="right", width=9)
        table.add_column("Total(ms)", justify="right", width=10)
        table.add_column("Mem(MB)", justify="right", width=9)
        return table

    @staticmethod
    def _add_table_row(table: Table, r: RoundResult) -> None:
        color = "green" if r.gen_speed > 50 else "yellow" if r.gen_speed > 20 else "red"
        table.add_row(
            str(r.round_num), str(r.prompt_tokens), str(r.output_tokens),
            f"[{color}]{r.gen_speed:.1f}[/{color}]", f"{r.prefill_speed:.1f}",
            f"{r.ttft_ms:.0f}", f"{r.total_ms:.0f}", f"{r.memory_mb:.0f}",
        )

    @staticmethod
    def _print_summary(report: BenchmarkReport) -> None:
        valid = [r for r in report.results if not r.error]
        if not valid:
            console.print("[red]No successful rounds.[/red]")
            return

        first, last = valid[0], valid[-1]
        speeds = [r.gen_speed for r in valid]
        avg_speed = sum(speeds) / len(speeds)
        ttfts = [r.ttft_ms for r in valid]
        avg_ttft = sum(ttfts) / len(ttfts)
        mems = [r.memory_mb for r in valid if r.memory_mb > 0]
        mem_start = mems[0] if mems else 0
        mem_end = mems[-1] if mems else 0
        sparkline = _make_sparkline(speeds)

        speed_change = ((last.gen_speed - first.gen_speed) / first.gen_speed * 100) if first.gen_speed > 0 else 0
        icon = "▼" if speed_change < 0 else "▲"
        color = "red" if speed_change < -10 else "green" if speed_change > -5 else "yellow"
        mem_change = mem_end - mem_start

        console.print(
            Panel(
                f"[bold]Gen speed:[/bold] {first.gen_speed:.1f} → {last.gen_speed:.1f} t/s "
                f"[{color}]({icon}{abs(speed_change):.1f}%)[/{color}]\n"
                f"[bold]  Avg/Min/Max:[/bold] {avg_speed:.1f} / {min(speeds):.1f} / {max(speeds):.1f} t/s\n"
                f"[bold]TTFT:[/bold] {first.ttft_ms:.0f} → {last.ttft_ms:.0f} ms (avg: {avg_ttft:.0f} ms)\n"
                f"[bold]Memory:[/bold] {mem_start:.0f} → {mem_end:.0f} MB ({'+' if mem_change >= 0 else ''}{mem_change:.0f} MB)\n"
                f"[bold]Sparkline:[/bold] {sparkline}",
                title=f"[bold cyan]📊 Summary — {report.system_prompt_label}[/bold cyan]",
                border_style="cyan",
            )
        )

    # ─── I/O ──────────────────────────────────────────────────

    @staticmethod
    def save_report(report: BenchmarkReport, path: str) -> None:
        Path(path).write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        console.print(f"[green]💾 Results saved to {path}[/green]")

    @staticmethod
    def load_report(path: str) -> BenchmarkReport:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return BenchmarkReport.from_dict(data)

    @staticmethod
    def compare_reports(report_a: BenchmarkReport, report_b: BenchmarkReport) -> None:
        """Compare two benchmark reports side by side."""
        valid_a = [r for r in report_a.results if not r.error]
        valid_b = [r for r in report_b.results if not r.error]
        if not valid_a or not valid_b:
            console.print("[red]Cannot compare — one or both reports have no data.[/red]")
            return

        def avg(items: list[RoundResult], key: str) -> float:
            vals = [getattr(r, key) for r in items]
            return sum(vals) / len(vals) if vals else 0

        def fmt(before: float, after: float, lower_better: bool = False) -> str:
            if before == 0:
                return "N/A"
            change = (after - before) / before * 100
            icon = "✅" if (change < 0) == lower_better else "⚠️"
            return f"{'+' if change > 0 else ''}{change:.1f}% {icon}"

        label_a = report_a.system_prompt_label or "A"
        label_b = report_b.system_prompt_label or "B"

        table = Table(title=f"📊 Comparison: {label_a} vs {label_b}", header_style="bold cyan")
        table.add_column("Metric", style="bold", width=20)
        table.add_column(label_a, justify="right", width=14)
        table.add_column(label_b, justify="right", width=14)
        table.add_column("Change", justify="right", width=14)

        table.add_row("Avg Gen (t/s)", f"{avg(valid_a, 'gen_speed'):.1f}", f"{avg(valid_b, 'gen_speed'):.1f}", fmt(avg(valid_a, 'gen_speed'), avg(valid_b, 'gen_speed')))
        table.add_row("Avg TTFT (ms)", f"{avg(valid_a, 'ttft_ms'):.0f}", f"{avg(valid_b, 'ttft_ms'):.0f}", fmt(avg(valid_a, 'ttft_ms'), avg(valid_b, 'ttft_ms'), lower_better=True))
        table.add_row("Avg Prefill (t/s)", f"{avg(valid_a, 'prefill_speed'):.1f}", f"{avg(valid_b, 'prefill_speed'):.1f}", fmt(avg(valid_a, 'prefill_speed'), avg(valid_b, 'prefill_speed')))

        mems_a = [r.memory_mb for r in valid_a if r.memory_mb > 0]
        mems_b = [r.memory_mb for r in valid_b if r.memory_mb > 0]
        table.add_row("Peak Memory (MB)", f"{max(mems_a):.0f}" if mems_a else "N/A", f"{max(mems_b):.0f}" if mems_b else "N/A",
                       fmt(max(mems_a) if mems_a else 0, max(mems_b) if mems_b else 0, lower_better=True))

        console.print()
        console.print(table)
        console.print(f"\n  [bold]{label_a}:[/bold] {_make_sparkline([r.gen_speed for r in valid_a])}")
        console.print(f"  [bold]{label_b}:[/bold] {_make_sparkline([r.gen_speed for r in valid_b])}")
        console.print()


def _make_sparkline(values: list[float]) -> str:
    if not values:
        return ""
    blocks = " ▁▂▃▄▅▆▇█"
    mn, mx = min(values), max(values)
    rng = mx - mn if mx != mn else 1
    return "".join(
        blocks[min(len(blocks) - 1, int((v - mn) / rng * (len(blocks) - 1)))]
        for v in values
    )
