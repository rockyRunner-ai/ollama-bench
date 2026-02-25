#!/usr/bin/env python3
"""Memory Swap Stress Test — find the swap-induced performance cliff.

Uses a small model + large num_ctx + increasing OLLAMA_NUM_PARALLEL
to isolate memory pressure from GPU compute contention.

Each step:
1. Restart Ollama with OLLAMA_NUM_PARALLEL=N
2. Warm up (triggers model load + KV cache allocation)
3. Fire N parallel requests
4. Record gen speed, throughput, memory, swap activity
5. Repeat with N+1
"""

from __future__ import annotations

import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

import httpx
import psutil
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

PROMPT = (
    "Write a Python function that validates an email address using regex. "
    "Include type hints, error handling, docstring, and 3 example test cases."
)


@dataclass
class StressResult:
    parallelism: int
    avg_gen_speed: float
    total_throughput: float
    avg_ttft_ms: float
    wall_time_ms: float
    memory_mb: float
    swap_used_mb: float
    page_outs: int
    errors: int


def get_swap_mb() -> float:
    """Get current swap usage in MB."""
    mem = psutil.swap_memory()
    return mem.used / (1024 * 1024)


def get_page_outs() -> int:
    """Get cumulative page-outs from vm_stat."""
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
        for line in out.splitlines():
            if "Pageouts" in line:
                return int(line.split(":")[1].strip().rstrip("."))
    except Exception:
        pass
    return 0


def get_ollama_memory_mb() -> float:
    total_rss = 0.0
    for proc in psutil.process_iter(["name", "cmdline"]):
        try:
            name = (proc.info.get("name") or "").lower()
            cmdline = " ".join(proc.info.get("cmdline") or []).lower()
            if "ollama" in name or "ollama" in cmdline:
                total_rss += proc.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return total_rss / (1024 * 1024)


def restart_ollama(num_parallel: int) -> bool:
    """Restart Ollama with given NUM_PARALLEL."""
    try:
        subprocess.run(
            ["launchctl", "setenv", "OLLAMA_NUM_PARALLEL", str(num_parallel)],
            check=True, capture_output=True,
        )
        subprocess.run(
            ["brew", "services", "restart", "ollama"],
            check=True, capture_output=True,
        )
        # Wait for Ollama to come up
        for _ in range(30):
            time.sleep(2)
            try:
                r = httpx.get("http://localhost:11434/api/version", timeout=3)
                if r.status_code == 200:
                    return True
            except Exception:
                continue
        return False
    except Exception as e:
        console.print(f"[red]Failed to restart Ollama: {e}[/red]")
        return False


def send_request(host: str, model: str, num_ctx: int) -> dict:
    """Send a single request with specific num_ctx."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": False,
        "options": {
            "temperature": 0,
            "seed": 42,
            "num_ctx": num_ctx,
        },
    }
    client = httpx.Client(
        base_url=host,
        timeout=httpx.Timeout(connect=10.0, read=600.0, write=10.0, pool=10.0),
    )
    try:
        resp = client.post("/api/chat", json=payload)
        resp.raise_for_status()
        return resp.json()
    finally:
        client.close()


def run_stress_test(
    model: str = "qwen2.5-coder:7b",
    num_ctx: int = 32768,
    max_parallel: int = 16,
    host: str = "http://localhost:11434",
    output: str | None = None,
) -> list[StressResult]:
    """Run the full memory stress test sweep."""

    console.print(
        Panel(
            f"[bold]Model:[/bold] {model}\n"
            f"[bold]num_ctx:[/bold] {num_ctx:,}\n"
            f"[bold]Sweep:[/bold] P=1 → P={max_parallel}\n"
            f"[bold]System RAM:[/bold] {psutil.virtual_memory().total / (1024**3):.0f} GB\n"
            f"[bold]Goal:[/bold] Find swap-induced performance cliff",
            title="[bold red]🔥 Memory Swap Stress Test[/bold red]",
            border_style="red",
        )
    )

    results: list[StressResult] = []

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("P", justify="center", width=4)
    table.add_column("Gen t/s", justify="right", width=10)
    table.add_column("Throughput", justify="right", width=12)
    table.add_column("TTFT(ms)", justify="right", width=10)
    table.add_column("Wall(ms)", justify="right", width=10)
    table.add_column("Mem(MB)", justify="right", width=9)
    table.add_column("Swap(MB)", justify="right", width=9)
    table.add_column("PgOut", justify="right", width=7)
    table.add_column("Err", justify="right", width=4)

    for p in range(1, max_parallel + 1):
        console.print(f"\n[bold]═══ P={p} ═══[/bold]")

        # Restart Ollama with this parallelism
        console.print(f"  [dim]Restarting Ollama (NUM_PARALLEL={p})...[/dim]", end=" ")
        if not restart_ollama(p):
            console.print("[red]✗ Failed to restart[/red]")
            results.append(StressResult(p, 0, 0, 0, 0, 0, 0, 0, 1))
            continue
        console.print("[green]✓[/green]")

        # Warm-up: load model with specified num_ctx
        console.print(f"  [dim]Warming up (loading model + KV cache)...[/dim]", end=" ")
        try:
            send_request(host, model, num_ctx)
            console.print("[green]✓[/green]")
        except Exception as e:
            console.print(f"[red]✗ Warm-up failed: {e}[/red]")
            results.append(StressResult(p, 0, 0, 0, 0, get_ollama_memory_mb(), get_swap_mb(), 0, 1))
            continue

        # Measure baseline swap and page-outs
        swap_before = get_swap_mb()
        page_outs_before = get_page_outs()
        mem_before = get_ollama_memory_mb()

        # Fire P parallel requests
        console.print(f"  [dim]Sending {p} parallel requests...[/dim]", end=" ")
        wall_start = time.perf_counter()

        request_results: list[dict] = []
        errors = 0

        with ThreadPoolExecutor(max_workers=p) as pool:
            futures = [
                pool.submit(send_request, host, model, num_ctx)
                for _ in range(p)
            ]
            for fut in as_completed(futures):
                try:
                    request_results.append(fut.result())
                except Exception:
                    errors += 1

        wall_ms = (time.perf_counter() - wall_start) * 1000
        mem_after = get_ollama_memory_mb()
        swap_after = get_swap_mb()
        page_outs_after = get_page_outs()

        # Extract metrics
        gen_speeds = []
        ttfts = []
        total_output_tokens = 0

        for data in request_results:
            eval_count = data.get("eval_count", 0)
            eval_duration = data.get("eval_duration", 1)
            prompt_eval_duration = data.get("prompt_eval_duration", 1)

            if eval_duration > 0:
                gen_speeds.append(eval_count / eval_duration * 1e9)
            ttfts.append(prompt_eval_duration / 1e6)
            total_output_tokens += eval_count

        avg_gen = sum(gen_speeds) / len(gen_speeds) if gen_speeds else 0
        throughput = total_output_tokens / (wall_ms / 1000) if wall_ms > 0 else 0
        avg_ttft = sum(ttfts) / len(ttfts) if ttfts else 0
        memory = max(mem_before, mem_after)
        swap_delta = swap_after - swap_before
        page_out_delta = page_outs_after - page_outs_before

        sr = StressResult(
            parallelism=p,
            avg_gen_speed=round(avg_gen, 2),
            total_throughput=round(throughput, 2),
            avg_ttft_ms=round(avg_ttft, 1),
            wall_time_ms=round(wall_ms, 1),
            memory_mb=round(memory, 1),
            swap_used_mb=round(swap_after, 1),
            page_outs=page_out_delta,
            errors=errors,
        )
        results.append(sr)

        # Color coding
        if results[0].avg_gen_speed > 0 and avg_gen > 0:
            ratio = avg_gen / results[0].avg_gen_speed
            color = "green" if ratio > 0.8 else "yellow" if ratio > 0.5 else "red"
        else:
            color = "red"

        swap_color = "red" if page_out_delta > 0 else "green"

        table.add_row(
            str(p),
            f"[{color}]{avg_gen:.1f}[/{color}]",
            f"{throughput:.1f}",
            f"{avg_ttft:.0f}",
            f"{wall_ms:.0f}",
            f"{memory:.0f}",
            f"[{swap_color}]{swap_after:.0f}[/{swap_color}]",
            f"[{swap_color}]{page_out_delta}[/{swap_color}]",
            f"[red]{errors}[/red]" if errors else "0",
        )

        console.print(
            f"[{color}]{avg_gen:.1f} t/s[/{color}] | "
            f"Throughput: {throughput:.1f} | "
            f"Mem: {memory:.0f} MB | "
            f"Swap: [{swap_color}]{swap_after:.0f} MB (+{page_out_delta} pg)[/{swap_color}]"
        )

        # If warm-up failed OR speed dropped to near zero, stop
        if avg_gen < 1 and p > 1:
            console.print("[red bold]  ⛔ Model unresponsive — stopping sweep[/red bold]")
            break

    # Print final table
    console.print()
    console.print(table)

    # Print summary
    _print_stress_summary(results)

    # Save results
    if output:
        data = {
            "model": model,
            "num_ctx": num_ctx,
            "max_parallel": max_parallel,
            "timestamp": datetime.now().isoformat(),
            "system_ram_gb": psutil.virtual_memory().total / (1024**3),
            "results": [asdict(r) for r in results],
        }
        Path(output).write_text(json.dumps(data, indent=2), encoding="utf-8")
        console.print(f"[green]💾 Results saved to {output}[/green]")

    # Restore Ollama to normal
    console.print("\n[dim]Restoring Ollama to NUM_PARALLEL=1...[/dim]")
    restart_ollama(1)

    return results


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


def _print_stress_summary(results: list[StressResult]) -> None:
    valid = [r for r in results if r.avg_gen_speed > 0]
    if not valid:
        console.print("[red]No successful results.[/red]")
        return

    first = valid[0]
    speeds = [r.avg_gen_speed for r in valid]
    throughputs = [r.total_throughput for r in valid]
    mems = [r.memory_mb for r in valid]
    swaps = [r.swap_used_mb for r in valid]

    # Find swap cliff
    cliff_p = None
    for r in valid:
        if r.page_outs > 0 and cliff_p is None:
            cliff_p = r.parallelism

    # Find speed cliff
    speed_cliff = None
    for r in valid:
        if first.avg_gen_speed > 0 and r.avg_gen_speed / first.avg_gen_speed < 0.5:
            speed_cliff = r.parallelism
            break

    peak_tp = max(valid, key=lambda r: r.total_throughput)

    cliff_msg = ""
    if cliff_p:
        cliff_msg += f"[red]⚠ Swap detected at P={cliff_p}[/red]\n"
    if speed_cliff:
        cliff_msg += f"[red]⚠ Speed cliff at P={speed_cliff} (<50% of baseline)[/red]\n"
    if not cliff_p and not speed_cliff:
        cliff_msg = "[green]✓ No cliff detected in this range[/green]\n"

    console.print(
        Panel(
            f"[bold]Baseline (P=1):[/bold] {first.avg_gen_speed:.1f} t/s | "
            f"Mem: {first.memory_mb:.0f} MB\n"
            f"[bold]Peak Throughput:[/bold] P={peak_tp.parallelism} → "
            f"{peak_tp.total_throughput:.1f} t/s\n"
            f"[bold]Memory:[/bold] {mems[0]:.0f} → {mems[-1]:.0f} MB "
            f"(+{mems[-1] - mems[0]:.0f} MB)\n"
            f"[bold]Swap:[/bold] {swaps[0]:.0f} → {swaps[-1]:.0f} MB\n"
            f"{cliff_msg}"
            f"[bold]Gen Speed:[/bold]  {_make_sparkline(speeds)}\n"
            f"[bold]Throughput:[/bold] {_make_sparkline(throughputs)}\n"
            f"[bold]Memory:[/bold]     {_make_sparkline(mems)}\n"
            f"[bold]Swap:[/bold]       {_make_sparkline(swaps)}",
            title="[bold red]📊 Memory Stress Test Summary[/bold red]",
            border_style="red",
        )
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Memory swap stress test for Ollama",
    )
    parser.add_argument("--model", default="qwen2.5-coder:7b")
    parser.add_argument("--num-ctx", type=int, default=32768)
    parser.add_argument("--max-parallel", type=int, default=16)
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--output", default=None)

    args = parser.parse_args()

    run_stress_test(
        model=args.model,
        num_ctx=args.num_ctx,
        max_parallel=args.max_parallel,
        host=args.host,
        output=args.output,
    )


if __name__ == "__main__":
    main()
