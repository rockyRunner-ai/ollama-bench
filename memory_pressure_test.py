#!/usr/bin/env python3
"""Pure Memory Pressure Test — P=1 fixed, NUM_PARALLEL sweeps.

GPU load is ALWAYS 1 request. Only memory changes:
more NUM_PARALLEL → more KV cache slots pre-allocated → eventually swap.
"""

from __future__ import annotations

import json
import subprocess
import time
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
class MemPressureResult:
    num_parallel: int
    gen_speed: float
    prefill_speed: float
    ttft_ms: float
    total_ms: float
    memory_mb: float
    swap_used_mb: float
    page_outs: int
    error: str = ""


def get_swap_mb() -> float:
    mem = psutil.swap_memory()
    return mem.used / (1024 * 1024)


def get_page_outs() -> int:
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
    try:
        subprocess.run(
            ["launchctl", "setenv", "OLLAMA_NUM_PARALLEL", str(num_parallel)],
            check=True, capture_output=True,
        )
        subprocess.run(
            ["brew", "services", "restart", "ollama"],
            check=True, capture_output=True,
        )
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
        console.print(f"[red]Failed: {e}[/red]")
        return False


def send_single_request(host: str, model: str, num_ctx: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": False,
        "options": {"temperature": 0, "seed": 42, "num_ctx": num_ctx},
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


def run_memory_pressure_test(
    model: str = "qwen2.5-coder:7b",
    num_ctx: int = 32768,
    max_num_parallel: int = 15,
    host: str = "http://localhost:11434",
    output: str | None = None,
) -> list[MemPressureResult]:

    ram_gb = psutil.virtual_memory().total / (1024**3)
    console.print(
        Panel(
            f"[bold]Model:[/bold] {model}\n"
            f"[bold]num_ctx:[/bold] {num_ctx:,}\n"
            f"[bold]Sweep:[/bold] NUM_PARALLEL 1 → {max_num_parallel}\n"
            f"[bold]Active requests:[/bold] always 1 (GPU load constant)\n"
            f"[bold]System RAM:[/bold] {ram_gb:.0f} GB\n"
            f"[bold]Goal:[/bold] Isolate swap-induced slowdown from GPU contention",
            title="[bold red]🧪 Pure Memory Pressure Test[/bold red]",
            border_style="red",
        )
    )

    results: list[MemPressureResult] = []

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("NP", justify="center", width=4)
    table.add_column("Gen t/s", justify="right", width=10)
    table.add_column("Prefill t/s", justify="right", width=12)
    table.add_column("TTFT(ms)", justify="right", width=10)
    table.add_column("Total(ms)", justify="right", width=10)
    table.add_column("Mem(MB)", justify="right", width=9)
    table.add_column("Swap(MB)", justify="right", width=9)
    table.add_column("PgOut", justify="right", width=7)

    for np in range(1, max_num_parallel + 1):
        console.print(f"\n[bold]═══ NUM_PARALLEL={np} ═══[/bold]")

        console.print(f"  [dim]Restarting Ollama...[/dim]", end=" ")
        if not restart_ollama(np):
            console.print("[red]✗ Failed[/red]")
            results.append(MemPressureResult(np, 0, 0, 0, 0, 0, 0, 0, "restart failed"))
            continue
        console.print("[green]✓[/green]")

        # Warm-up: load model + allocate KV cache slots
        console.print(f"  [dim]Loading model ({np} KV slots)...[/dim]", end=" ")
        try:
            send_single_request(host, model, num_ctx)
            console.print("[green]✓[/green]")
        except Exception as e:
            console.print(f"[red]✗ {e}[/red]")
            results.append(MemPressureResult(np, 0, 0, 0, 0, get_ollama_memory_mb(), get_swap_mb(), 0, str(e)))
            continue

        # Measure: send exactly 1 request (GPU load = constant)
        swap_before = get_swap_mb()
        pg_before = get_page_outs()
        mem_before = get_ollama_memory_mb()

        console.print(f"  [dim]Benchmarking (5 runs, 3s cooldown)...[/dim]", end=" ")
        try:
            # Run 5 requests with 3s cooldown for stable measurement
            speeds = []
            prefills = []
            ttfts = []
            totals = []
            for i in range(5):
                if i > 0:
                    time.sleep(3)
                data = send_single_request(host, model, num_ctx)
                ec = data.get("eval_count", 0)
                ed = data.get("eval_duration", 1)
                pec = data.get("prompt_eval_count", 0)
                ped = data.get("prompt_eval_duration", 1)
                td = data.get("total_duration", 0)

                if ed > 0:
                    speeds.append(ec / ed * 1e9)
                if ped > 0:
                    prefills.append(pec / ped * 1e9)
                ttfts.append(ped / 1e6)
                totals.append(td / 1e6)

            gen = sum(speeds) / len(speeds) if speeds else 0
            pf = sum(prefills) / len(prefills) if prefills else 0
            ttft = sum(ttfts) / len(ttfts) if ttfts else 0
            total = sum(totals) / len(totals) if totals else 0

        except Exception as e:
            console.print(f"[red]✗ {e}[/red]")
            results.append(MemPressureResult(np, 0, 0, 0, 0, get_ollama_memory_mb(), get_swap_mb(), 0, str(e)))
            continue

        mem_after = get_ollama_memory_mb()
        swap_after = get_swap_mb()
        pg_after = get_page_outs()

        r = MemPressureResult(
            num_parallel=np,
            gen_speed=round(gen, 2),
            prefill_speed=round(pf, 2),
            ttft_ms=round(ttft, 1),
            total_ms=round(total, 1),
            memory_mb=round(max(mem_before, mem_after), 1),
            swap_used_mb=round(swap_after, 1),
            page_outs=pg_after - pg_before,
        )
        results.append(r)

        # Color
        baseline = results[0].gen_speed if results[0].gen_speed > 0 else gen
        ratio = gen / baseline if baseline > 0 else 1
        color = "green" if ratio > 0.9 else "yellow" if ratio > 0.5 else "red"
        swap_color = "red" if r.page_outs > 0 else "green"

        table.add_row(
            str(np),
            f"[{color}]{gen:.1f}[/{color}]",
            f"{pf:.1f}",
            f"{ttft:.0f}",
            f"{total:.0f}",
            f"{r.memory_mb:.0f}",
            f"[{swap_color}]{swap_after:.0f}[/{swap_color}]",
            f"[{swap_color}]{r.page_outs}[/{swap_color}]",
        )
        console.print(
            f"[{color}]{gen:.1f} t/s[/{color}] | "
            f"Mem: {r.memory_mb:.0f} MB | "
            f"Swap: [{swap_color}]{swap_after:.0f} MB (+{r.page_outs} pg)[/{swap_color}]"
        )

        if gen < 0.5 and np > 1:
            console.print("[red bold]  ⛔ Model unresponsive — stopping[/red bold]")
            break

    console.print()
    console.print(table)
    _print_summary(results)

    if output:
        data = {
            "model": model, "num_ctx": num_ctx,
            "max_num_parallel": max_num_parallel,
            "timestamp": datetime.now().isoformat(),
            "system_ram_gb": ram_gb,
            "results": [asdict(r) for r in results],
        }
        Path(output).write_text(json.dumps(data, indent=2), encoding="utf-8")
        console.print(f"[green]💾 Saved to {output}[/green]")

    console.print("\n[dim]Restoring NUM_PARALLEL=1...[/dim]")
    restart_ollama(1)
    return results


def _spark(vals: list[float]) -> str:
    if not vals:
        return ""
    blocks = " ▁▂▃▄▅▆▇█"
    mn, mx = min(vals), max(vals)
    rng = mx - mn if mx != mn else 1
    return "".join(
        blocks[min(len(blocks) - 1, int((v - mn) / rng * (len(blocks) - 1)))]
        for v in vals
    )


def _print_summary(results: list[MemPressureResult]) -> None:
    valid = [r for r in results if r.gen_speed > 0]
    if not valid:
        return

    first = valid[0]
    speeds = [r.gen_speed for r in valid]
    mems = [r.memory_mb for r in valid]
    swaps = [r.swap_used_mb for r in valid]

    cliff = None
    for r in valid:
        if r.page_outs > 100:
            cliff = r.num_parallel
            break

    speed_cliff = None
    for r in valid:
        if first.gen_speed > 0 and r.gen_speed / first.gen_speed < 0.7:
            speed_cliff = r.num_parallel
            break

    msg = ""
    if cliff:
        msg += f"[red]⚠ Heavy swap at NP={cliff}[/red]\n"
    if speed_cliff:
        msg += f"[red]⚠ Speed cliff at NP={speed_cliff} (<70% baseline)[/red]\n"
    if not cliff and not speed_cliff:
        msg = "[green]✓ No cliff detected[/green]\n"

    console.print(
        Panel(
            f"[bold]Baseline (NP=1):[/bold] {first.gen_speed:.1f} t/s | Mem: {first.memory_mb:.0f} MB\n"
            f"[bold]Memory:[/bold] {mems[0]:.0f} → {mems[-1]:.0f} MB (+{mems[-1]-mems[0]:.0f} MB)\n"
            f"[bold]Swap:[/bold] {swaps[0]:.0f} → {swaps[-1]:.0f} MB\n"
            f"{msg}"
            f"[bold]Gen Speed:[/bold] {_spark(speeds)}\n"
            f"[bold]Memory:[/bold]    {_spark(mems)}\n"
            f"[bold]Swap:[/bold]      {_spark(swaps)}",
            title="[bold red]📊 Memory Pressure Summary[/bold red]",
            border_style="red",
        )
    )


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Pure memory pressure test")
    p.add_argument("--model", default="qwen2.5-coder:7b")
    p.add_argument("--num-ctx", type=int, default=32768)
    p.add_argument("--max-np", type=int, default=15)
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--output", default=None)
    args = p.parse_args()

    run_memory_pressure_test(
        model=args.model,
        num_ctx=args.num_ctx,
        max_num_parallel=args.max_np,
        host=args.host,
        output=args.output,
    )
