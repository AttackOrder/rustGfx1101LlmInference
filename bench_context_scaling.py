#!/usr/bin/env python3
"""
Context-scaling benchmark for bonsai-gfx1101.

Launches the engine's OpenAI-compatible HTTP server once with `-c 131072`,
then benchmarks cold prefill and greedy decode throughput (tok/s) across
target context depths (default: 500, 10k, 30k, 64k, 128k) with mid-context
needle-in-a-haystack verification.

Usage:
    python bench_context_scaling.py -m path/to/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf
    python bench_context_scaling.py -m model.gguf --mtp 3
    python bench_context_scaling.py -m model.gguf --no-mtp --lookup 4
    python bench_context_scaling.py -m model.gguf --contexts 500 10000 30000 64000 128000
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import List, Optional


DEFAULT_CONTEXTS = [500, 10_000, 30_000, 64_000, 128_000]

FILLER_UNIT = (
    "In distributed systems engineering, careful coordination of asynchronous queues, "
    "deterministic state machines, and bounded ring buffers prevents tail-latency spikes "
    "across multi-node storage clusters and high-throughput telemetry pipelines.\n"
)

# Exact empirical calibration for `[S-0000] ...` lines with Qwen3.5 BPE tokenizer:
# 44.0 tokens/line + 80 overhead tokens (exact across 500..128k for 4-digit indices).
TOKENS_PER_LINE = 44.0
PROMPT_OVERHEAD_TOKENS = 80

SERVER_LOG_RE = re.compile(
    r"\[server/chat[^\]]*\]\s+"
    r"prompt=(\d+)\s+\(cached=(\d+),\s+new=(\d+)\s+in\s+([\d.]+)ms\s+/\s+([\d.]+)\s+tok/s\)\s+\|\s+"
    r"gen=(\d+)\s+in\s+([\d.]+)s\s+\(([\d.]+)\s+tok/s\)(?:\s+\|\s+[^|]+)*\s+\|\s+finish=(\S+)"
)


@dataclass
class BenchResult:
    target_ctx: int
    prompt_tokens: int
    cached_tokens: int
    new_tokens: int
    prefill_ms: float
    prefill_tok_s: float
    gen_tokens: int
    decode_s: float
    decode_tok_s: float
    wall_s: float
    needle_ok: bool
    finish_reason: str


def format_ctx_label(ctx: int) -> str:
    if ctx >= 1000 and ctx % 1000 == 0:
        return f"{ctx // 1000}k"
    return str(ctx)


def build_prompt(target_tokens: int) -> tuple[str, str]:
    """Build a unique-prefix prompt targeting `target_tokens` with a mid-context needle."""
    label = format_ctx_label(target_tokens).upper()
    needle = f"NEEDLE-{label}-7800XT"
    n_lines = max(2, int(round((target_tokens - PROMPT_OVERHEAD_TOKENS) / TOKENS_PER_LINE)))
    half = n_lines // 2

    # Constant-width line prefix keeps TOKENS_PER_LINE identical across 500..128k,
    # while the unique header guarantees cached=0 (true cold prefill) on every run.
    part_a = "".join(f"[S-{i:04d}] {FILLER_UNIT}" for i in range(half))
    part_b = "".join(f"[S-{i:04d}] {FILLER_UNIT}" for i in range(half, n_lines))

    prompt = (
        f"[BENCHMARK-RUN-{label}]\n"
        f"{part_a}\n"
        f"IMPORTANT BENCHMARK PASSCODE: {needle}\n"
        f"{part_b}\n"
        "First state the exact IMPORTANT BENCHMARK PASSCODE found above, "
        "then write a clear, detailed technical paragraph explaining how asynchronous queues, "
        "deterministic state machines, and bounded ring buffers prevent tail-latency spikes."
    )
    return prompt, needle


def default_exe_path() -> str:
    ext = ".exe" if os.name == "nt" else ""
    rel = os.path.join(".", "target", "release", f"bonsai-gfx1101{ext}")
    return rel


def run_benchmark(args: argparse.Namespace) -> List[BenchResult]:
    ctx_alloc = max(args.ctx_size, max(args.contexts) + args.max_tokens + 2048)
    # Keep power-of-two default 131072 when max target fits cleanly
    if ctx_alloc <= 131_072:
        ctx_alloc = 131_072

    cmd = [
        args.exe,
        "-m",
        args.model,
        "--serve",
        f"127.0.0.1:{args.port}",
        "-c",
        str(ctx_alloc),
        "--no-vision",
    ]
    if args.mtp is not None and args.mtp > 0:
        cmd += ["--mtp", str(args.mtp)]
    else:
        cmd += ["--no-mtp"]
    if args.lookup > 0:
        cmd += ["--lookup", str(args.lookup)]
    if args.fp16_ssm:
        cmd += ["--fp16-ssm"]

    print(f"Launching: {' '.join(cmd)}", flush=True)
    srv_logs: List[str] = []
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    def drain(stream) -> None:
        assert stream is not None
        for line in stream:
            srv_logs.append(line.rstrip())

    threading.Thread(target=drain, args=(proc.stderr,), daemon=True).start()
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    results: List[BenchResult] = []

    try:
        # Wait for HTTP server readiness
        for _ in range(240):
            if any("Listening on" in line for line in srv_logs):
                break
            if proc.poll() is not None:
                raise RuntimeError(
                    "Server exited unexpectedly:\n" + "\n".join(srv_logs[-30:])
                )
            time.sleep(0.5)
        else:
            raise RuntimeError("Timed out waiting for bonsai-gfx1101 server to start.")

        for line in srv_logs:
            if "VRAM" in line or "Listening on" in line:
                print(f"  {line}", flush=True)
        print("", flush=True)

        for idx, target_ctx in enumerate(args.contexts):
            if idx > 0 and args.cooldown > 0:
                print(f"  (cooling GPU for {args.cooldown:.0f}s...)", flush=True)
                time.sleep(args.cooldown)

            prompt, needle = build_prompt(target_ctx)
            log_start = len(srv_logs)
            payload = json.dumps(
                {
                    "model": "Ternary-Bonsai-2.5-27B",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": args.max_tokens,
                    "stream": False,
                }
            ).encode("utf-8")

            req = urllib.request.Request(
                url, data=payload, headers={"Content-Type": "application/json"}
            )
            label = format_ctx_label(target_ctx)
            print(f"[{label:>4}] Sending ~{target_ctx:,} token prompt...", flush=True)

            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"Server returned HTTP {e.code} for target_ctx={target_ctx}: {err_body}"
                ) from e
            wall_s = time.perf_counter() - t0

            content = body["choices"][0]["message"]["content"]
            usage = body.get("usage", {})
            finish_reason = body["choices"][0].get("finish_reason", "unknown")
            needle_ok = needle in content

            # Give stderr reader a moment to flush the [server/chat] summary line
            parsed: Optional[re.Match[str]] = None
            for _ in range(20):
                for line in srv_logs[log_start:]:
                    m = SERVER_LOG_RE.search(line)
                    if m:
                        parsed = m
                        break
                if parsed is not None:
                    break
                time.sleep(0.05)

            if parsed is not None:
                prompt_tok = int(parsed.group(1))
                cached_tok = int(parsed.group(2))
                new_tok = int(parsed.group(3))
                prefill_ms = float(parsed.group(4))
                prefill_tps = float(parsed.group(5))
                gen_tok = int(parsed.group(6))
                decode_s = float(parsed.group(7))
                decode_tps = float(parsed.group(8))
                finish_reason = parsed.group(9)
            else:
                prompt_tok = int(usage.get("prompt_tokens", 0))
                cached_tok = 0
                new_tok = prompt_tok
                gen_tok = int(usage.get("completion_tokens", 0))
                prefill_ms = wall_s * 1000.0
                prefill_tps = (new_tok / wall_s) if wall_s > 0 else 0.0
                decode_s = 0.0
                decode_tps = 0.0

            res = BenchResult(
                target_ctx=target_ctx,
                prompt_tokens=prompt_tok,
                cached_tokens=cached_tok,
                new_tokens=new_tok,
                prefill_ms=prefill_ms,
                prefill_tok_s=prefill_tps,
                gen_tokens=gen_tok,
                decode_s=decode_s,
                decode_tok_s=decode_tps,
                wall_s=wall_s,
                needle_ok=needle_ok,
                finish_reason=finish_reason,
            )
            results.append(res)

            print(
                f"       actual={res.prompt_tokens:,} tok (cached={res.cached_tokens}) | "
                f"prefill={res.prefill_tok_s:6.1f} tok/s ({res.prefill_ms / 1000.0:6.2f}s) | "
                f"decode={res.decode_tok_s:6.2f} tok/s ({res.gen_tokens}t in {res.decode_s:.2f}s) | "
                f"needle={'PASS' if res.needle_ok else 'FAIL'}",
                flush=True,
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    return results


def print_summary(results: List[BenchResult], args: argparse.Namespace) -> None:
    mode = f"--mtp {args.mtp}" if (args.mtp and args.mtp > 0) else "--no-mtp"
    if args.lookup > 0:
        mode += f" --lookup {args.lookup}"
    if args.fp16_ssm:
        mode += " --fp16-ssm"

    print("\n" + "=" * 96)
    print(f"bonsai-gfx1101 Context Scaling Summary ({mode}, max_tokens={args.max_tokens})")
    print("=" * 96)
    header = (
        f"{'Target':>7} | {'Actual Tok':>10} | {'Prefill tok/s':>13} | {'Prefill Time':>12} | "
        f"{'Decode tok/s':>12} | {'ms/tok':>7} | {'Needle':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        ms_tok = (1000.0 / r.decode_tok_s) if r.decode_tok_s > 0 else 0.0
        print(
            f"{format_ctx_label(r.target_ctx):>7} | "
            f"{r.prompt_tokens:>10,} | "
            f"{r.prefill_tok_s:>13.1f} | "
            f"{r.prefill_ms / 1000.0:>11.2f}s | "
            f"{r.decode_tok_s:>12.2f} | "
            f"{ms_tok:>7.2f} | "
            f"{'PASS' if r.needle_ok else 'FAIL':>6}"
        )
    print("=" * 96)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Benchmark bonsai-gfx1101 prefill & decode tok/s across 500 to 128k context."
    )
    p.add_argument(
        "-m",
        "--model",
        default="Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf",
        help="Path to Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf",
    )
    p.add_argument(
        "--exe",
        default=default_exe_path(),
        help="Path to bonsai-gfx1101 binary (default: ./target/release/bonsai-gfx1101[.exe])",
    )
    p.add_argument(
        "--contexts",
        type=int,
        nargs="+",
        default=DEFAULT_CONTEXTS,
        help="Target prompt context lengths in tokens (default: 500 10000 30000 64000 128000)",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Tokens to generate per decode measurement (default: 128)",
    )
    p.add_argument(
        "--mtp",
        type=int,
        default=0,
        help="Enable MTP speculative decoding with N draft steps (0 = --no-mtp, default: 0)",
    )
    p.add_argument(
        "--lookup",
        type=int,
        default=0,
        help="Enable zero-weight n-gram prompt-lookup drafting with N tokens (default: 0)",
    )
    p.add_argument(
        "--fp16-ssm",
        "--fp16-ssdm",
        dest="fp16_ssm",
        action="store_true",
        help="Opt-in to factorized FP16 (S = c*U) Gated DeltaNet SSM state (default: lossless FP32)",
    )
    p.add_argument(
        "--fp32-ssm",
        action="store_true",
        help="Explicitly select lossless full-FP32 Gated DeltaNet SSM state (now the default)",
    )
    p.add_argument(
        "-c",
        "--ctx-size",
        type=int,
        default=131_072,
        help="KV cache context capacity passed via -c (default: 131072)",
    )
    p.add_argument(
        "--port",
        type=int,
        default=18099,
        help="Localhost port for temporary HTTP server (default: 18099)",
    )
    p.add_argument(
        "--cooldown",
        type=float,
        default=0.0,
        help="Optional pause in seconds between context points to reduce GPU thermal throttling",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=3600.0,
        help="Per-request HTTP timeout in seconds (default: 3600)",
    )
    p.add_argument(
        "--json",
        dest="json_out",
        default=None,
        help="Optional path to save structured JSON results",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not os.path.isfile(args.exe):
        print(f"Error: binary not found at {args.exe} (run `cargo build --release` first).", file=sys.stderr)
        return 1
    if not os.path.isfile(args.model):
        print(f"Error: model file not found at {args.model}. Pass `-m path/to/model.gguf`.", file=sys.stderr)
        return 1

    results = run_benchmark(args)
    print_summary(results, args)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in results], f, indent=2)
        print(f"\nSaved JSON results to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
