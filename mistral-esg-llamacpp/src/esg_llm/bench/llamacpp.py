"""Thin wrappers around llama.cpp binaries: llama-bench, llama-perplexity, llama-server."""

from __future__ import annotations

import json
import re
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import psutil

from esg_llm.convert import LlamaCpp

PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)")


def run_llama_bench(
    llama: LlamaCpp,
    model: Path,
    threads: int,
    n_prompt: int = 512,
    n_gen: int = 128,
    reps: int = 3,
    ngl: int = 0,
) -> dict:
    cmd = [
        str(llama.bin("llama-bench")),
        "-m",
        str(model),
        "-p",
        str(n_prompt),
        "-n",
        str(n_gen),
        "-r",
        str(reps),
        "-t",
        str(threads),
        "-ngl",
        str(ngl),
        "-o",
        "json",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return parse_llama_bench(out)


def parse_llama_bench(stdout: str) -> dict:
    rows = json.loads(stdout)
    res: dict = {}
    for r in rows:
        kind = "pp" if r.get("n_prompt", 0) > 0 and r.get("n_gen", 0) == 0 else "tg"
        res[f"{kind}_tps"] = r["avg_ts"]
        res[f"{kind}_tps_std"] = r.get("stddev_ts")
        res["backend"] = r.get("backends") or r.get("backend")
        res["cpu"] = r.get("cpu_info")
        res["gpu"] = r.get("gpu_info") or None
        res["threads"] = r.get("n_threads")
        res["n_gpu_layers"] = r.get("n_gpu_layers")
    return res


def parse_perplexity(output: str) -> tuple[float, float]:
    m = PPL_RE.search(output)
    if not m:
        raise ValueError("no 'Final estimate: PPL' line in llama-perplexity output")
    return float(m.group(1)), float(m.group(2))


def run_perplexity(
    llama: LlamaCpp, model: Path, text_file: Path, threads: int, ctx: int = 512, ngl: int = 0
) -> dict:
    cmd = [
        str(llama.bin("llama-perplexity")),
        "-m",
        str(model),
        "-f",
        str(text_file),
        "-c",
        str(ctx),
        "-t",
        str(threads),
        "-ngl",
        str(ngl),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    ppl, err = parse_perplexity(proc.stdout + proc.stderr)
    return {"ppl": ppl, "ppl_err": err, "ppl_ctx": ctx}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@dataclass
class RssMonitor:
    pid: int
    interval: float = 0.05
    peak_bytes: int = 0
    _stop: threading.Event = field(default_factory=threading.Event)

    def _loop(self) -> None:
        proc = psutil.Process(self.pid)
        while not self._stop.is_set():
            try:
                self.peak_bytes = max(self.peak_bytes, proc.memory_info().rss)
            except psutil.Error:
                return
            time.sleep(self.interval)

    def __enter__(self) -> RssMonitor:
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._t.join(timeout=2)


@dataclass
class Server:
    base_url: str
    process: subprocess.Popen
    rss: RssMonitor


@contextmanager
def llama_server(
    llama: LlamaCpp,
    model: Path,
    threads: int,
    ctx: int = 2048,
    ngl: int = 0,
    alias: str = "esg",
    timeout: float = 120.0,
    extra: list[str] | None = None,
) -> Iterator[Server]:
    port = free_port()
    cmd = [
        str(llama.bin("llama-server")),
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(ctx),
        "-t",
        str(threads),
        "-ngl",
        str(ngl),
        "--alias",
        alias,
        "-np",
        "1",
        "--no-webui",
        *(extra or []),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    try:
        with RssMonitor(proc.pid) as rss:
            deadline = time.monotonic() + timeout
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited with {proc.returncode}")
                try:
                    if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("llama-server did not become healthy")
                time.sleep(0.25)
            yield Server(url, proc, rss)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def chat(
    client: httpx.Client,
    base_url: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float = 0.0,
    **extra,
) -> tuple[str, dict, float]:
    """POST /v1/chat/completions; returns (text, usage, wall seconds)."""
    body = {
        "model": "esg",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        **extra,
    }
    t0 = time.perf_counter()
    r = client.post(f"{base_url}/v1/chat/completions", json=body)
    dt = time.perf_counter() - t0
    r.raise_for_status()
    j = r.json()
    return j["choices"][0]["message"]["content"] or "", j.get("usage", {}), dt
