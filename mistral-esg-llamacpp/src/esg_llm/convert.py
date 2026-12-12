"""HF checkpoint -> F16 GGUF (convert_hf_to_gguf.py) -> Q8_0 / Q4_K_M (llama-quantize).

Usage:
  python -m esg_llm.convert --hf-dir outputs/<run>/merged --name ft --out models/gguf
  python -m esg_llm.convert --hf-repo Qwen/Qwen2.5-0.5B-Instruct --revision <sha> --name base \
      --quants   # base model, F16 only
Writes <out>/<name>-<TYPE>.gguf and a manifest with sizes, sha256 and the llama.cpp commit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LLAMACPP = Path(os.environ.get("LLAMACPP_DIR", ROOT / "third_party" / "llama.cpp"))
SUPPORTED_QUANTS = ("Q8_0", "Q4_K_M", "Q5_K_M", "Q6_K", "Q4_0")
GGUF_MAGIC = b"GGUF"


class ConversionError(RuntimeError):
    pass


@dataclass(frozen=True)
class LlamaCpp:
    root: Path

    @property
    def convert_script(self) -> Path:
        return self.root / "convert_hf_to_gguf.py"

    def bin(self, name: str) -> Path:
        return self.root / "build" / "bin" / name

    def check(self, *binaries: str) -> None:
        missing = [str(p) for p in (self.convert_script, *map(self.bin, binaries)) if not p.exists()]
        if missing:
            raise ConversionError(
                "llama.cpp not built; run scripts/build_llamacpp.sh. Missing: " + ", ".join(missing)
            )

    def commit(self) -> str | None:
        try:
            return subprocess.run(
                ["git", "-C", str(self.root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None


def gguf_path(out_dir: Path, name: str, qtype: str) -> Path:
    return out_dir / f"{name}-{qtype}.gguf"


def convert_cmd(llama: LlamaCpp, hf_dir: Path, outfile: Path, outtype: str = "f16") -> list[str]:
    return [
        sys.executable,
        str(llama.convert_script),
        str(hf_dir),
        "--outtype",
        outtype,
        "--outfile",
        str(outfile),
    ]


def quantize_cmd(llama: LlamaCpp, src: Path, dst: Path, qtype: str, threads: int | None = None) -> list[str]:
    if qtype not in SUPPORTED_QUANTS:
        raise ValueError(f"unsupported quant type {qtype!r}; choose from {SUPPORTED_QUANTS}")
    cmd = [str(llama.bin("llama-quantize")), str(src), str(dst), qtype]
    if threads:
        cmd.append(str(threads))
    return cmd


def validate_gguf(path: Path) -> dict:
    """Cheap structural check: magic bytes + version, then metadata via gguf-py if available."""
    with path.open("rb") as f:
        head = f.read(8)
    if len(head) < 8 or head[:4] != GGUF_MAGIC:
        raise ConversionError(f"{path} is not a GGUF file")
    info: dict = {"version": int.from_bytes(head[4:8], "little")}
    try:
        from gguf import GGUFReader
    except ImportError:
        return info
    reader = GGUFReader(str(path))
    fields = reader.fields

    def scalar(key: str):
        fld = fields.get(key)
        if fld is None:
            return None
        val = fld.parts[fld.data[0]]
        return bytes(val).decode() if fld.types and fld.types[0].name == "STRING" else val.tolist()[0]

    info.update(
        architecture=scalar("general.architecture"),
        file_type=scalar("general.file_type"),
        tensors=len(reader.tensors),
    )
    return info


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while data := f.read(chunk):
            h.update(data)
    return h.hexdigest()


def _run(cmd: list[str]) -> float:
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-15:])
        raise ConversionError(f"command failed ({proc.returncode}): {' '.join(cmd[:3])} ...\n{tail}")
    return time.perf_counter() - start


def convert(
    hf_dir: Path, name: str, out_dir: Path, quants: list[str], llama: LlamaCpp, force: bool = False
) -> dict:
    llama.check("llama-quantize")
    if not (hf_dir / "config.json").exists():
        raise ConversionError(f"{hf_dir} has no config.json; is it a HF checkpoint?")
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    f16 = gguf_path(out_dir, name, "F16")
    secs = _run(convert_cmd(llama, hf_dir, f16)) if force or not f16.exists() else None
    results["F16"] = {"path": str(f16), "seconds": secs}
    for q in quants:
        dst = gguf_path(out_dir, name, q)
        secs = _run(quantize_cmd(llama, f16, dst, q)) if force or not dst.exists() else None
        results[q] = {"path": str(dst), "seconds": secs}
    for r in results.values():
        p = Path(r["path"])
        r.update(bytes=p.stat().st_size, sha256=sha256(p), **validate_gguf(p))
    manifest = {"name": name, "source": str(hf_dir), "llama_cpp_commit": llama.commit(), "files": results}
    (out_dir / f"{name}-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Convert HF model to GGUF and quantize")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf-dir", type=Path)
    src.add_argument("--hf-repo", help="download a HF repo snapshot (e.g. the base model)")
    ap.add_argument("--revision")
    ap.add_argument("--name", required=True, help="file prefix, e.g. ft or base")
    ap.add_argument("--out", type=Path, default=Path("models/gguf"))
    ap.add_argument("--quants", nargs="*", default=["Q8_0", "Q4_K_M"])
    ap.add_argument("--llama-cpp", type=Path, default=DEFAULT_LLAMACPP)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    hf_dir = args.hf_dir
    if args.hf_repo:
        from huggingface_hub import snapshot_download

        hf_dir = Path(
            snapshot_download(
                args.hf_repo,
                revision=args.revision,
                allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"],
            )
        )
    manifest = convert(hf_dir, args.name, args.out, args.quants, LlamaCpp(args.llama_cpp), args.force)
    print(
        json.dumps(
            {q: {k: v for k, v in r.items() if k != "sha256"} for q, r in manifest["files"].items()}, indent=2
        )
    )


if __name__ == "__main__":
    main()
