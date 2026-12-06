"""GPU detection and selection of the PyTorch build (uv extra).

The CUDA version that matters for compatibility is the *maximum* the NVIDIA
driver supports, which ``nvidia-smi`` prints as ``CUDA Version: X.Y``:

* driver supports CUDA >= 13.0 -> ``cu130`` (Google Colab's own build as of 2026-12)
* driver supports CUDA >= 12.0 -> ``cu126``
* no GPU / older driver        -> error with diagnostics (no silent CPU fallback)

The lock file is never modified; only the extra used with it is chosen.

``python -m oilspill.jobs.gpu`` prints the PyTorch/CUDA/GPU details of the
current environment and exits non-zero if CUDA is unavailable.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass

_CUDA_RE = re.compile(r"CUDA Version:\s*(\d+)\.(\d+)")
_DRIVER_RE = re.compile(r"Driver Version:\s*([\d.]+)")


class GpuUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class GpuInfo:
    names: tuple[str, ...]
    driver_version: str
    max_cuda: tuple[int, int]


def parse_nvidia_smi(header: str, names_csv: str) -> GpuInfo:
    cuda = _CUDA_RE.search(header)
    driver = _DRIVER_RE.search(header)
    if not cuda or not driver:
        raise GpuUnavailable("could not read driver/CUDA version from nvidia-smi output")
    names = tuple(line.strip() for line in names_csv.splitlines() if line.strip())
    if not names:
        raise GpuUnavailable("nvidia-smi lists no GPUs")
    return GpuInfo(names, driver.group(1), (int(cuda.group(1)), int(cuda.group(2))))


def detect_gpu() -> GpuInfo:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        raise GpuUnavailable(
            "nvidia-smi not found: this runtime has no NVIDIA GPU. In Colab choose "
            "Runtime > Change runtime type > a GPU, then reconnect."
        )
    header = subprocess.run([exe], capture_output=True, text=True, timeout=60)
    names = subprocess.run(
        [exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=60
    )
    if header.returncode != 0:
        raise GpuUnavailable(f"nvidia-smi failed: {header.stderr.strip()[:300]}")
    return parse_nvidia_smi(header.stdout, names.stdout)


def choose_extra(info: GpuInfo | None, requested: str = "auto") -> str:
    """Pick the uv extra for ``info``; validate an explicit request against the driver."""
    minimum = {"cu130": (13, 0), "cu126": (12, 0)}
    if requested == "cpu":
        return "cpu"
    if info is None:
        raise GpuUnavailable("no GPU detected; refusing to run GPU jobs on CPU")
    if requested in minimum:
        if info.max_cuda < minimum[requested]:
            raise GpuUnavailable(
                f"{requested} needs a driver supporting CUDA {minimum[requested][0]}.x; "
                f"this driver ({info.driver_version}) supports up to "
                f"{info.max_cuda[0]}.{info.max_cuda[1]}"
            )
        return requested
    if requested != "auto":
        raise ValueError(f"unknown extra {requested!r}")
    if info.max_cuda >= (13, 0):
        return "cu130"
    if info.max_cuda >= (12, 0):
        return "cu126"
    raise GpuUnavailable(
        f"driver {info.driver_version} supports only CUDA {info.max_cuda[0]}.{info.max_cuda[1]}; "
        "the locked PyTorch builds need CUDA >= 12.0"
    )


def check_torch() -> int:
    """Print the environment's PyTorch/CUDA/GPU details; non-zero exit without CUDA."""
    try:
        import torch
    except ImportError:
        print("ERROR: PyTorch is not installed in this environment.", file=sys.stderr)
        return 1
    print(f"python        {sys.version.split()[0]}")
    print(f"torch         {torch.__version__}")
    print(f"torch CUDA    {torch.version.cuda}")
    print(f"cuDNN         {torch.backends.cudnn.version()}")
    available = torch.cuda.is_available()
    print(f"CUDA usable   {available}")
    if not available:
        print(
            "ERROR: torch.cuda.is_available() is False. Check that a GPU runtime is "
            "selected and that the installed extra matches the driver (see nvidia-smi).",
            file=sys.stderr,
        )
        return 1
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"GPU {i}         {p.name}, {p.total_memory / 2**30:.1f} GiB, "
              f"compute capability {p.major}.{p.minor}")
    x = torch.ones(1024, 1024, device="cuda")
    print(f"smoke test    matmul sum = {float((x @ x).sum()):.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(check_torch())
