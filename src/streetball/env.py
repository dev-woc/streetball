"""Environment checks for the GPU stack (M0 acceptance)."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class GpuReport:
    torch_version: str | None
    cuda_available: bool
    device_name: str | None = None
    compute_capability: str | None = None
    vram_gb: float | None = None
    matmul_ok: bool = False

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def gpu_report() -> GpuReport:
    """Probe torch + CUDA and run one small matmul on the device."""
    try:
        import torch
    except ImportError:
        return GpuReport(torch_version=None, cuda_available=False)

    if not torch.cuda.is_available():
        return GpuReport(torch_version=torch.__version__, cuda_available=False)

    props = torch.cuda.get_device_properties(0)
    a = torch.randn(256, 256, device="cuda")
    ok = bool(torch.allclose((a @ torch.eye(256, device="cuda")).cpu(), a.cpu()))
    return GpuReport(
        torch_version=torch.__version__,
        cuda_available=True,
        device_name=props.name,
        compute_capability=f"{props.major}.{props.minor}",
        vram_gb=round(props.total_memory / 1024**3, 1),
        matmul_ok=ok,
    )
