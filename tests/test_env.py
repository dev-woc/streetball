import pytest

from streetball.cli import main
from streetball.env import gpu_report


def test_report_is_serializable() -> None:
    d = gpu_report().as_dict()
    assert set(d) >= {"torch_version", "cuda_available"}


@pytest.mark.gpu
def test_cuda_works() -> None:
    pytest.importorskip("torch")
    report = gpu_report()
    if not report.cuda_available:
        pytest.skip("no CUDA device")
    assert report.matmul_ok
    assert main(["doctor"]) == 0
