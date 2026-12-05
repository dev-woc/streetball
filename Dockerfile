# Run with the NVIDIA Container Toolkit:
#   docker build -t streetball .
#   docker run --rm --gpus all streetball
# torch wheels bundle CUDA runtime libs; the toolkit injects the host driver.
FROM nvidia/cuda:12.6.3-base-ubuntu24.04

COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /uvx /bin/
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=/opt/python
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --locked --no-install-project --no-group dev
COPY src ./src
RUN uv sync --locked --no-group dev

CMD ["uv", "run", "--no-sync", "streetball", "doctor"]
