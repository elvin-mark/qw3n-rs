# syntax=docker/dockerfile:1

# ============================================================================
# Stage 1: Build pure-Rust `qw3n` binary + compile Vulkan SPIR-V shaders
# ============================================================================
FROM rust:bookworm AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    glslang-tools \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Cargo.toml Cargo.lock build.rs ./
COPY shaders ./shaders
COPY src ./src
COPY tests ./tests

RUN cargo build --release --bin qw3n \
    && strip /src/target/release/qw3n

# ============================================================================
# Stage 2a: Minimal CPU + Vulkan runtime (`docker build --target runtime-cpu`)
# ============================================================================
FROM debian:bookworm-slim AS runtime-cpu

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    libvulkan1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 -s /bin/bash qw3n \
    && mkdir -p /cache/qw3n \
    && chown -R qw3n:qw3n /cache

COPY --from=builder /src/target/release/qw3n /usr/local/bin/qw3n

USER qw3n
ENV QW3N_CACHE_DIR=/cache/qw3n
VOLUME ["/cache/qw3n"]

ENTRYPOINT ["qw3n"]
CMD ["--help"]

# ============================================================================
# Stage 2b: Default CUDA + CPU runtime (dlopen libcuda.so.1 + libnvrtc.so)
# Automatically falls back to CPU if no NVIDIA GPU is attached.
# ============================================================================
FROM nvidia/cuda:12.4.1-base-ubuntu22.04 AS runtime-cuda

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    cuda-nvrtc-12-4 \
    libvulkan1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 -s /bin/bash qw3n \
    && mkdir -p /cache/qw3n \
    && chown -R qw3n:qw3n /cache

COPY --from=builder /src/target/release/qw3n /usr/local/bin/qw3n

USER qw3n
ENV QW3N_CACHE_DIR=/cache/qw3n \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
VOLUME ["/cache/qw3n"]

ENTRYPOINT ["qw3n"]
CMD ["--help"]
