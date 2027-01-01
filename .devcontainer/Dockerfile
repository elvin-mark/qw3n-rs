FROM rust:bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    glslang-tools \
    libvulkan-dev \
    vulkan-tools \
    python3 \
    python3-pip \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

RUN rustup component add rustfmt clippy

ENV QW3N_CACHE_DIR=/workspaces/qw3n/.cache/qw3n
