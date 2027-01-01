#!/usr/bin/env sh
# qw3n-rs installer — zero-dependency pure-Rust Qwen inference engine
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/elvin-mark/qw3n-rs/master/install.sh | sh
#
# Environment variables:
#   QW3N_INSTALL_DIR   Destination directory (default: $HOME/.local/bin)
#   QW3N_VERSION       Release tag or "latest" (default: latest)
#   QW3N_FROM_SOURCE   Set to 1 to force building from source via cargo
#   QW3N_REPO          GitHub repo (default: elvin-mark/qw3n-rs)

set -eu

REPO="${QW3N_REPO:-elvin-mark/qw3n-rs}"
INSTALL_DIR="${QW3N_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${QW3N_VERSION:-latest}"
FROM_SOURCE="${QW3N_FROM_SOURCE:-0}"

say() { printf 'qw3n-install: %s\n' "$*"; }
err() { printf 'qw3n-install: error: %s\n' "$*" >&2; exit 1; }

need_cmd() {
    command -v "$1" >/dev/null 2>&1 || err "required command '$1' not found"
}

detect_target() {
    os="$(uname -s)"
    arch="$(uname -m)"
    case "$os" in
        Linux)  os_part="unknown-linux-gnu" ;;
        Darwin) os_part="apple-darwin" ;;
        *)      err "unsupported OS: $os" ;;
    esac
    case "$arch" in
        x86_64|amd64)   arch_part="x86_64" ;;
        aarch64|arm64)  arch_part="aarch64" ;;
        *)              err "unsupported architecture: $arch" ;;
    esac
    printf '%s-%s' "$arch_part" "$os_part"
}

install_prebuilt() {
    target="$1"
    tmpdir="$2"
    if [ "$VERSION" = "latest" ]; then
        url="https://github.com/${REPO}/releases/latest/download/qw3n-${target}.tar.gz"
    else
        url="https://github.com/${REPO}/releases/download/${VERSION}/qw3n-${target}.tar.gz"
    fi
    say "Checking prebuilt binary for ${target}..."
    if curl --proto '=https' --tlsv1.2 -fsSL -o "${tmpdir}/qw3n.tar.gz" "$url" 2>/dev/null; then
        tar -xzf "${tmpdir}/qw3n.tar.gz" -C "$tmpdir"
        if [ -f "${tmpdir}/qw3n" ]; then
            mkdir -p "$INSTALL_DIR"
            mv "${tmpdir}/qw3n" "${INSTALL_DIR}/qw3n"
            chmod +x "${INSTALL_DIR}/qw3n"
            return 0
        fi
    fi
    return 1
}

install_from_source() {
    tmpdir="$1"
    need_cmd git
    if ! command -v cargo >/dev/null 2>&1; then
        err "'cargo' not found. Install Rust first: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
    fi

    say "Building qw3n from source (https://github.com/${REPO}.git)..."
    git clone --depth 1 "https://github.com/${REPO}.git" "${tmpdir}/src"
    (
        cd "${tmpdir}/src"
        cargo build --release --bin qw3n
    )
    mkdir -p "$INSTALL_DIR"
    cp "${tmpdir}/src/target/release/qw3n" "${INSTALL_DIR}/qw3n"
    chmod +x "${INSTALL_DIR}/qw3n"
}

main() {
    need_cmd curl
    target="$(detect_target)"
    tmpdir="$(mktemp -d)"
    trap 'rm -rf "$tmpdir"' EXIT INT TERM

    if [ "$FROM_SOURCE" != "1" ] && install_prebuilt "$target" "$tmpdir"; then
        say "Installed prebuilt qw3n (${target}) to ${INSTALL_DIR}/qw3n"
    else
        if [ "$FROM_SOURCE" != "1" ]; then
            say "No prebuilt binary found for ${target}; falling back to source build..."
        fi
        install_from_source "$tmpdir"
        say "Installed qw3n to ${INSTALL_DIR}/qw3n"
    fi

    case ":${PATH}:" in
        *":${INSTALL_DIR}:"*) ;;
        *)
            say "Add ${INSTALL_DIR} to your PATH:"
            printf '  export PATH="%s:$PATH"\n' "$INSTALL_DIR"
            ;;
    esac

    say "Done! Try: qw3n run --model qwen3-0.6b --prompt \"Hello!\""
}

main "$@"
