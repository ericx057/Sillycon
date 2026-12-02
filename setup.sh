#!/usr/bin/env bash
# Sillycon - Metal-native LLM inference engine for Apple Silicon.
# Copyright (C) 2026 Eric Xu
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$REPO_DIR/build"
BUILD_TYPE="Release"
RUN_TESTS=1
INSTALL_GLOBAL=1
INSTALL_ONLY=0
UNINSTALL=0
BIN_DIR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --debug)
            BUILD_TYPE="Debug"
            shift
            ;;
        --no-test)
            RUN_TESTS=0
            shift
            ;;
        --no-install)
            INSTALL_GLOBAL=0
            shift
            ;;
        --install-only)
            INSTALL_ONLY=1
            shift
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        --bin-dir)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo "Error: --bin-dir requires a directory path" >&2
                exit 1
            fi
            BIN_DIR="$2"
            shift 2
            ;;
        --help|-h)
            cat <<'EOF'
Usage: ./setup.sh [options]

Checks Apple Silicon / macOS / Metal / CMake prerequisites, configures and
builds Sillycon in ./build, runs the test suite, and installs a global
`sillycon` launcher script onto PATH.

Options:
  --debug            Build in Debug mode
  --no-test          Skip running CTest
  --no-install       Build without installing the global `sillycon` command
  --install-only     Only install the global `sillycon` command (skip build/tests)
  --bin-dir <dir>    Directory to install/uninstall the `sillycon` script
  --uninstall        Remove the installed global `sillycon` script
  -h, --help         Show this help message
EOF
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

resolve_bin_dir() {
    if [[ -n "$BIN_DIR" ]]; then
        echo "$BIN_DIR"
        return 0
    fi
    local candidate
    for candidate in "/opt/homebrew/bin" "/usr/local/bin" "$HOME/.local/bin"; do
        if [[ ":${PATH:-}:" == *":$candidate:"* && -d "$candidate" && -w "$candidate" ]]; then
            echo "$candidate"
            return 0
        fi
    done
    for candidate in "/opt/homebrew/bin" "$HOME/.local/bin"; do
        if [[ -d "$candidate" && -w "$candidate" ]]; then
            echo "$candidate"
            return 0
        fi
    done
    echo "$HOME/.local/bin"
}

install_launcher() {
    local target_dir
    target_dir="$(resolve_bin_dir)"
    mkdir -p "$target_dir"

    local target="$target_dir/sillycon"
    local tmp="${target}.tmp.$$"
    local escaped_root
    escaped_root="$(printf '%q' "$REPO_DIR")"

    cat > "$tmp" <<EOF
#!/usr/bin/env bash
# Global launcher for Sillycon (installed by setup.sh)
set -euo pipefail

SILLYCON_ROOT=${escaped_root}
SILLYCON_BIN="\${SILLYCON_ROOT}/build/sillycon"

if [[ ! -x "\$SILLYCON_BIN" ]]; then
    echo "Error: Sillycon binary not found at \$SILLYCON_BIN" >&2
    echo "Build it with: \$SILLYCON_ROOT/setup.sh" >&2
    exit 1
fi

exec "\$SILLYCON_BIN" "\$@"
EOF
    chmod 0755 "$tmp"
    mv -f "$tmp" "$target"

    echo "==> Installed global command: $target"
    if [[ ":${PATH:-}:" != *":$target_dir:"* ]]; then
        echo "    Note: $target_dir is not in your PATH."
        echo "    Add it with: export PATH=\"$target_dir:\$PATH\""
    fi
}

uninstall_launcher() {
    local removed=0
    local dirs=()
    if [[ -n "$BIN_DIR" ]]; then
        dirs=("$BIN_DIR")
    else
        dirs=("/opt/homebrew/bin" "/usr/local/bin" "$HOME/.local/bin")
    fi

    local dir target
    for dir in "${dirs[@]}"; do
        target="$dir/sillycon"
        if [[ -f "$target" ]] && grep -q "Global launcher for Sillycon" "$target" 2>/dev/null; then
            rm -f "$target"
            echo "==> Removed global command: $target"
            removed=1
        fi
    done

    if [[ "$removed" -eq 0 ]]; then
        echo "==> No Sillycon global launcher found to remove."
    fi
}

if [[ "$UNINSTALL" -eq 1 ]]; then
    uninstall_launcher
    exit 0
fi

if [[ "$INSTALL_ONLY" -eq 0 ]]; then
    if [[ "$(uname -s)" != "Darwin" ]]; then
        echo "Error: Sillycon requires macOS (Apple Silicon)." >&2
        exit 1
    fi

    if [[ "$(uname -m)" != "arm64" ]]; then
        echo "Error: Sillycon requires an Apple Silicon Mac (arm64)." >&2
        exit 1
    fi

    if ! command -v cmake >/dev/null 2>&1; then
        echo "Error: cmake (>= 3.22) is required. Install with: brew install cmake" >&2
        exit 1
    fi

    if ! command -v clang++ >/dev/null 2>&1; then
        echo "Error: Xcode / Command Line Tools (clang++) is required." >&2
        echo "Run: xcode-select --install" >&2
        exit 1
    fi

    JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"

    echo "==> Configuring Sillycon ($BUILD_TYPE)"
    cmake -S "$REPO_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE="$BUILD_TYPE"

    echo "==> Building with $JOBS jobs"
    cmake --build "$BUILD_DIR" -j "$JOBS"

    if [[ "$RUN_TESTS" -eq 1 ]]; then
        echo "==> Running test suite"
        ctest --test-dir "$BUILD_DIR" --output-on-failure
    fi
fi

if [[ "$INSTALL_GLOBAL" -eq 1 ]]; then
    install_launcher
    echo "==> Done. Run from anywhere: sillycon info"
else
    echo "==> Done. Binary: $BUILD_DIR/sillycon"
    echo "    Try: $BUILD_DIR/sillycon info"
fi
