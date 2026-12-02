#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="build"
BUILD_TYPE="Release"
RUN_TESTS=1

for arg in "$@"; do
    case "$arg" in
        --debug)
            BUILD_TYPE="Debug"
            ;;
        --no-test)
            RUN_TESTS=0
            ;;
        --help|-h)
            cat <<'EOF'
Usage: ./setup.sh [--debug] [--no-test]

Checks Apple Silicon / macOS / Metal / CMake prerequisites, configures and
builds Sillycon in ./build, and runs the test suite.
EOF
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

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
cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE="$BUILD_TYPE"

echo "==> Building with $JOBS jobs"
cmake --build "$BUILD_DIR" -j "$JOBS"

if [[ "$RUN_TESTS" -eq 1 ]]; then
    echo "==> Running test suite"
    ctest --test-dir "$BUILD_DIR" --output-on-failure
fi

echo "==> Done. Binary: ./$BUILD_DIR/sillycon"
echo "    Try: ./$BUILD_DIR/sillycon info"
