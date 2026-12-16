#!/bin/sh
# Build the architecture-neutral host launcher and the selected architecture's kernels.
# Usage: ./build.sh [ARCH]        (default ARCH=xe_hpg)
set -e
cd "$(dirname "$0")"
ARCH=${1:-xe_hpg}
CXX=${CXX:-g++}
"$CXX" -O2 -std=c++17 -Wall -Wextra -Wno-unused-parameter launcher.cpp -o launcher -lOpenCL
if [ ! -x "$ARCH/build.sh" ]; then
    echo "unknown architecture '$ARCH': $ARCH/build.sh not found" >&2
    exit 1
fi
"./$ARCH/build.sh"
