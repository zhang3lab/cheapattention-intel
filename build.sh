#!/bin/sh
# Build the architecture-neutral host tools (H3 launcher, GQA operator/tests) and the
# selected architecture's kernels.
# Usage: ./build.sh [ARCH]        (default ARCH=xe_hpg)
set -e
cd "$(dirname "$0")"
ARCH=${1:-xe_hpg}
CXX=${CXX:-g++}
"$CXX" -O2 -std=c++17 -Wall -Wextra -Wno-unused-parameter launcher.cpp -o launcher -lOpenCL
"$CXX" -O2 -std=c++17 -Wall -Wextra -Wno-unused-parameter test/gqa_launcher.cpp -o test/gqa_launcher -lOpenCL
"$CXX" -O2 -std=c++17 -Wall -Wextra -Wno-unused-parameter test/gqa_attn.cpp test/gqa_operator_test.cpp -o test/gqa_operator_test -lOpenCL
if [ ! -x "$ARCH/build.sh" ]; then
    echo "unknown architecture '$ARCH': $ARCH/build.sh not found" >&2
    exit 1
fi
"./$ARCH/build.sh"
