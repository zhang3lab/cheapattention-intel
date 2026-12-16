#!/bin/sh
# Build the Xe-HPG kernel generator from the vendored oneDNN nGEN and emit the
# production bf16 D=128 binaries into out/.
set -e
cd "$(dirname "$0")"
CXX=${CXX:-g++}
NGEN=${NGEN:-../third_party/ngen}
"$CXX" -O2 -std=c++17 -I "$NGEN" gen_prod.cpp -o gen_prod
./gen_prod out
( cd out && sha256sum prod_*.bin > SHA256SUMS )
echo "Xe-HPG bf16 D=128 binaries:"
ls -l out/prod_*.bin
