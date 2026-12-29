#!/bin/sh
# Build the Xe-HPG kernel generator from the vendored oneDNN nGEN and emit the
# production bf16 D=128 (out/) and padded-D128 D=64 (out_d64/) binaries.
set -e
cd "$(dirname "$0")"
CXX=${CXX:-g++}
NGEN=${NGEN:-../third_party/ngen}
"$CXX" -O2 -std=c++17 -I "$NGEN" gen_prod.cpp -o gen_prod
./gen_prod out
./gen_prod out_d64 --d64
./gen_prod out_gqa --gqa
( cd out && sha256sum prod_*.bin > SHA256SUMS )
( cd out_d64 && sha256sum prod_*.bin > SHA256SUMS )
( cd out_gqa && sha256sum gqa_*.bin > SHA256SUMS )
echo "Xe-HPG bf16 D=128 binaries:"
ls -l out/prod_*.bin
echo "Xe-HPG bf16 D=64 (padded D128 layout) binaries:"
ls -l out_d64/prod_*.bin
echo "Xe-HPG bf16 GQA (causal, 8 token x 8 head slots) binaries:"
ls -l out_gqa/gqa_*.bin
