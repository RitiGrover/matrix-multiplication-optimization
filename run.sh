#!/usr/bin/env bash
# Build and test everything on Linux: CPU versions, Verilog and OpenCL.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build

SIZES="${1:-512,1024,2048}"
FLAGS="-O2 -fno-tree-vectorize -mavx2 -mfma -std=c11 -Wall -Wextra -pthread"

gcc $FLAGS src/main.c src/matmul.c src/axpy_x86.S -o build/matmul -lm
./build/matmul bench --sizes "$SIZES" --threads "$(nproc)"

iverilog -g2012 -o build/matmul4x4.vvp verilog/matmul4x4.v verilog/tb_matmul4x4.v
vvp build/matmul4x4.vvp | tee build/verilog.log
grep -q '^PASS' build/verilog.log

gcc -O2 -mavx2 -mfma -std=c11 -pthread opencl/main_cl.c src/matmul.c src/axpy_x86.S \
    -o build/matmul_cl -lOpenCL -lm
./build/matmul_cl ${SIZES//,/ }
