# Build and run everything on Windows (MSYS2 UCRT64 gcc).
#   .\run.ps1              CPU benchmark
#   .\run.ps1 -OpenCL      also the GPU version (needs the OpenCL headers package)
#   .\run.ps1 -Verilog     also the Verilog testbench (needs Icarus Verilog)
param([switch]$OpenCL, [switch]$Verilog, [string]$Sizes = "512,1024,2048")

$env:Path = "C:\msys64\ucrt64\bin;$env:Path"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force build, results | Out-Null
$flags = "-O2", "-fno-tree-vectorize", "-mavx2", "-mfma", "-std=c11", "-Wall", "-Wextra", "-pthread", "-static"

gcc @flags src/main.c src/matmul.c src/axpy_x86.S -o build/matmul.exe -lm
if ($LASTEXITCODE) { exit 1 }
./build/matmul.exe bench --sizes $Sizes --threads $env:NUMBER_OF_PROCESSORS | Tee-Object results/cpu.csv
if ($LASTEXITCODE) { exit 1 }

if ($OpenCL) {
    gcc -O2 -mavx2 -mfma -std=c11 -pthread opencl/main_cl.c src/matmul.c src/axpy_x86.S -o build/matmul_cl.exe -lOpenCL -lm
    if ($LASTEXITCODE) { exit 1 }
    ./build/matmul_cl.exe $Sizes.Split(",") | Tee-Object results/opencl.csv
}

if ($Verilog) {
    iverilog -g2012 -o build/matmul4x4.vvp verilog/matmul4x4.v verilog/tb_matmul4x4.v
    if ($LASTEXITCODE) { exit 1 }
    vvp build/matmul4x4.vvp
}
