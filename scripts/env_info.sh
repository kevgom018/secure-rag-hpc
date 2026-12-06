#!/usr/bin/env bash
# Record the hardware and toolchain of the current machine.
# Usage: scripts/env_info.sh [label]   -> results/env/<label>_<date>.txt
# A second run on the same day gets _2, _3, ... appended.
set -u

label="${1:-$(hostname -s)}"
day="$(date -u +%Y-%m-%d)"
mkdir -p results/env
out="results/env/${label}_${day}.txt"
n=2
while [ -e "$out" ]; do
    out="results/env/${label}_${day}_${n}.txt"
    n=$((n + 1))
done

section() { printf '\n===== %s =====\n' "$1"; }

{
    echo "label: $label"
    echo "date: $(date -u '+%Y-%m-%d %H:%M') UTC"
    echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo none)"
    echo "dirty: $(git status --porcelain 2>/dev/null | grep -qv '^??' && echo yes || echo no)"

    section "os"
    uname -a

    section "cpu"
    if command -v lscpu >/dev/null; then
        lscpu
    else
        sysctl -n machdep.cpu.brand_string
        echo "logical cpus: $(sysctl -n hw.ncpu)"
        echo "performance cores: $(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null)"
        echo "efficiency cores: $(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null)"
        echo "memory bytes: $(sysctl -n hw.memsize)"
    fi

    section "memory"
    command -v free >/dev/null && free -h

    section "gpu"
    if command -v nvidia-smi >/dev/null; then
        nvidia-smi
        nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem --format=csv
    else
        echo "no nvidia-smi"
    fi

    section "compilers"
    command -v nvcc >/dev/null && nvcc --version
    command -v g++ >/dev/null && g++ --version | head -1
    command -v clang++ >/dev/null && clang++ --version | head -1

    section "python"
    python3 --version
    python3 -c "import numpy; print('numpy', numpy.__version__)" 2>/dev/null
} > "$out" 2>&1

echo "wrote $out"
