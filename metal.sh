#!/bin/bash
set -eu
cd "$(dirname "$0")"
clang++ -arch arm64 -c metal.mm -o build/test.o
for kernel in build/*MetalKernel.o; do
    [[ "$kernel" == build/ACESMetalKernel.o ]] && continue
    echo "$kernel"
    clang++ -arch arm64 build/test.o "$kernel" -framework Metal -framework Foundation -o build/test
    ./build/test || failed=1
done
exit ${failed:-0}
