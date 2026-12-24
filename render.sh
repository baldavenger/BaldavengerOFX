#!/bin/bash
set -eu
cd "$(dirname "$0")"
for plugin in FilmGrade VideoGrade; do
    echo "$plugin"
    flag=-DVIDEO
    if [[ $plugin == FilmGrade ]]; then flag=-DFILM; fi
    clang++ -std=c++14 "$flag" render.mm "build/${plugin}MetalKernel.o" -framework Metal -framework Foundation -o build/render
    ./build/render
done
