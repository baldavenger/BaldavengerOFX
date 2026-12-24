#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
version=v1.0.0
name=BaldavengerOFX-macOS-Apple-Silicon-arm64-$version
python3 verify.py
test -z "$(git status --porcelain)"
mkdir -p dist
stage=$(mktemp -d "$PWD/build/package.XXXXXX")
mkdir -p "$stage/$name/Plugins"
cp README.md APPLE-SILICON.md LICENSE NOTICE.txt "$stage/$name/"
for plugin in ARM64/*/*.arm64.ofx.bundle; do
    cp -R "$plugin" "$stage/$name/Plugins/"
done
git archive --format=zip --prefix="BaldavengerOFX-$version/" -o "dist/BaldavengerOFX-source-$version.zip" HEAD
out="$PWD/dist"
(cd "$stage" && zip -q -X -r "$out/$name.zip" "$name" -x '*/.DS_Store')
(cd dist && shasum -a 256 "$name.zip" "BaldavengerOFX-source-$version.zip" > SHA256SUMS.txt)
