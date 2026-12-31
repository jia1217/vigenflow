#!/usr/bin/env bash
# Use the tested upstream commit, its recorded submodules and the Rust lockfile.
set -euo pipefail
cd "$(dirname "$0")/.."
repo=https://github.com/mlc-ai/tokenizers-cpp.git
rev=acbdc5a27ae01ba74cda756f94da698d40f11dfe
dst=third_party/tokenizers-cpp
if [[ ! -d "$dst" ]]; then
    git clone --no-checkout "$repo" "$dst"
    git -C "$dst" checkout --detach "$rev"
fi
[[ "$(git -C "$dst" rev-parse HEAD)" == "$rev" ]] || {
    echo "Expected tokenizers-cpp $rev in $dst. Use TOKENIZER_DIR for a custom build." >&2
    exit 1
}
git -C "$dst" submodule update --init --recursive
cp third_party/tokenizers.Cargo.lock "$dst/rust/Cargo.lock"
cmake -S "$dst" -B "$dst/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$dst/build" --target tokenizers_cpp --parallel "${JOBS:-4}"
cmp third_party/tokenizers.Cargo.lock "$dst/rust/Cargo.lock"
test -s "$dst/build/libtokenizers_c.a"
test -s "$dst/build/libtokenizers_cpp.a"
