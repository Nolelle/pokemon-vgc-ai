#!/usr/bin/env bash
# Check out public spedr/pikapro-engine at the pinned v0.2.0 commit, apply our local
# patches (patches/pikapro/*.patch, in name order), and build a wheel
# into <wheel_dir>. No-ops on cache hit when a built wheel already exists there.
#
#   build_patched_pikapro.sh <wheel_dir>
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 <wheel_dir>" >&2
  exit 2
fi

wheel_dir="$1"
PIKAPRO_COMMIT="0bfff72d3b6a15ce56a226655b8fce45a15d3016"

if compgen -G "$wheel_dir/pikapro-*.whl" > /dev/null; then
  echo "patched pikapro wheel already present (cache hit)"
  exit 0
fi

repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
shopt -s nullglob
patch_files=("$repo_root"/patches/pikapro/*.patch)
if [ "${#patch_files[@]}" -eq 0 ]; then
  echo "::error::no pikapro patches under $repo_root/patches/pikapro" >&2
  exit 1
fi

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT

src_dir="$tmp_dir/pikapro-engine"
echo "fetching spedr/pikapro-engine @ $PIKAPRO_COMMIT"
git init --quiet "$src_dir"
git -C "$src_dir" remote add origin https://github.com/spedr/pikapro-engine.git
git -C "$src_dir" fetch --quiet --depth 1 origin "$PIKAPRO_COMMIT"
git -C "$src_dir" checkout --quiet FETCH_HEAD

# Normalize legacy sdist-rooted a/python/pikapro/ headers (from diff -ruN) to the monorepo
# crate path crates/pikapro-py/python/pikapro/, while leaving already-normalized patches intact.
for patch_file in "${patch_files[@]}"; do
  echo "applying $(basename "$patch_file")"
  norm_patch="$tmp_dir/normalized.patch"
  sed -E \
    's#(^|[[:space:]])(a|b)/python/pikapro/#\1\2/crates/pikapro-py/python/pikapro/#g' \
    "$patch_file" > "$norm_patch"
  (cd "$src_dir" && patch -p1 --batch --forward < "$norm_patch")
done

mkdir -p "$wheel_dir"
uv build --wheel --out-dir "$wheel_dir" "$src_dir/crates/pikapro-py"

if ! compgen -G "$wheel_dir/pikapro-*.whl" > /dev/null; then
  echo "::error::uv build produced no pikapro wheel in $wheel_dir" >&2
  exit 1
fi
