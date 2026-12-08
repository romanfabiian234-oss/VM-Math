#!/bin/sh
set -eu
[ "$#" = 1 ] || { echo 'usage: stage_fixture.sh VM_MATH_CHECKOUT' >&2; exit 2; }
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REF=6c3d78649a5524c3018f20f2b88bed1de8e91fa9
[ ! -e "$HERE/pinned" ] || { echo "pinned fixture already exists" >&2; exit 2; }
cd "$1"
tmp=$(mktemp -d "$HERE/.fixture.XXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
# File names previously verified as Python modules at the public revision.
modules=$(git ls-tree --name-only "$REF" | grep '\.py$')
git archive -o "$tmp/fixture.tar" "$REF" $modules \
  checkpoints/neural-triplet-reconciled37-step2400.npz \
  checkpoints/neural-triplet-reconciled83-step2400.npz \
  checkpoints/neural-first-branch-37.npz \
  checkpoints/neural-first-branch-83.npz \
  checkpoints/neural-first-branch-budget-37.npz \
  checkpoints/neural-first-branch-budget-83.npz \
  checkpoints/neural-digit37-pairs.npz \
  checkpoints/neural-division-select37.npz
mkdir "$tmp/pinned"
tar -xf "$tmp/fixture.tar" -C "$tmp/pinned"
mv "$tmp/pinned" "$HERE/pinned"
