#!/usr/bin/env bash
# Package a specific, already-reviewed commit, not a potentially dirty worktree.
set -euo pipefail

if [[ $# -ne 2 || ! $1 =~ ^[0-9a-f]{40}$ || $2 = - ]]; then
  printf 'Usage: bash make-reproducible-snapshot.sh FULL_COMMIT_SHA OUTPUT.tar.gz\n' >&2
  exit 2
fi
commit=$1
output=$(realpath -m -- "$2")
cd "$(dirname "$0")"
[[ $(git rev-parse --verify "$commit^{commit}") = "$commit" ]]
[[ ! -e $output && ! -L $output ]]

# Explicit source-only path/mode policy. Unexpected paths, symlinks and
# submodules are errors rather than silently bundled data.
git ls-tree -r "$commit" | LC_ALL=C awk -F '\t' '
  NF!=2 || $1!~/^100(644|755) blob [0-9a-f]+$/ ||
  $2!~/^(\.gitignore|LICENSE|NOTICE|README\.md|requirements\.txt|[a-z0-9_-]+\.(py|sh)|tests\/[A-Za-z0-9_.-]+\.py|examples\/[A-Za-z0-9_.-]+\.json|reports\/[A-Za-z0-9_.-]+\.(md|json|txt|runtime)|checkpoints\/(SHA256SUMS|[A-Za-z0-9_.-]+\.(npz|json)))$/ {
    print "Unexpected tracked path or mode: " $2 > "/dev/stderr"; bad=1
  }
  END {exit bad}
'

temp=$(mktemp -- "$(dirname "$output")/.vm-math-snapshot.XXXXXX")
trap 'rm -f -- "$temp"' EXIT
git -c tar.umask=022 archive --format=tar "$commit" | gzip -n -6 > "$temp"
gzip -t -- "$temp"
python3 - "$commit" "$temp" <<'PY3'
import hashlib
import subprocess
import sys
import tarfile

commit, archive=sys.argv[1:]
tree=subprocess.check_output(['git','ls-tree','-rz',commit])
expected={}
for entry in tree.rstrip(b'\0').split(b'\0'):
    meta,path=entry.split(b'\t',1)
    expected[path.decode()]=meta.split()[-1].decode()
with tarfile.open(archive,'r:gz') as src:
    for member in src:
        if member.isdir():
            continue
        if not member.isfile() or member.name not in expected:
            raise SystemExit("Unexpected archive member")
        with src.extractfile(member) as blob:
            h=hashlib.sha1(f"blob {member.size}\0".encode())
            for block in iter(lambda: blob.read(65536),b''):
                h.update(block)
        if expected.pop(member.name)!=h.hexdigest():
            raise SystemExit("Tracked source content differs from archive")
if expected:
    raise SystemExit("Tracked source content missing from archive")
PY3
ln -- "$temp" "$output"
sha256sum -- "$output"
