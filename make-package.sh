#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dest=${1:?output .tar.gz in parent directory}
shift
# Explicit allowlist: no .local, quota snapshots, logs, credentials, services,
# or third-party checkpoints. The bundled NPZ files are VM-Math's own weights.
env LC_ALL=C bash -c 'sha256sum checkpoints/*.npz | sort -k2' > checkpoints/SHA256SUMS
sha256sum -c checkpoints/SHA256SUMS >&2
base=(README.md LICENSE NOTICE requirements.txt .gitignore *.py *.sh tests/test_vmmath.py checkpoints/*.npz checkpoints/SHA256SUMS reports/*.md reports/*.json reports/*.txt reports/*.runtime)
tar -czf "$dest" -- "${base[@]}" "$@"
tar -tzf "$dest"
