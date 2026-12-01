#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

git clone --quiet "${ROOT_DIR}" "${TMP_DIR}/clean-clone"
cd "${TMP_DIR}/clean-clone"
make verify
echo "Clean clone verification passed."
