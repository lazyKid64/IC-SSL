#!/bin/bash
# Fetch the authors' code at the pinned commit and apply this repo's patches to it.
# Usage: bash setup.sh   ->  external/ICL_Semi
set -euo pipefail
cd "$(dirname "$0")"
PIN=8a64708
DEST=external/ICL_Semi
if [ -e "$DEST" ]; then
  echo "$DEST already exists; delete it first to start clean." >&2
  exit 1
fi
git clone --quiet https://github.com/Jason-fan20/ICL_Semi "$DEST"
git -C "$DEST" checkout --quiet -b reproduction "$PIN"
git -C "$DEST" -c user.name=ic-ssl -c user.email=ic-ssl@localhost am --quiet "$PWD"/patches/*.patch
git -C "$DEST" log --oneline
