#!/usr/bin/env bash
# For the author: pack the checkpoint and the two grid-task files into assets.tar and attach
# it to the GitHub release assets-v1, with scripts/release_notes.md as the description.
# Needs `gh auth login` with write access to the repository.
#   scripts/make_release.sh /path/to/ctx_dir    (ctx_dir holds ckpt_B_s0/ and bundle/)
set -euo pipefail
SRCDIR=${1:?usage: make_release.sh CTX_DIR}
HERE=$(cd "$(dirname "$0")" && pwd)
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
(cd "$SRCDIR" && sed 's#^\([0-9a-f]*  \)assets/#\1#' "$HERE/../assets.sha256" | sha256sum -c --quiet)
FILES=$(sed 's#^[0-9a-f]*  assets/##' "$HERE/../assets.sha256")
tar -C "$SRCDIR" --owner=0 --group=0 --numeric-owner -cf "$TMP/assets.tar" $FILES
gh release create assets-v1 "$TMP/assets.tar" --title "Checkpoint and grid-task files" \
   --notes-file "$HERE/release_notes.md"
