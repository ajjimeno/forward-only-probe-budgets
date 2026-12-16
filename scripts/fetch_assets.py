#!/usr/bin/env python3
"""Download the main model checkpoint and the two grid-task files (assets.tar, attached to
the GitHub release `assets-v1` of this repository) into assets/ (or $PB_CTX_DIR), then
check them against assets.sha256.

    python scripts/fetch_assets.py

If the plain download is refused (the repository is still private), the GitHub CLI is used
instead, so `gh auth login` with access to the repository is enough.
"""
import os, shutil, subprocess, sys, tarfile, tempfile, urllib.error, urllib.request

REPO = os.environ.get("PB_ASSETS_REPO", "ajjimeno/forward-only-probe-budgets")
TAG, NAME = "assets-v1", "assets.tar"
out = os.environ.get("PB_CTX_DIR", "assets")
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

with tempfile.TemporaryDirectory() as tmp:
    tar_path = os.path.join(tmp, NAME)
    url = f"https://github.com/{REPO}/releases/download/{TAG}/{NAME}"
    try:
        with urllib.request.urlopen(url) as r, open(tar_path, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    except urllib.error.HTTPError as e:
        print(f"{url}: HTTP {e.code}; trying the GitHub CLI", file=sys.stderr)
        subprocess.run(["gh", "release", "download", TAG, "-R", REPO, "-p", NAME, "-D", tmp],
                       check=True)
    os.makedirs(out, exist_ok=True)
    with tarfile.open(tar_path) as t:
        names = t.getnames()
        if any(n.startswith("/") or ".." in n.split("/") for n in names):
            sys.exit("unexpected path in assets.tar")
        t.extractall(out)

lines = [l.replace("assets/", out.rstrip("/") + "/", 1) for l in open(os.path.join(root, "assets.sha256"))]
r = subprocess.run(["sha256sum", "-c", "-"], input="".join(lines), text=True)
sys.exit(r.returncode)
