#!/usr/bin/env bash
# Rebuild the committed wpfast wheel after a change to rust/wpfast (lib.rs,
# Cargo.toml, Cargo.lock), in the order the app needs:
#   1. build a manylinux2014 wheel (glibc >= 2.14; Streamlit Cloud is Debian 11),
#   2. commit it in wheels/,
#   3. point requirements.txt at that commit + sha256 and commit,
#   4. install the wheel here and run the equality tests.
# Push the branch afterwards so the pinned raw URL resolves; then run
# tools/check_wpfast.py on a recorded feed. Commit your rust/wpfast changes first.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git diff --quiet -- rust/wpfast || { echo "commit rust/wpfast changes first" >&2; exit 1; }
pip install -q maturin ziglang
rm -rf rust/wpfast/target/wheels
(cd rust/wpfast && maturin build --release --zig --compatibility manylinux2014)
whl=$(ls rust/wpfast/target/wheels/*.whl)
name=$(basename "$whl")
git rm -q --ignore-unmatch 'wheels/*.whl'
mkdir -p wheels && cp "$whl" wheels/
git add wheels
git commit -q -m "wpfast: rebuilt wheel (manylinux2014) from rust/wpfast at $(git rev-parse --short HEAD)"
sha=$(git rev-parse HEAD)
sum=$(sha256sum "wheels/$name" | cut -d' ' -f1)
python - "$sha" "$name" "$sum" <<'PY'
import re, sys
sha, name, s = sys.argv[1:]
p = "requirements.txt"
t = open(p).read()
new, n = re.subn(r"/raw/[0-9a-f]{40}/wheels/[^#]+#sha256=[0-9a-f]{64}", f"/raw/{sha}/wheels/{name}#sha256={s}", t)
assert n == 1, "requirements.txt: wpfast line not found"
open(p, "w").write(new)
PY
git commit -q -am "requirements: wpfast wheel from $(git rev-parse --short "$sha")"
pip install -q --force-reinstall --no-deps "wheels/$name"
OMP_NUM_THREADS=1 python -m pytest -q tests/test_fast_bench.py
echo "wheel commit $sha sha256 $sum — push, then run tools/check_wpfast.py"
