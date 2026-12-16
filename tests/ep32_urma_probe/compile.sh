#!/usr/bin/env bash
set -eu
source_root=$(cd "$(dirname "$0")/../.." && pwd)
test_root="$source_root/tests/ep32_urma_probe"
artifact_root=${1:?pass an isolated artifact directory}
world=${2:-32}
case "$world" in 16|32) ;; *) exit 2 ;; esac
sdk=${ASCEND_HOME_PATH:?source CANN set_env.sh first}
mkdir -p "$artifact_root"
test ! -e "$artifact_root/perf.o"
g++ -std=c++17 -O2 -shared -fPIC -I"$sdk/include" "$test_root/launcher.cpp" \
    -L"$sdk/lib64" -lascendcl -o "$artifact_root/launcher.so"
for profile in false true; do
    if [ "$profile" = false ]; then output=perf; else output=profile; fi
    "$sdk/bin/bisheng" -O2 --npu-arch=dav-3510 --cce-aicore-only -std=c++20 \
        --cce-disable-vf-stack-reserved-ubuf -mllvm -cce-aicore-dcpreload-args=false \
        -DEP_PROBE_WORLD="$world" -DEP32_PROFILE="$profile" -I"$source_root/deep_gemm/include" \
        -I"$sdk/$(uname -m)-linux/asc/include/adv_api" "$test_root/kernel.asc" \
        -o "$artifact_root/$output.rel.o"
    "$sdk/bin/ld.lld" -m aicorelinux -Ttext 0 --no-mmap-output-file \
        -o "$artifact_root/$output.o" "$artifact_root/$output.rel.o"
done
python3 - "$artifact_root" "$world" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1])
(root/'manifest.json').write_text(json.dumps(dict(
    sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest()
            for name in ['perf.o','profile.o','launcher.so']},
    world=int(sys.argv[2]),active_senders=1,bytes_per_sender=61440,transport="urma",
    lanes=2 if int(sys.argv[2])==32 else 1),indent=2))
PY
