#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
sdk=${ASCEND_HOME_PATH:?source CANN set_env.sh first}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for profile in true false; do
    cat >"$tmp/check.asc" <<SRC
#include <deep_gemm/ep16_send.hpp>
static void __instantiate() {
    auto p = reinterpret_cast<void*>(&deep_gemm::ep16_send::run<$profile>);
}
SRC
    "$sdk/bin/bisheng" -O2 --npu-arch=dav-3510 --cce-aicore-only -std=c++20 \
        --cce-disable-vf-stack-reserved-ubuf -mllvm -cce-aicore-dcpreload-args=false \
        -I"$root/deep_gemm/include" -I"$sdk/$(uname -m)-linux/asc/include/adv_api" \
        "$tmp/check.asc" -o "$tmp/check.rel.o"
    "$sdk/bin/ld.lld" -m aicorelinux -Ttext 0 --no-mmap-output-file -o "$tmp/check.o" "$tmp/check.rel.o"
    readelf -Ws "$tmp/check.o" | grep 'ep16_send.*run'
done
