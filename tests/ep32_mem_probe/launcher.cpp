// The native ACL load/launch API used by DeepJIT, without a new Torch extension.
#include <acl/acl.h>
#include <cstddef>
#include <cstdint>

struct Probe {
    aclrtBinHandle binaries[2]{};
    aclrtFuncHandle functions[2]{};
};
struct Args {
    void* buffer;
    void* offsets;
    uint32_t rank, peer, senders;
    void* ticks;
};
static_assert(sizeof(Args) == 40 && offsetof(Args, ticks) == 32);

extern "C" int ep32_probe_close(void* handle) {
    auto* probe = static_cast<Probe*>(handle);
    if (!probe) return 0;
    int result = 0;
    for (auto binary : probe->binaries) {
        if (!binary) continue;
        const auto rc = aclrtBinaryUnLoad(binary);
        if (rc && !result) result = rc;
    }
    delete probe;
    return result;
}
extern "C" int ep32_probe_open(const char* perf, const char* profile, void** handle) {
    *handle = nullptr;
    auto* probe = new Probe{};
    const char* paths[] = {perf, profile};
    for (unsigned i = 0; i < 2; ++i) {
        auto rc = aclrtBinaryLoadFromFile(paths[i], nullptr, &probe->binaries[i]);
        if (!rc) rc = aclrtBinaryGetFunction(probe->binaries[i], "ep32_mem_probe", &probe->functions[i]);
        if (rc) { ep32_probe_close(probe); return rc; }
    }
    *handle = probe;
    return 0;
}
extern "C" int ep32_probe_send(void* handle, void* buffer, void* offsets,
                               uint32_t rank, uint32_t peer, uint32_t senders,
                               void* ticks, void* stream, uint32_t profile) {
    if (!handle || rank >= 32 || peer >= 32 || (senders != 1 && senders != 8) || profile > 1)
        return -1;
    Args args{buffer, offsets, rank, peer, senders, ticks};
    return aclrtLaunchKernelWithHostArgs(static_cast<Probe*>(handle)->functions[profile],
                                         16, stream, nullptr, &args, sizeof(args), nullptr, 0);
}
