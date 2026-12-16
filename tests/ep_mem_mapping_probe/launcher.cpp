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
    uint32_t rank, peer, world;
    void* ticks;
};
static_assert(sizeof(Args) == 40 && offsetof(Args, ticks) == 32);

extern "C" int epmap_close(void* handle) {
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
extern "C" int epmap_open(const char* perf, const char* profile, void** handle) {
    *handle = nullptr;
    auto* probe = new Probe{};
    const char* paths[] = {perf, profile};
    for (unsigned i = 0; i < 2; ++i) {
        auto rc = aclrtBinaryLoadFromFile(paths[i], nullptr, &probe->binaries[i]);
        if (!rc) rc = aclrtBinaryGetFunction(probe->binaries[i], "ep_mem_mapping_probe", &probe->functions[i]);
        if (rc) { epmap_close(probe); return rc; }
    }
    *handle = probe;
    return 0;
}
extern "C" int epmap_send(void* handle, void* buffer, void* offsets,
                               uint32_t rank, uint32_t peer, uint32_t world,
                               void* ticks, void* stream, uint32_t profile) {
    if (!handle || (world != 16 && world != 32) || rank >= world || peer >= world || profile > 1)
        return -1;
    Args args{buffer, offsets, rank, peer, world, ticks};
    return aclrtLaunchKernelWithHostArgs(static_cast<Probe*>(handle)->functions[profile],
                                         16, stream, nullptr, &args, sizeof(args), nullptr, 0);
}

extern "C" int epmap_allocate(void** pointer, size_t bytes) {
    return aclrtMalloc(pointer, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
}
extern "C" int epmap_free(void* pointer) { return aclrtFree(pointer); }
extern "C" int epmap_fill(void* pointer, size_t bytes, int value) {
    return aclrtMemset(pointer, bytes, value, bytes);
}
extern "C" int epmap_upload(void* pointer, const void* host, size_t bytes) {
    return aclrtMemcpy(pointer, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
}
extern "C" int epmap_download(void* host, const void* pointer, size_t bytes) {
    return aclrtMemcpy(host, bytes, pointer, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
}
extern "C" int epmap_identity(int device, int32_t* pid, int64_t* sdid) {
    auto rc = aclrtDeviceGetBareTgid(pid);
    if (rc) return rc;
    return aclrtGetDeviceInfo(device, ACL_DEV_ATTR_SUPER_POD_DEVICE_ID, sdid);
}
extern "C" int epmap_export(void* pointer, size_t bytes, char* key, size_t capacity) {
    return aclrtIpcMemGetExportKey(pointer, bytes, key, capacity, ACL_RT_IPC_MEM_EXPORT_FLAG_DEFAULT);
}
extern "C" int epmap_allow(const char* key, uint32_t sdid, int32_t pid) {
    aclrtServerPid peer{sdid, &pid, 1};
    return aclrtIpcMemImportPidInterServer(key, &peer, 1);
}
extern "C" int epmap_import(const char* key, void** pointer) {
    return aclrtIpcMemImportByKey(pointer, key, ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS);
}
extern "C" int epmap_ipc_close(const char* key) { return aclrtIpcMemClose(key); }
