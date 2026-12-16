"""Native ACL memory domain; no TileXR implementation is imported or linked."""
import ctypes as ct


class Native:
    def __init__(self, path):
        self.lib = ct.CDLL(str(path))
        ptr, u32, size = ct.c_void_p, ct.c_uint32, ct.c_size_t
        signatures = dict(open=[ct.c_char_p, ct.c_char_p, ct.POINTER(ptr)], close=[ptr],
            send=[ptr, ptr, ptr, u32, u32, u32, ptr, ptr, u32],
            allocate=[ct.POINTER(ptr), size], free=[ptr], fill=[ptr, size, ct.c_int],
            upload=[ptr, ptr, size], download=[ptr, ptr, size],
            identity=[ct.c_int, ct.POINTER(ct.c_int32), ct.POINTER(ct.c_int64)],
            export=[ptr, size, ct.c_char_p, size], allow=[ct.c_char_p, u32, ct.c_int32],
            import_=[ct.c_char_p, ct.POINTER(ptr)], ipc_close=[ct.c_char_p])
        for name, args in signatures.items():
            function = getattr(self.lib, 'epmap_' + name.rstrip('_'))
            function.argtypes, function.restype = args, ct.c_int

    def __call__(self, name, *args):
        code = getattr(self.lib, 'epmap_' + name)(*args)
        assert code == 0, '%s failed: %d' % (name, code)


class IndependentIPC:
    def __init__(self, native, gather, rank, local, capacity):
        self.native, self.gather, self.rank, self.capacity = native, gather, rank, capacity
        pointer = ct.c_void_p()
        native('allocate', ct.byref(pointer), capacity)
        self.raw = pointer.value
        assert self.raw
        pid, sdid = ct.c_int32(), ct.c_int64()
        native('identity', local, ct.byref(pid), ct.byref(sdid))
        assert 0 <= sdid.value < (1 << 32)
        key = ct.create_string_buffer(65)
        native('export', self.raw, capacity, key, len(key))
        # The fixed-size key is opaque and may contain NUL and non-ASCII bytes.
        self.key = key.raw
        self.rows = gather(dict(rank=rank, pid=pid.value, sdid=sdid.value, key=self.key))
        assert [row['rank'] for row in self.rows] == list(range(len(self.rows)))
        for row in self.rows:
            if row['rank'] != rank:
                native('allow', self.key, row['sdid'], row['pid'])
        assert all(gather(True))
        self.mapped = [0] * len(self.rows)
        self.mapped[rank] = self.raw
        for row in self.rows:
            if row['rank'] != rank:
                pointer = ct.c_void_p()
                native('import', row['key'], ct.byref(pointer))
                assert pointer.value
                self.mapped[row['rank']] = pointer.value

    def close(self):
        # ACL imports and the export must be closed by key, importers first.
        # Do not mix this lifecycle with rtIpcCloseMemory(pointer).
        codes = [self.native.lib.epmap_ipc_close(row['key'])
                 for row in self.rows if row['rank'] != self.rank]
        assert all(not any(row) for row in self.gather(codes)), 'IPC importer close failed'
        code = self.native.lib.epmap_ipc_close(self.key)
        assert all(rc == 0 for rc in self.gather(code)), 'IPC exporter close failed'
        self.native('free', self.raw)
