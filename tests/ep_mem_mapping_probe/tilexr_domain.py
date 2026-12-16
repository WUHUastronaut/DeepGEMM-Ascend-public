"""Direct binding to the pinned TileXR 0.3.0 memory-only foundation.

Only the verified CommArgs prefix is read; no full current-header ABI is assumed.
See TILEXR_ABI.md for the binary and field-offset evidence.
"""
import ctypes as ct
import hashlib
import os
from pathlib import Path

LIBRARY_SHA256 = '885a0b341ad7cdd12c5d8e24c1627afa79be3e563abbad2bbe084cafae5b8408'


class CommArgsPrefix(ct.Structure):
    _fields_ = [('rank', ct.c_int32), ('local_rank', ct.c_int32),
                ('world', ct.c_int32), ('local_world', ct.c_int32),
                ('flags', ct.c_uint32), ('peers', ct.c_void_p * 32)]


class TileXRDomain:
    def __init__(self, library, rank, world, endpoint, domain):
        assert world in (16, 32) and 0 <= rank < world
        assert CommArgsPrefix.peers.offset == 24
        library = Path(library).resolve()
        self.library_sha256 = hashlib.sha256(library.read_bytes()).hexdigest()
        assert self.library_sha256 == LIBRARY_SHA256, 'unverified TileXR library ABI'
        self.lib = ct.CDLL(str(library))
        self.lib.TileXRCommInitRankMemoryDomain.argtypes = [ct.c_int, ct.c_int, ct.c_int,
                                                          ct.POINTER(ct.c_void_p)]
        self.lib.TileXRCommInitRankMemoryDomain.restype = ct.c_int
        self.lib.TileXRGetCommArgsHost.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
        self.lib.TileXRGetCommArgsHost.restype = ct.c_int
        self.lib.TileXRCommDestroy.argtypes = [ct.c_void_p]
        self.lib.TileXRCommDestroy.restype = ct.c_int
        self.comm = ct.c_void_p()
        previous = os.environ.get('TILEXR_COMM_ID')
        os.environ['TILEXR_COMM_ID'] = endpoint
        try:
            rc = self.lib.TileXRCommInitRankMemoryDomain(domain, world, rank, ct.byref(self.comm))
        finally:
            if previous is None:
                os.environ.pop('TILEXR_COMM_ID', None)
            else:
                os.environ['TILEXR_COMM_ID'] = previous
        assert rc == 0 and self.comm.value, 'TileXR memory domain init rc=' + str(rc)
        try:
            args = ct.c_void_p()
            rc = self.lib.TileXRGetCommArgsHost(self.comm, ct.byref(args))
            assert rc == 0 and args.value, 'TileXR host args rc=' + str(rc)
            view = ct.cast(args, ct.POINTER(CommArgsPrefix)).contents
            assert view.rank == rank and view.world == world, 'TileXR prefix rank mismatch'
            self.peers = list(view.peers)[:world]
            assert all(p and p % 32 == 0 for p in self.peers), 'invalid TileXR logical peer address'
            self.local = self.peers[rank]
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.comm.value:
            rc = self.lib.TileXRCommDestroy(self.comm)
            assert rc == 0, 'TileXR domain destroy rc=' + str(rc)
            self.comm = ct.c_void_p()
