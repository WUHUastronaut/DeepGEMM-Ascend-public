import ctypes as ct
import pickle
from types import SimpleNamespace
import unittest
from memory import IndependentIPC


class OpaqueIPCKeyTest(unittest.TestCase):
    def test_binary_key_survives_exchange_import_and_ordered_close(self):
        owner = b'KEYHEAD8' + b'\xda\0' + bytes(range(55))
        peer = b'KEYHEAD8' + b'\xdb\0' + bytes(range(55))
        self.assertEqual(len(owner), 65)
        calls = []

        def close(key):
            calls.append(('close', key))
            return 0

        class NativeFixture:
            lib = SimpleNamespace(epmap_ipc_close=close)

            def __call__(self, method, *args):
                if method == 'allocate':
                    ct.cast(args[0], ct.POINTER(ct.c_void_p)).contents.value = 0x100000
                elif method == 'identity':
                    ct.cast(args[1], ct.POINTER(ct.c_int32)).contents.value = 1234
                    ct.cast(args[2], ct.POINTER(ct.c_int64)).contents.value = 100
                elif method == 'export':
                    ct.memmove(args[2], owner, len(owner))
                elif method == 'import':
                    calls.append(('import', args[0]))
                    ct.cast(args[1], ct.POINTER(ct.c_void_p)).contents.value = 0x900000
                elif method == 'allow':
                    calls.append(('allow', args[0]))
                elif method == 'free':
                    calls.append(('free', args[0]))

        def gather(value):
            if isinstance(value, dict):
                self.assertEqual(value['key'], owner)
                rows = [value, dict(rank=1, pid=1235, sdid=101, key=peer)]
                return pickle.loads(pickle.dumps(rows))
            return [value, value]

        domain = IndependentIPC(NativeFixture(), gather, 0, 0, 4096)
        self.assertEqual(domain.key, owner)
        self.assertEqual(domain.mapped, [0x100000, 0x900000])
        domain.close()
        self.assertEqual(calls, [('allow', owner), ('import', peer),
                                 ('close', peer), ('close', owner), ('free', 0x100000)])


if __name__ == '__main__':
    unittest.main()
