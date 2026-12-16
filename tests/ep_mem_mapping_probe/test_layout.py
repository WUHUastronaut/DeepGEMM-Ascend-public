import unittest
from model import EXTRA_BYTES, WINDOW_BYTES, logical_mapping, source_tokens, targets


class LogicalMappingTest(unittest.TestCase):
    def test_each_peer_uses_its_own_offset_once(self):
        for world in (16, 32):
            # Deliberately unordered mappings exercise both signs of the delta.
            mapped = [0x100000000 + ((peer * 13) % world) * 0x400000 for peer in range(world)]
            for rank in range(world):
                for stride in (0, 1024):
                    local, offsets = logical_mapping(mapped[rank], mapped, rank, stride,
                                                     WINDOW_BYTES + EXTRA_BYTES)
                    self.assertEqual(local, mapped[rank] + rank * stride)
                    for peer in range(world):
                        for byte_offset in (0, 64 * 5120, WINDOW_BYTES - 1):
                            self.assertEqual(local + byte_offset + offsets[peer],
                                             mapped[peer] + peer * stride + byte_offset)

    def test_offset_needs_allocation_padding(self):
        with self.assertRaises(AssertionError):
            logical_mapping(1 << 32, [1 << 32] * 16, 0, 1024, WINDOW_BYTES)

    def test_selected_rows_are_valid_bs64_topk6_routes(self):
        for world in (16, 32):
            for peer in targets(world):
                tokens = source_tokens(peer, world)
                self.assertEqual(len(set(tokens)), 12)
                for token in tokens:
                    self.assertTrue(0 <= token < 64)
                    self.assertIn(peer, [(token * 6 + choice) % world for choice in range(6)])


if __name__ == '__main__':
    unittest.main()
