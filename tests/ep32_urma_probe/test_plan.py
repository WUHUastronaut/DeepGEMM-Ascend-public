import unittest
from model import BS, ROWS, TOPK, tokens, validate_plan


class DestinationPlanTest(unittest.TestCase):
    def test_both_world_sizes_keep_the_same_60kib_route_prefix(self):
        for world in (16, 32):
            peers = list(range(8, world))
            plan = validate_plan(world, peers)
            self.assertEqual(plan['bytes_per_sender'], 61440)
            self.assertEqual(plan['targets'], peers)
            for peer in peers:
                reference = [token for token in range(BS) for choice in range(TOPK)
                             if (token * TOPK + choice) % world == peer]
                self.assertEqual(tokens(peer, world), reference[:ROWS])
                self.assertEqual(plan["source_tokens_by_peer"][str(peer)], reference[:ROWS])

    def test_ep16_receive_reference_cannot_fall_back_to_ep32_tokens(self):
        expected = validate_plan(16, [8])["source_tokens_by_peer"]["8"]
        self.assertEqual(expected[1], 4)
        self.assertEqual(validate_plan(32, [8])["source_tokens_by_peer"]["8"][1], 6)
        self.assertNotEqual(expected, tokens(8))

    def test_ep16_single_endpoint_is_not_labelled_as_two_width_lanes(self):
        plan = validate_plan(16, list(range(8, 16)))
        self.assertEqual(plan['workers'], [0])
        self.assertEqual(plan['worker_lanes'], [0])
        self.assertIsNone(plan['lane_bw_coeffs'])
        self.assertEqual(plan['cases'], 8)
        self.assertEqual(validate_plan(32)['worker_lanes'], [1, 0])

    def test_invalid_or_duplicate_remote_targets_are_rejected(self):
        for peers in ([8, 8], [0], [16], []):
            with self.assertRaises(AssertionError):
                validate_plan(16, peers)


if __name__ == '__main__':
    unittest.main()
