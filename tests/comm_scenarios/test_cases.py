import unittest
from dataclasses import replace

from cases import COMMIT, COPY, DRAIN, WAIT, Case, matrix, placement, plans


class WorkloadTest(unittest.TestCase):
    def test_original_uniform_routes(self):
        c = Case(bs=32)
        actual = placement(c)
        # Independent source-style oracle: fill global expert buckets first.
        buckets = [[] for _ in range(384)]
        for route in range(64 * c.bs * 6):
            expert = (route % 64) * 6 + (route // 64) % 6
            buckets[expert].append(route)
        expected = {}
        stride = (c.bs // 64 + 1) | 1
        for expert, bucket in enumerate(buckets):
            sender = expert // 6
            for m in range(c.bs):
                route = bucket[m * stride % c.bs]
                peer = route // (c.bs * 6)
                if peer != sender:
                    expected.setdefault((sender, peer), []).append((expert % 6, route))
        self.assertEqual(dict(actual), expected)

    def check_transfer(self, c):
        table = plans(c)
        received = [[None] * len(p['receive_ids']) for p in table]
        seen = set()
        for rank, plan in enumerate(table):
            for opcode, peer, local, remote, size, _ in plan['operations']:
                if opcode != COPY:
                    continue
                self.assertLessEqual(size, c.pack * c.row_bytes)
                self.assertEqual(size % c.row_bytes, 0)
                sender, receiver = (rank, peer) if c.direction == 'write' else (peer, rank)
                src, dst = (local, remote) if c.direction == 'write' else (remote, local)
                src //= c.row_bytes
                dst = dst // c.row_bytes - plan['source_rows']
                for offset in range(size // c.row_bytes):
                    key = receiver, dst + offset
                    self.assertNotIn(key, seen)
                    seen.add(key)
                    received[receiver][dst + offset] = table[sender]['source_ids'][src + offset]
        for rank, plan in enumerate(table):
            self.assertEqual(received[rank], plan['receive_ids'])

    def test_write_read_preaggregation_and_pack_ownership(self):
        for c in (Case(bs=32, pack=3),
                  Case(world=8, bs=32, pack=4, plane='fullmesh_only', direction='read'),
                  Case(bs=32, pack=4, plane='clos_only', layout='pre_aggregated', scope='peer')):
            with self.subTest(case=c):
                self.check_transfer(c)

    def test_stage_merge_and_group_drain_boundaries(self):
        for mode in ('flat64p', 'group32p', 'group32p_nodrain'):
            c = Case(suite='paced', bs=256, pack=3, mode=mode, wait_stages=1, scope='peer')
            plan = plans(c)[0]
            for start, end in zip(plan['bounds'], plan['bounds'][1:]):
                ops = plan['operations'][start:end]
                self.assertEqual([op[5] for op in ops if op[0] == WAIT], list(range(6)))
                self.assertEqual(sum(op[0] == DRAIN for op in ops), 2 if mode == 'group32p' else 1)
                commits = [i for i, op in enumerate(ops) if op[0] == COMMIT]
                self.assertEqual(len(commits), 4 if mode == 'group32p' else 3)
                current_stage = -1
                for op in ops:
                    if op[0] == WAIT:
                        current_stage = op[5]
                    if op[0] == COPY and mode != 'flat64p':
                        self.assertEqual(op[1] // 32, int(current_stage >= 3))

    def test_native_support_is_explicit(self):
        self.assertIsNone(Case().unsupported())
        for c in (Case(direction='read'), Case(builder='simt'), Case(jetties='48_16'), Case(suite='probe')):
            self.assertIsNotNone(c.unsupported())
        self.assertEqual(len(list(matrix('grouped'))), 80)
        self.assertEqual(len(list(matrix('paced'))), 72)
        self.assertEqual(len(list(matrix('bandwidth', 8))), 288)
        with self.assertRaisesRegex(ValueError, 'pre_aggregated requires clos_only'):
            Case(layout='pre_aggregated').validate()
        with self.assertRaises(ValueError):
            replace(Case(suite='paced'), bs=32, mode='group32p').validate()


if __name__ == '__main__':
    unittest.main()
