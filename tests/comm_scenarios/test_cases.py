import unittest
from dataclasses import replace

from cases import COMMIT, COPY, DRAIN, WAIT, JETTIES, Case, matrix, placement, plans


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
        received = [[-1] * len(p['receive_ids']) for p in table]
        seen = set()
        for rank, plan in enumerate(table):
            for opcode, peer, local, remote, size, sges in plan['operations']:
                if opcode != COPY:
                    continue
                self.assertLessEqual(size, c.pack * c.row_bytes)
                self.assertEqual(size % c.row_bytes, 0)
                sender, receiver = (rank, peer) if c.direction == 'write' else (peer, rank)
                src, dst = (local, remote) if c.direction == 'write' else (remote, local)
                src //= c.row_bytes
                dst = dst // c.row_bytes - plan['source_rows']
                for offset in range(size // c.row_bytes):
                    src_row = src + offset * (2 if sges and c.direction == 'write' else 1)
                    dst_row = dst + offset * (2 if sges and c.direction == 'read' else 1)
                    key = receiver, dst_row
                    self.assertNotIn(key, seen)
                    seen.add(key)
                    received[receiver][dst_row] = table[sender]['source_ids'][src_row]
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

    def test_sgl_read_write_and_gaps(self):
        for direction in ('read', 'write'):
            for builder in ('simt', 'simd'):
                for pack in range(1, 5):
                    c = Case(bs=32, direction=direction, builder=builder, pack=pack, jetties='16_8')
                    with self.subTest(case=c):
                        self.check_transfer(c)
                    for probe in (('normal', 'wrap') if pack > 1 else ('normal',)):
                        self.check_transfer(replace(c, suite='probe', probe=probe, plane='clos_only'))

    def test_jetty_allocation_preserves_traffic(self):
        baseline = sum(len(rows) for rows in placement(Case(bs=32)).values())
        for allocation, (six, two) in JETTIES.items():
            c = Case(bs=32, jetties=allocation)
            self.check_transfer(c)
            count = 0
            used = set()
            for rank, plan in enumerate(plans(c)):
                self.assertEqual(len(plan['bounds']), six + two + 8)
                for owner, (start, end) in enumerate(zip(plan['bounds'], plan['bounds'][1:])):
                    for op, peer, _, _, size, _ in plan['operations'][start:end]:
                        if op != COPY:
                            continue
                        count += size // c.row_bytes
                        if peer // 8 == rank // 8:
                            self.assertGreaterEqual(owner, six + two)
                        else:
                            self.assertLess(owner, six + two)
                            used.add(owner)
            self.assertEqual(count, baseline)
            self.assertEqual(used, set(range(six + two)))

    def test_native_support_is_explicit(self):
        self.assertIsNone(Case().unsupported())
        for c in (Case(direction='read'), Case(builder='simt'), Case(jetties='48_16'), Case(suite='probe', builder='simd')):
            self.assertIsNone(c.unsupported())
        self.assertEqual(len(list(matrix('grouped'))), 80)
        self.assertEqual(len(list(matrix('paced'))), 72)
        self.assertEqual(len(list(matrix('bandwidth', 8))), 288)
        with self.assertRaisesRegex(ValueError, 'pre_aggregated requires clos_only'):
            Case(layout='pre_aggregated').validate()
        with self.assertRaises(ValueError):
            replace(Case(suite='paced'), bs=32, mode='group32p').validate()


if __name__ == '__main__':
    unittest.main()
