import unittest

from metrics import reduce_rank, summarize


def trace(rank):
    lanes = []
    for core in range(32):
        packets = 6 if core // 8 == (rank // 8) % 4 else 12
        lane = [1000, 2000, 40000, packets]
        for block in range(24):
            arrival = 10000 + 4000 * block
            lane.extend((arrival, arrival + 500))
        lanes.append(lane)
    return lanes


class TestDispatch(unittest.TestCase):
    def test_global_tail_and_local_gap(self):
        records = [reduce_rank(rank, trace(rank), 0, 75) for rank in range(63)]
        slow = trace(63)
        slow[31][-2:] = [106000, 107000]
        records.append(reduce_rank(63, slow, 1000, 100))
        result = summarize(records)
        self.assertEqual(result['clos_us'], 105)
        self.assertAlmostEqual(result['useful_GBps'], 28385280 / 105000)
        self.assertEqual(result['wave_ready_us'], 14.5)
        self.assertEqual(result['max_gap_us'], 8.5)
        self.assertEqual(result['all_ready_us'], 107)
        with self.assertRaises(ValueError):
            summarize(records[:-1])

    def test_incomplete_or_stale(self):
        for index in (1, 3, 4, -1):
            lanes = trace(0)
            lanes[7][index] = 0
            with self.assertRaises(ValueError):
                reduce_rank(0, lanes, 0, 10)
        records = [reduce_rank(r, trace(r), 0, 60000) for r in range(64)]
        with self.assertRaises(ValueError):
            summarize(records)

    def test_perfetto(self):
        from export_trace import trace_events
        records = [reduce_rank(r, trace(r), r, 20) for r in range(64)]
        events = trace_events(records, 8)['traceEvents']
        self.assertEqual(sum(e['ph'] == 'i' for e in events), 65*24*2)
        window = next(e for e in events if e['name'] == 'First issue → last detection')
        self.assertEqual(window['dur'], summarize(records)['clos_us'])
        tail = next(e for e in events if e['name'] == 'B23 detected' and e['pid'] == 1)
        self.assertEqual(tail['args']['detection_rank'], 63)
        self.assertAlmostEqual(tail['ts'], window['ts'] + window['dur'])
        records[0]['ready'][0] = 0
        with self.assertRaises(ValueError):
            trace_events(records, 8)
