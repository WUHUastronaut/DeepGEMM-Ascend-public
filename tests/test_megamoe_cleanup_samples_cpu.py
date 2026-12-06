"""Validate that deferred-cleanup timing cannot omit work or pair different launches."""
import csv
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

path = Path(__file__).resolve().parents[1] / 'deep_gemm/testing/bench.py'
spec = importlib.util.spec_from_file_location('cleanup_bench', path)
bench = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bench
spec.loader.exec_module(bench)


class CleanupSamplesTest(unittest.TestCase):
    def fixture(self, root, *, missing=False, other_stream=False, overlap=False):
        (root / 'hash_dic.slice_0').write_text('11:mega_moe_impl\n12:mega_moe_cleanup_impl\n')
        tasks, pmus = [], []
        entries = [(1, 11, 100, 200), (2, 12, 250, 280),
                   (3, 11, 1000, 1100), (4, 12, 1150, 1180)]
        for task, name, start, end in entries:
            if missing and task == 4:
                continue
            if overlap and task == 2:
                start, end = 1050, 1080
            record = [0] * 28
            record[7:12] = [8 if other_stream and task == 2 else 7, task, 0, 0, name]
            tasks.append(bench._TaskRecord._struct.pack(*record))
            record = [0] * 26
            record[2], record[4], record[6] = task, 100, 1
            record[24:26] = [start, end]
            pmus.append(bench._PmuRecord._struct.pack(*record))
        (root / 'task_track.slice_0').write_bytes(b''.join(tasks))
        # File record order need not match execution order.
        (root / 'ffts_profile.data').write_bytes(b''.join(reversed(pmus)))

    def parse(self, root):
        return bench._parse_ffts_profile(root, root / 'samples.csv', 'mega_moe_impl', 2,
                                         'mega_moe_cleanup_impl')

    def test_span_includes_cleanup_and_launch_gap(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            profiles = self.parse(root)
            with (root / 'samples.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r['task_id'] for r in rows], ['1', '3'])
            self.assertEqual([r['cleanup_task_id'] for r in rows], ['2', '4'])
            for row in rows:
                self.assertAlmostEqual(float(row['duration_us']), .1)
                self.assertAlmostEqual(float(row['cleanup_duration_us']), .03)
                self.assertAlmostEqual(float(row['span_duration_us']), .18)
            self.assertAlmostEqual(profiles['mega_moe_impl'].dur_us, .1)

    def test_incomplete_or_mispaired_capture_is_rejected(self):
        for option in ('missing', 'other_stream', 'overlap'):
            with self.subTest(option=option), TemporaryDirectory() as directory:
                root = Path(directory)
                self.fixture(root, **{option: True})
                with self.assertRaises(RuntimeError):
                    self.parse(root)

    def test_original_single_kernel_csv_stays_compatible(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            bench._parse_ffts_profile(root, root / 'samples.csv', 'mega_moe_impl', 2)
            with (root / 'samples.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertNotIn('span_duration_us', rows[0])


if __name__ == '__main__':
    unittest.main()
