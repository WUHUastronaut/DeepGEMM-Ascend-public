"""Aggregate one synchronized EP64 round. All timestamps use 1 GHz device cycles."""
from statistics import median
from math import ceil

RANKS, CORES, BLOCKS = 64, 32, 24
WIDTH = 4 + 2 * BLOCKS
REMOTE_ROWS = 56 * 6 * 16
USEFUL = REMOTE_ROWS * 5280
ENCODED = REMOTE_ROWS * 5632


def reduce_rank(rank, lanes, offset, error):
    if not 0 <= rank < RANKS or len(lanes) != CORES or error < 0:
        raise ValueError(f'invalid rank or clock model on rank {rank}')
    for core, lane in enumerate(lanes):
        if len(lane) != WIDTH:
            raise ValueError('truncated trace')
        start, first, last, packets = lane[:4]
        expected = 6 if core // 8 == (rank // 8) % 4 else 12
        if not 0 < start <= first <= last or packets != expected:
            raise ValueError(f'incomplete send or CQ drain on rank {rank} core {core}')
        previous = 0
        for block, (detected, ready) in enumerate(zip(lane[4::2], lane[5::2])):
            if not previous < detected <= ready:
                raise ValueError(f'invalid receive on rank {rank} core {core} block {block}')
            previous = ready
    return dict(rank=rank, error=error, entry=min(x[0] for x in lanes) + offset,
                first=min(x[1] for x in lanes) + offset, last=max(x[2] for x in lanes) + offset,
                arrival=[max(x[i] for x in lanes) + offset for i in range(4, WIDTH, 2)],
                ready=[max(x[i] for x in lanes) + offset for i in range(5, WIDTH, 2)])


def summarize(records):
    if sorted(r['rank'] for r in records) != list(range(RANKS)):
        raise ValueError('missing or duplicate rank')
    start = min(r['first'] for r in records)
    entry = min(r['entry'] for r in records)
    end = max(max(r['arrival']) for r in records)
    uncertainty = 2 * max(r['error'] for r in records)
    if end - start <= uncertainty or min(min(r['arrival']) for r in records) < start:
        raise ValueError('inconsistent or unresolved cross-rank timing')
    ready = [max(r['ready'][b] for r in records) for b in range(BLOCKS)]
    gap = max(b - a for r in records for a, b in zip(r['ready'], r['ready'][1:]))
    return dict(clos_us=(end - start) / 1000, useful_GBps=USEFUL / (end - start),
                encoded_GBps=ENCODED / (end - start), clock_bound_us=uncertainty / 1000,
                first_issue_us=(start - entry) / 1000, issue_span_us=(max(r['last'] for r in records) - start) / 1000,
                first_arrival_us=(max(r['arrival'][0] for r in records) - start) / 1000,
                first_ready_us=(ready[0] - entry) / 1000, wave_ready_us=(max(ready[:2]) - entry) / 1000,
                max_gap_us=gap / 1000, all_ready_us=(ready[-1] - entry) / 1000)


def distribution(rounds):
    result = {}
    for key in rounds[0]:
        values = sorted(row[key] for row in rounds)
        result[key] = dict(median=median(values), p95=values[ceil(.95 * len(values)) - 1],
                           minimum=values[0], maximum=values[-1])
    return result
