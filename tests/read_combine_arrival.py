"""Extract comparable EP64 Combine observations from one diagnostic rank trace."""
import csv
import json
import re
import sys
from pathlib import Path


def read_case(path):
    bs = int(re.search(r'_bs(\d+)_', path.parent.name)[1])
    rank = int(re.fullmatch(r'rank(\d+)_timer.csv', path.name)[1])
    alignment = json.loads(path.with_suffix('.json').read_text())['metadata']['clock_alignment']
    with path.open() as stream:
        events = list(csv.DictReader(stream))

    def points(families, edge, lane=None):
        return sorted(int(row[edge + '_cycle']) for row in events
                      if row['family'] in families and (lane is None or row['lane'] == lane))

    gate = alignment.get('combine_release_cycle')
    origin = gate if gate is not None else alignment['reference_cycle']

    def relative(cycle):
        return (cycle + alignment['offset_cycles'] - origin) / 1000

    credits = points({'AIV_COMBINE_WAIT', 'AIV_SHARED_GMM2_WAIT'}, 'end')
    sent = points({'AIV_COMBINE_BLOCK', 'AIV_MTE_SEND_ISSUE', 'AIV_COMBINE_URMA_SEND'}, 'start')
    accepted = points({'AIV_TOKEN_CONFIRMED'}, 'start')
    probes = [row for row in events if row['family'] == 'AIC_TOKEN_VISIBLE']
    if len(accepted) != bs or {int(row['core']) for row in probes} != {0, 1} or len(probes) != 2:
        raise ValueError(f'rank {rank}, BS {bs}: incomplete payload observations')
    if gate is not None and not (relative(credits[-1]) < 0 <= relative(sent[0])):
        raise ValueError(f'rank {rank}, BS {bs}: computation or send crossed release')
    return dict(rank=rank, bs=bs, origin=origin, clock_err_us=alignment['error_bound_cycles']/1000,
                urma=bool(points({'AIV_COMBINE_URMA_SEND'}, 'end')), mem64=bool(points({'AIV_MTE_SEND_ISSUE'}, 'end')),
                credit_last=relative(credits[-1]), send_first=relative(sent[0]),
                probe_start=max(relative(int(row['start_cycle'])) for row in probes),
                visible_last=max(relative(int(row['end_cycle'])) for row in probes),
                confirm_first=relative(accepted[0]), confirm_half=relative(accepted[bs//2-1]),
                confirm_last=relative(accepted[-1]))


if __name__ == '__main__':
    print(json.dumps([read_case(p) for p in Path(sys.argv[1]).glob('case*/rank*_timer.csv')]))
