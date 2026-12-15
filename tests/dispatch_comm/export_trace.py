"""Export verified Dispatch rounds to Perfetto-compatible Chrome Trace JSON."""
import argparse
import json
from pathlib import Path

from metrics import BLOCKS, distribution, summarize


def trace_events(records, epoch):
    metrics = summarize(records)
    entry = min(r['entry'] for r in records)
    start = min(r['first'] for r in records)
    events = []

    def tracks(pid, title, names):
        events.append(dict(ph='M', name='process_name', pid=pid, tid=0, args=dict(name=title)))
        for i, name in enumerate(names, 1):
            events.append(dict(ph='M', name='thread_name', pid=pid, tid=pid*10+i, args=dict(name=name)))

    def event(pid, track, name, begin, end=None, **args):
        e = dict(cat='Dispatch', pid=pid, tid=pid*10+track, name=name, ts=(begin-entry)/1000,
                 args=dict(epoch=epoch, from_first_issue_us=(begin-start)/1000, **args))
        if end is None or end == begin:
            e.update(ph='i', s='t')
        elif end > begin:
            e.update(ph='X', dur=(end-begin)/1000)
        else:
            raise ValueError('negative interval')
        events.append(e)

    def blocks(pid, ranks):
        previous = None
        for b in range(BLOCKS):
            rx = max(ranks, key=lambda r: r['arrival'][b])
            done = max(ranks, key=lambda r: r['ready'][b])
            detect, ready = rx['arrival'][b], done['ready'][b]
            if ready < detect or (previous is not None and detect <= previous):
                raise ValueError('invalid receiver timestamps')
            args = dict(block=b, expert=b//4, detection_rank=rx['rank'], ready_rank=done['rank'],
                        detected_us=(detect-start)/1000, ready_us=(ready-start)/1000)
            event(pid, 2, f'B{b:02} detected', detect, **args)
            event(pid, 3, f'B{b:02} ready', ready, **args)
            if previous is not None:
                event(pid, 4, f'B{b:02} ready gap', previous, ready, **args)
            previous = ready

    tracks(1, f'EP64 · epoch {epoch:02}', ['CLOS window', 'Last detection', 'All ready',
                                           'Ready intervals', 'First wave'])
    event(1, 1, 'First issue → last detection', start, max(r['arrival'][-1] for r in records), **metrics)
    event(1, 5, 'Entry → B01 ready', entry, max(r['ready'][1] for r in records))
    blocks(1, records)
    for r in sorted(records, key=lambda x: x['rank']):
        rank = r['rank']
        pid = rank + 2
        tracks(pid, f'Rank {rank:02} · node {rank//8} NPU {rank%8}',
               ['TX', 'RX detected', 'Output ready', 'Ready intervals'])
        event(pid, 1, 'Entry → first issue', r['entry'], r['first'], clock_error_ns=r['error'])
        event(pid, 1, 'First → last issue', r['first'], r['last'], packets=336)
        blocks(pid, [r])
    return dict(traceEvents=events, displayTimeUnit='ns')


def export(folder):
    summary = json.loads((folder/'summary.json').read_text())
    reports = []
    for epoch in range(1, 31):
        report = json.loads((folder/f'epoch-{epoch:02}.json').read_text())
        if (report['epoch'] != epoch or report['warmup'] != (epoch <= 5)
                or report['metrics'] != summarize(report['ranks'])):
            raise ValueError(f'inconsistent epoch {epoch}')
        if epoch > 5:
            reports.append(report)
    if summary != dict(verified_epochs=30, retained=25, metrics=distribution([r['metrics'] for r in reports])):
        raise ValueError('incomplete or inconsistent run')
    selected = sorted(reports, key=lambda r: r['metrics']['clos_us'])[12]
    dest = folder/'perfetto'
    dest.mkdir(exist_ok=True)
    for report in reports:
        trace = trace_events(report['ranks'], report['epoch'])
        filename = dest/f"epoch-{report['epoch']:02}.json"
        filename.write_text(json.dumps(trace, separators=(',', ':')), encoding='utf-8')
    return selected


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder
    selected = export(folder)
    print(folder/'perfetto'/f"epoch-{selected['epoch']:02}.json")
