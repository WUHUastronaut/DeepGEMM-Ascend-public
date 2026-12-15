"""One fixed inline-flag WRITE baseline. Launch via torchrun on eight 8-device hosts."""
import argparse
from hashlib import shake_128
import json
import os
from pathlib import Path

from metrics import RANKS, CORES, WIDTH, distribution, reduce_rank, summarize


def payload(epoch, rank, token):
    return shake_128(f'{epoch}/{rank}/{token}'.encode()).digest(5280)


def fixture(epoch, rank):
    # Reference from balanced_route_ids: enumerate the top-k stream in token order.
    local = [payload(epoch, rank, t) for t in range(1024)]
    source_tokens = [[] for _ in range(6)]
    for k in range(1024 * 6):
        dst = k % RANKS
        if dst == rank:
            source_tokens[(k // RANKS) % 6].append(k // 6)
    expected = []
    for slots in source_tokens:
        for row in range(1024):
            source, slot = divmod(row * 17 % 1024, len(slots))
            expected.append(payload(epoch, source, slots[slot]))

    def pack(data):
        return bytearray(b''.join(t[:5120] for t in data) + b''.join(t[5120:] for t in data))
    return pack(local), pack(expected)


def run(output):
    import torch
    import torch_npu  # noqa: F401
    import torch.distributed as dist
    from deep_gemm import _C
    from deep_gemm.mega.clock_align import ClockAlign

    local = int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE']) != 64 or int(os.environ['LOCAL_WORLD_SIZE']) != 8:
        raise ValueError('requires 8 hosts with 8 ranks each')
    torch.npu.set_device(local)
    dist.init_process_group('hccl')
    group = dist.group.WORLD
    rank = dist.get_rank()
    device = torch.device('npu', local)
    if rank % 8 != local:
        raise ValueError('expected contiguous ranks on each host')
    comm = group._get_backend(device).get_hccl_comm_name(rank)
    handle = _C.SymmBuffer(rank, RANKS, comm, _C._dispatch_baseline_bytes)
    handle.prepare_combine_urma([i // 8 for i in range(RANKS)])
    clock = ClockAlign(group, 200000)
    trace = torch.empty((CORES, WIDTH), device=device, dtype=torch.int64)
    results = []
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    for epoch in range(1, 31):
        source, expected = fixture(epoch, rank)
        handle.buffer[:len(source)].copy_(torch.frombuffer(source, dtype=torch.int8))
        trace.zero_()
        with clock.launch('dispatch_baseline') as (model, launch):
            _C._dispatch_baseline(handle, rank, epoch, trace, launch)
        # ClockAlign synchronizes the stream and gathers the release time from all
        # ranks before any of them can overwrite the input or the previous inbox.
        actual = handle.buffer[-len(expected):].cpu()
        ok = torch.equal(actual, torch.frombuffer(expected, dtype=torch.int8))
        header = torch.tensor([int(ok), model['offset_cycles'], model['error_bound_cycles']],
                              dtype=torch.int64, device=device)
        sample = torch.cat((header, trace.flatten()))
        gathered = torch.empty(RANKS * sample.numel(), dtype=torch.int64, device=device)
        dist.all_gather_into_tensor(gathered, sample)
        records = []
        for peer, data in enumerate(gathered.view(RANKS, -1).cpu().tolist()):
            if not data[0]:
                raise RuntimeError(f'epoch {epoch}, rank {peer}: output X or scale mismatch')
            lanes = [data[i:i+WIDTH] for i in range(3, len(data), WIDTH)]
            records.append(reduce_rank(peer, lanes, data[1], data[2]))
        summary = summarize(records)
        if epoch > 5:
            results.append(summary)
        if rank == 0:
            start = min(r['first'] for r in records)
            timeline = [dict(block=b,
                             detected_us=(max(r['arrival'][b] for r in records) - start) / 1000,
                             ready_us=(max(r['ready'][b] for r in records) - start) / 1000)
                        for b in range(24)]
            report = dict(epoch=epoch, warmup=epoch <= 5, release_skew_cycles=model['release_skew_cycles'],
                          ranks=records, metrics=summary, blocks_from_first_issue=timeline)
            (output / f'epoch-{epoch:02}.json').write_text(json.dumps(report))
    if rank == 0:
        final = dict(verified_epochs=30, retained=len(results), metrics=distribution(results))
        (output / 'summary.json').write_text(json.dumps(final, indent=2))
        print(json.dumps(final))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
