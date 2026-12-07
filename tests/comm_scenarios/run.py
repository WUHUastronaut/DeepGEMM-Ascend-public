#!/usr/bin/env python3
"""List, inspect or execute communication workloads using DeepGEMM's native backend."""
import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import statistics

from cases import COPY, JETTIES, Case, describe, matrix, plans


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument('--list', action='store_true', help='list a suite without importing torch')
    action.add_argument('--plan', action='store_true', help='emit one rank operation table on CPU')
    action.add_argument('--run', action='store_true', help='execute with torchrun on Ascend950')
    p.add_argument('--suite', choices=('bandwidth', 'controls', 'grouped', 'paced', 'probe'), default='bandwidth')
    p.add_argument('--world', type=int, choices=(8, 64), default=64)
    p.add_argument('--matrix', action='store_true', help='execute all selected cases in a suite')
    p.add_argument('--bs', type=int, choices=(32, 64, 128, 256, 512, 1024))
    p.add_argument('--hidden', type=int, default=5120)
    p.add_argument('--direction', choices=('read', 'write'))
    p.add_argument('--dtype', choices=('bf16', 'fp8_scale'))
    p.add_argument('--plane', choices=('clos_only', 'fullmesh_only', 'clos_fullmesh'))
    p.add_argument('--mode', choices=('flat64p', 'group32p', 'group32p_nodrain'))
    p.add_argument('--pack', type=int, choices=range(1, 5))
    p.add_argument('--batch', type=int, choices=(4, 8, 16, 32))
    p.add_argument('--pause-us', type=int)
    p.add_argument('--wait-stages', type=int)
    p.add_argument('--scope', choices=('peer', 'expert_peer'))
    p.add_argument('--layout', choices=('direct', 'pre_aggregated'))
    p.add_argument('--builder', choices=('single', 'simt', 'simd'))
    p.add_argument('--probe', choices=('normal', 'wrap'))
    p.add_argument('--jetties', choices=('native', '48_16', '24_24', '16_16', '16_8', '8_8', '16_0'), default='native')
    p.add_argument('--rank', type=int, default=0, help='CPU plan rank; torchrun owns runtime ranks')
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--samples', type=int, default=10)
    p.add_argument('--output', type=Path, default=Path('results/comm_scenarios.jsonl'))
    return p


def selected(args):
    filters = {name: getattr(args, name) for name in (
        'bs', 'direction', 'dtype', 'plane', 'mode', 'pack', 'batch', 'scope', 'layout', 'builder', 'probe')
        if getattr(args, name) is not None}
    overrides = dict(hidden=args.hidden, jetties=args.jetties)
    for name in ('pause_us', 'wait_stages'):
        if getattr(args, name) is not None:
            overrides[name] = getattr(args, name)
    if args.list or args.matrix:
        for case in matrix(args.suite, args.world):
            if all(getattr(case, k) == v for k, v in filters.items()):
                yield replace(case, **overrides)
    else:
        defaults = dict(suite=args.suite, world=args.world,
                        plane='fullmesh_only' if args.world == 8 else 'clos_fullmesh')
        if args.suite == 'paced':
            defaults.update(scope='peer', pause_us=10)
        if args.suite == 'probe':
            defaults.update(builder='simt', probe='normal',
                            plane='fullmesh_only' if args.world == 8 else 'clos_only')
        if args.suite == 'controls':
            defaults.update(plane='clos_only')
        if args.direction == 'read' and args.dtype is None:
            defaults.update(dtype='fp8_scale')
        yield Case(**(defaults | filters | overrides))


def run_case(c, args, group):
    import torch
    import torch.distributed as dist
    from deep_gemm import _C
    from deep_gemm.mega.clock_align import ClockAlign
    from deep_gemm.mega.timer import CYCLES_PER_US

    rank, world = dist.get_rank(), dist.get_world_size()
    if world != c.world or int(os.environ['LOCAL_WORLD_SIZE']) != 8:
        raise ValueError('run with eight ranks per host and the selected world size')
    all_plans = plans(c)
    plan = all_plans[rank]
    device = torch.device('npu', torch.npu.current_device())
    name = group._get_backend(device).get_hccl_comm_name(rank)
    handle = _C.SymmBuffer(rank, world, name, plan['region_bytes'])
    force_urma = c.suite == 'probe'
    use_urma = c.plane != 'fullmesh_only' or force_urma
    hosts = [] if force_urma and c.plane == 'fullmesh_only' else [r // 8 for r in range(world)]
    created_channels = None
    if use_urma:
        six, two = (0, 0) if c.jetties == 'native' else JETTIES[c.jetties]
        created_channels = _C._prepare_comm_scenario(handle, hosts, six, two)
    trace = torch.full((c.owner_count, 10), -1, dtype=torch.int64, device=device)
    ops = torch.tensor(plan['operations'], dtype=torch.int64, device=device)
    bounds = torch.tensor(plan['bounds'], dtype=torch.int64, device=device)
    align = ClockAlign(group, lead_us=1000000)
    words_per_row = c.row_bytes // 4
    src_words = len(plan['source_ids']) * words_per_row
    recv_start = plan['source_rows'] * words_per_row
    recv_words = len(plan['receive_ids']) * words_per_row
    words = handle.buffer.view(torch.int32)

    def pattern(ids, epoch):
        # Encode route, word position and epoch so stale/cross-peer/partial writes fail.
        rows = torch.tensor(ids, dtype=torch.int64, device=device)[:, None]
        columns = torch.arange(words_per_row, dtype=torch.int64, device=device)[None, :]
        value = ((rows * 65537 + columns + epoch * 1000003) & 0x7fffffff).to(torch.int32)
        return torch.where(rows < 0, -1, value).flatten()

    durations = []
    for iteration in range(args.warmup + args.samples):
        epoch = iteration + 1
        words.fill_(-1)
        words[:src_words].copy_(pattern(plan['source_ids'], epoch))
        torch.npu.synchronize()
        dist.barrier(group)
        start, stop = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)

        def launch():
            _C._run_comm_scenario(handle, ops, bounds, rank, c.direction == 'read', use_urma,
                                  c.pause_us * CYCLES_PER_US, c.row_bytes,
                                  -1 if c.jetties == 'native' else JETTIES[c.jetties][0],
                                  ('single', 'simt', 'simd').index(c.builder), force_urma, trace)

        if iteration < args.warmup:
            launch()  # Also compile the JIT kernel before any timed release.
        else:
            with align.launch('comm_scenario') as (_, before):
                before()
                start.record()
                launch()
                stop.record()
                stop.synchronize()
            durations.append(start.elapsed_time(stop) * 1000)
        torch.npu.synchronize()
        dist.barrier(group)  # All senders retired before any receiver validates/reuses a slot.
        expected_receive = pattern(plan['receive_ids'], epoch)
        expected_source = pattern(plan['source_ids'], epoch)
        receive_valid = torch.equal(words[recv_start:recv_start + recv_words], expected_receive)
        source_valid = torch.equal(words[:src_words], expected_source)
        valid = receive_valid and source_valid
        if c.suite == 'probe':
            for row in trace.cpu().tolist():
                if row[0] < 0:
                    continue
                depth, cq_depth, initial, initial_cq, wrap_head, wrap_cq, final, final_cq, sq_tail, cq_tail = row
                valid &= sq_tail == final and cq_tail == final_cq and final_cq > initial_cq
                if c.probe == 'wrap':
                    valid &= wrap_head % depth == depth - 1 and wrap_cq % cq_depth == cq_depth - 1
        passed = torch.tensor([int(valid)], dtype=torch.int32, device=device)
        dist.all_reduce(passed, op=dist.ReduceOp.MIN, group=group)
        if passed.item() != 1:
            detail = dict(rank=rank, epoch=epoch, local_valid=valid,
                          receive_equal=receive_valid, source_equal=source_valid, regions=[])
            if not receive_valid or not source_valid:
                for name, actual, expected, ids, gpu_equal in (
                    ('receive', words[recv_start:recv_start + recv_words], expected_receive, plan['receive_ids'], receive_valid),
                    ('source', words[:src_words], expected_source, plan['source_ids'], source_valid),
                ):
                    if gpu_equal:
                        continue
                    actual_cpu, expected_cpu = actual.cpu(), expected.cpu()
                    bad = (actual_cpu != expected_cpu).nonzero().flatten()
                    region = dict(name=name, gpu_equal=gpu_equal, d2h_bad_words=bad.numel())
                    if bad.numel():
                        word = int(bad[0].item())
                        row = word // words_per_row
                        route = ids[row]
                        sender = route % 64 if route >= 0 else None
                        region.update(first_word=word, row=row, route=route, sender_rank=sender,
                                      plane=('guard' if route < 0 else
                                             'fullmesh' if sender // 8 == rank // 8 else 'clos'),
                                      expected=int(expected_cpu[word].item()), actual=int(actual_cpu[word].item()))
                    detail['regions'].append(region)
            print('COMM_MISMATCH ' + json.dumps(detail), flush=True)
            raise RuntimeError(f'payload mismatch at epoch {epoch}; local rank {rank} valid={valid}')

    local = torch.tensor(durations, dtype=torch.float32, device=device)
    gathered = torch.empty(world * args.samples, dtype=local.dtype, device=device)
    dist.all_gather_into_tensor(gathered, local, group=group)
    rank_us = gathered.reshape(world, args.samples).cpu().tolist()
    totals = {'clos': 0, 'fullmesh': 0}
    for actor, item in enumerate(all_plans):
        for opcode, peer, _, _, count, _ in item['operations']:
            if opcode == COPY:
                totals['fullmesh' if actor // 8 == peer // 8 else 'clos'] += count
    totals['total'] = totals['clos'] + totals['fullmesh']
    slowest = [max(values) for values in zip(*rank_us)]
    return dict(case=asdict(c), status='passed', backend=f'native_urma_{c.direction}+mte' if use_urma else 'native_mte',
                channel_policy=('native_combine_lane_6_2_rank_staggered' if c.jetties == 'native' else c.jetties) if use_urma else None,
                created_channels=created_channels, queue_trace=trace.cpu().tolist(),
                warmup=args.warmup, samples=args.samples, rank_us=rank_us,
                slowest_rank_us=dict(min=min(slowest), median=statistics.median(slowest), max=max(slowest)),
                payload_bytes=totals, bandwidth_gb_s_per_rank={
                    plane: [count / (us * 1000 * world) for us in slowest] for plane, count in totals.items()})


def main():
    p = parser()
    args = p.parse_args()
    chosen = list(dict.fromkeys(selected(args)))
    if not chosen:
        p.error('no cases match the selection')
    if args.warmup < 1 or args.samples < 1:
        p.error('warmup and samples must be positive')
    try:
        for c in chosen:
            c.validate()
    except ValueError as error:
        p.error(str(error))
    if args.list:
        for c in chosen:
            print(json.dumps(describe(c)))
        return
    if args.plan:
        if not 0 <= args.rank < args.world:
            p.error('rank outside world')
        if len(chosen) != 1:
            p.error('--plan describes one case; omit --matrix')
        print(json.dumps(describe(chosen[0]) | dict(rank=args.rank, plan=plans(chosen[0])[args.rank])))
        return
    if not args.matrix and chosen[0].unsupported():
        p.error(chosen[0].unsupported())
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from datetime import timedelta
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('hccl', timeout=timedelta(minutes=10))
    try:
        for c in chosen:
            c.validate()
            if c.unsupported():
                receipt = describe(c) | dict(status='unsupported')
            else:
                receipt = run_case(c, args, dist.group.WORLD)
            if dist.get_rank() == 0:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open('a') as output:
                    output.write(json.dumps(receipt) + '\n')
                print(json.dumps(receipt), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
