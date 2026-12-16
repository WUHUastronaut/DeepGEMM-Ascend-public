"""MEM allocation, rank-offset and independent-IPC comparison."""
import argparse
from contextlib import contextmanager
import ctypes as ct
from datetime import timedelta
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import statistics
import time

from model import (BS, ROW_BYTES, ROWS, WORKERS, WORDS, WINDOW_BYTES,
                   DOMAIN_BYTES, MODES, logical_mapping, source_tokens, targets)
from memory import Native, IndependentIPC
from tilexr_domain import TileXRDomain


parser = argparse.ArgumentParser()
parser.add_argument("--world", type=int, choices=[16, 32], default=16)
parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES[:-1])
parser.add_argument("--peers", nargs="+", type=int)
parser.add_argument("--clock-endpoint")
parser.add_argument("--clock-domain", type=int, default=100)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--artifacts", type=Path, required=True)
args = parser.parse_args()
assert len(args.modes) == len(set(args.modes)), "duplicate modes would overwrite case artifacts"
WORLD = args.world
selected_peers = args.peers if args.peers is not None else targets(WORLD)
assert selected_peers and len(selected_peers) == len(set(selected_peers))
assert all(8 <= peer < WORLD for peer in selected_peers), "select remote targets for rank 0"
rank = int(os.environ["RANK"])
local = int(os.environ["LOCAL_RANK"])
out = args.output / ("rank%02d" % rank)
out.mkdir(parents=True, exist_ok=False)


def checkpoint(stage, **fields):
    (out / "progress.json").write_text(json.dumps(dict(stage=stage, time=time.time(), **fields)))


checkpoint("imports")
import numpy as np
import torch
import torch_npu
import torch.distributed as dist
from deep_gemm import _C
from tilexr import clock

assert int(os.environ["WORLD_SIZE"]) == WORLD and int(os.environ["LOCAL_WORLD_SIZE"]) == 8
checkpoint("device_initializing")
torch.npu.set_device(local)
checkpoint("hccl_initializing")
dist.init_process_group("hccl", timeout=timedelta(seconds=120))
group = dist.group.WORLD


def gather(value):
    rows = [None] * WORLD
    dist.all_gather_object(rows, value)
    return rows


root = args.artifacts.resolve()
comm = group._get_backend(torch.device("npu", local)).get_hccl_comm_name(rank)
checkpoint("arena_initializing")
exact = _C.SymmBuffer(rank, WORLD, comm, WINDOW_BYTES)
padded = _C.SymmBuffer(rank, WORLD, comm, DOMAIN_BYTES)
assert len(exact.buffer_ptrs) == WORLD and len(padded.buffer_ptrs) == WORLD
native = Native(root / "launcher.so")
handle = ct.c_void_p()
native("open", str(root / "perf.o").encode(), str(root / "profile.o").encode(), ct.byref(handle))
ticks = torch.empty((WORKERS, WORDS), dtype=torch.int64, device="npu")
ipc = None
tilexr_domain = None
offsets = arena = None
checkpoint("clock_initializing")
session = clock.Session(rank=rank, world_size=WORLD, device=local,
                        endpoint=args.clock_endpoint or os.environ.get("MASTER_ADDR", "7.248.102.57") + ":49778",
                        domain=args.clock_domain,
                        transport="memory", timeout_ms=15000)
manifest = dict(world=WORLD, bs=BS, topk=6, rows=ROWS, bytes_per_sender=ROWS * ROW_BYTES,
                active_senders=1, active_workers=1, modes=args.modes, targets=selected_peers,
                clock_package=version("tilexr"),
                clock_module_sha256=hashlib.sha256(Path(clock.__file__).read_bytes()).hexdigest(),
                rank=rank, actual_world=dist.get_world_size(), native_peer_count=len(exact.buffer_ptrs),
                window_bytes=WINDOW_BYTES, domain_allocation_bytes=DOMAIN_BYTES,
                tilexr_reference_revision="59d0a90dd38263fde5dac5b374dd8990bf3e8d2f",
                deployment=json.loads((root / "manifest.json").read_text()))
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
stream = torch.npu.current_stream()
summary = []
layouts = []
byte = np.arange(ROW_BYTES, dtype=np.int64)


def token_payload(sender, token, iteration):
    return ((sender * 17 + token * 7 + byte * 13 + byte // 251 * 19 + iteration * 23)
            % 127 + 1).astype(np.uint8)


@contextmanager
def aligned():
    stream.synchronize()
    result = session.synchronize()
    target = session.deadline_after(200000000)
    info = dict(offset_cycles=result.local.offset_cycles,
                error_bound_cycles=result.local.error_bound_cycles,
                cycles_per_us=result.cycles_per_second / 1e6,
                reference_cycle=target, generation=result.generation,
                parent_ranks=list(result.parent_ranks), edge_transports=list(result.edge_transports))
    wait = session.sleep_at(target, stream=stream)
    yield info
    released = wait.read()
    flag = torch.tensor([int(released.missed_deadline)], device="npu", dtype=torch.int64)
    dist.all_reduce(flag)
    assert flag.item() == 0, "missed TileXR release deadline"
    info["release_cycle"] = released.reference_release_cycle


def profile_trace(raw, info, peer):
    labels = ["INIT"] + [name for _ in range(ROWS) for name in
              ["UB_CREDIT_WAIT", "MTE2_ISSUE", "MTE2_TO_MTE3_WAIT", "MTE3_ISSUE"]] + ["MTE3_DRAIN"]
    boundaries = [raw[0], *raw[2:2 + len(labels) - 1], raw[1]]
    assert all(value > 0 for value in boundaries)
    assert all(b >= a for a, b in zip(boundaries, boundaries[1:]))
    events = [dict(ph="M", name="process_name", pid=rank, args=dict(name="rank00 / node0")),
              dict(ph="M", name="thread_name", pid=rank, tid=1000,
                   args=dict(name="MEM worker 0 -> rank%02d" % peer))]
    for name, start, end in zip(labels, boundaries, boundaries[1:]):
        events.append(dict(ph="X", name=name, cat="MEM", pid=rank, tid=1000,
                           ts=(start + info["offset_cycles"] - info["reference_cycle"]) / info["cycles_per_us"],
                           dur=(end - start) / info["cycles_per_us"], args=dict(peer=peer, sender=rank, worker=0)))
    return dict(traceEvents=events, displayTimeUnit="us"), boundaries[-1] - boundaries[-2]


try:
    for mode in args.modes:
        checkpoint("domain_preparing", mode=mode)
        stride = 1024 if mode.endswith("shifted") else 0
        if mode == "tilexr_domain":
            if tilexr_domain is None:
                tilexr_domain = TileXRDomain(Path(clock.__file__).parent / "lib/libtile-comm.so",
                    rank, WORLD, os.environ["MASTER_ADDR"] + ":49776", domain=101)
            # These are already logical pointers from TileXR. Do not shift again.
            raw_pointer, mapped = tilexr_domain.local, tilexr_domain.peers
            capacity = WINDOW_BYTES + 4096
        elif mode.startswith("ipc"):
            if ipc is None:
                ipc = IndependentIPC(native, gather, rank, local, DOMAIN_BYTES)
            raw_pointer, mapped, capacity = ipc.raw, ipc.mapped, ipc.capacity
        else:
            arena = exact if mode == "hccl_exact" else padded
            raw_pointer, mapped, capacity = arena.buffer.data_ptr(), arena.buffer_ptrs, arena.buffer.nbytes
        local_pointer, deltas = logical_mapping(raw_pointer, mapped, rank, stride, capacity)
        offsets = torch.tensor(deltas, dtype=torch.int64, device="npu")
        layouts.append(dict(mode=mode, stride=stride, verification_bytes=capacity,
                            allocation_bytes=None if mode == "tilexr_domain" else capacity,
                            domain_owner="TileXR" if mode == "tilexr_domain" else "probe/HCCL",
                            guard_scope="logical window plus 4096 bytes" if mode == "tilexr_domain" else "whole allocation",
                            tilexr_library_sha256=tilexr_domain.library_sha256 if mode == "tilexr_domain" else None,
                            local_view_low21=raw_pointer & 0x1fffff, local_logical_low21=local_pointer & 0x1fffff,
                            peer_logical_low21=[(p + r * stride) & 0x1fffff for r, p in enumerate(mapped)],
                            peer_table_sha256=hashlib.sha256(json.dumps(list(mapped)).encode()).hexdigest()))
        (out / "layouts.json").write_text(json.dumps(layouts, indent=2))
        for peer in selected_peers:
            measured = []
            for iteration in range(8):
                profile = iteration == 7
                checkpoint("payload_preparing", mode=mode, peer=peer, iteration=iteration)
                tag = peer * 16 + iteration
                native("fill", raw_pointer, capacity, 0xa5)
                native("fill", local_pointer, WINDOW_BYTES, 0)
                expected = np.full(capacity, 0xa5, dtype=np.uint8)
                shift = rank * stride
                expected[shift:shift + WINDOW_BYTES] = 0
                if rank == 0:
                    data = np.stack([token_payload(0, token, tag) for token in range(BS)])
                    native("upload", local_pointer, data.ctypes.data, data.nbytes)
                    expected[shift:shift + BS * ROW_BYTES] = data.reshape(-1)
                if rank == peer:
                    for ordinal, token in enumerate(source_tokens(peer, WORLD)):
                        begin = shift + (BS + ordinal) * ROW_BYTES
                        expected[begin:begin + ROW_BYTES] = token_payload(0, token, tag)
                ticks.zero_()
                stream.synchronize()
                dist.barrier()
                checkpoint("clock_aligning", mode=mode, peer=peer, iteration=iteration)
                with aligned() as info:
                    rc = native.lib.epmap_send(handle, local_pointer, offsets.data_ptr(),
                                             rank, peer, WORLD, ticks.data_ptr(), int(stream.npu_stream), int(profile))
                    assert rc == 0, "ACL kernel launch rc=" + str(rc)
                stream.synchronize()
                dist.barrier()
                raw = ticks.cpu().tolist()
                actual = np.empty(capacity, dtype=np.uint8)
                native("download", actual.ctypes.data, raw_pointer, capacity)
                valid = bool(np.array_equal(actual, expected))
                active = rank == 0
                own = dict(rank=rank, valid=valid, active=active, reference_cycle=info["reference_cycle"],
                           error_bound_cycles=info["error_bound_cycles"], cycles_per_us=info["cycles_per_us"])
                if active:
                    assert raw[0][0] > 0 and raw[0][1] > raw[0][0]
                    own.update(start=raw[0][0] + info["offset_cycles"], end=raw[0][1] + info["offset_cycles"])
                rows = gather(own)
                assert len(rows) == WORLD and {r["rank"] for r in rows} == set(range(WORLD))
                assert all(r["valid"] for r in rows), "payload verification failed"
                assert len({r["reference_cycle"] for r in rows}) == 1
                assert len({r["cycles_per_us"] for r in rows}) == 1
                duration = (rows[0]["end"] - rows[0]["start"]) / info["cycles_per_us"]
                record = dict(mode=mode, stride=stride, peer=peer, iteration=iteration, profile=profile, global_us=duration,
                              valid=True, clock=info, ticks=raw[0] if active else None)
                with (out / "rounds.jsonl").open("a") as log:
                    log.write(json.dumps(record) + "\n")
                if 2 <= iteration < 7:
                    measured.append(duration)
                if profile and active:
                    trace, drain = profile_trace(raw[0], info, peer)
                    (out / ("%s-peer%02d.perfetto.json" % (mode, peer))).write_text(json.dumps(trace))
                    (out / ("%s-peer%02d-profile.json" % (mode, peer))).write_text(json.dumps(
                        dict(global_us=duration, mte3_drain_us=drain / info["cycles_per_us"], clock=info, ticks=raw[0])))
            result = dict(mode=mode, stride=stride, verification_bytes=capacity,
                          allocation_bytes=None if mode == "tilexr_domain" else capacity, peer=peer, target_node=peer // 8, target_local_device=peer % 8,
                          senders=1, workers_per_sender=1, bytes_per_sender=61440,
                          samples=len(measured), p50_us=statistics.median(measured),
                          min_us=min(measured), max_us=max(measured), status="PASS")
            assert len(measured) == 5
            summary.append(result)
            (out / "partial-summary.json").write_text(json.dumps(summary))
    if ipc is not None:
        checkpoint("ipc_closing")
        stream.synchronize()
        dist.barrier()
        ipc.close()
        ipc = None
    if tilexr_domain is not None:
        checkpoint("tilexr_domain_closing")
        stream.synchronize()
        dist.barrier()
        tilexr_domain.close()
        tilexr_domain = None
        dist.barrier()
    checkpoint("measurements_complete")
    (out / "measurement-summary.json").write_text(json.dumps(summary))
except Exception as exc:
    (out / "failure.json").write_text(json.dumps(dict(error=str(exc)[:800], completed_cases=len(summary))))
    raise
finally:
    checkpoint("kernel_closing")
    torch.npu.synchronize()
    if tilexr_domain is not None:
        tilexr_domain.close()
        tilexr_domain = None
    close_rc = native.lib.epmap_close(handle)
    checkpoint("clock_closing", kernel_close_rc=close_rc)
    session.close()
    del offsets, exact, padded, arena
    checkpoint("group_closing")
    dist.destroy_process_group()
    checkpoint("closed")
if len(summary) == len(args.modes) * len(selected_peers):
    assert close_rc == 0
    (out / "summary.json").write_text(json.dumps(summary))
    if rank == 0:
        print(json.dumps(summary), flush=True)
