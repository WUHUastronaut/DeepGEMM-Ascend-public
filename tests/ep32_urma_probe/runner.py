"""Four-host EP32 URMA destination/lane probe; all ranks calibrate and verify."""
import argparse
from contextlib import contextmanager
import ctypes as ct
from datetime import timedelta
import faulthandler
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import statistics
import time

from model import (BS, ROW_BYTES, ROWS, WORKERS, WORDS, SOURCE_BYTES,
                   BUFFER_BYTES, TARGETS, tokens, validate_plan)

parser = argparse.ArgumentParser()
parser.add_argument("--world", type=int, choices=[16, 32], default=32)
parser.add_argument("--peers", nargs="+", type=int)
parser.add_argument("--clock-endpoint")
parser.add_argument("--clock-domain", type=int, default=100)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--artifacts", type=Path, required=True)
args = parser.parse_args()
WORLD = args.world
plan = validate_plan(WORLD, args.peers)
selected_peers = plan["targets"]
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
checkpoint("startup_joining")
startup_store = dist.TCPStore(os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]) + 1,
                             WORLD, rank == 0, timeout=timedelta(seconds=150))
checkpoint("device_initializing")
faulthandler.dump_traceback_later(45, repeat=False)
torch.npu.set_device(local)
faulthandler.cancel_dump_traceback_later()
startup_store.set("ready/%d" % rank, json.dumps(dict(rank=rank, local_device=local, time=time.time())))
checkpoint("device_ready_waiting")
startup_store.wait(["ready/%d" % r for r in range(WORLD)])
ready = [json.loads(startup_store.get("ready/%d" % r)) for r in range(WORLD)]
assert [r["rank"] for r in ready] == list(range(WORLD))
assert all(r["local_device"] == r["rank"] % 8 for r in ready)
(out / "startup.json").write_text(json.dumps(dict(device_ready=ready,
    inherited_ld_preload=os.environ.get("LD_PRELOAD")), indent=2))
checkpoint("hccl_initializing")
dist.init_process_group("hccl", timeout=timedelta(seconds=120))
group = dist.group.WORLD


def gather(value):
    rows = [None] * WORLD
    dist.all_gather_object(rows, value)
    return rows


root = args.artifacts.resolve()
deployment = json.loads((root / "manifest.json").read_text())
assert deployment["world"] == WORLD, "kernel world does not match process group"
comm = group._get_backend(torch.device("npu", local)).get_hccl_comm_name(rank)
checkpoint("arena_initializing")
arena = _C.SymmBuffer(rank, WORLD, comm, BUFFER_BYTES)
assert len(arena.buffer_ptrs) == WORLD and arena.buffer_ptrs[rank] == arena.buffer.data_ptr()
checkpoint("urma_initializing")
arena._prepare_combine_urma([r // 8 for r in range(WORLD)])
channels = arena._urma_channel_ptr
assert channels != 0
ticks = torch.empty((WORKERS, WORDS), dtype=torch.int64, device="npu")
lib = ct.CDLL(str(root / "launcher.so"))
lib.ep32_urma_open.argtypes = [ct.c_char_p, ct.c_char_p, ct.POINTER(ct.c_void_p)]
lib.ep32_urma_send.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_uint32,
                                ct.c_uint32, ct.c_uint32, ct.c_void_p, ct.c_void_p, ct.c_uint32]
lib.ep32_urma_close.argtypes = [ct.c_void_p]
for name in ["open", "send", "close"]:
    getattr(lib, "ep32_urma_" + name).restype = ct.c_int
handle = ct.c_void_p()
rc = lib.ep32_urma_open(str(root / "perf.o").encode(), str(root / "profile.o").encode(), ct.byref(handle))
assert rc == 0, "ACL binary load rc=" + str(rc)
checkpoint("clock_initializing")
session = clock.Session(rank=rank, world_size=WORLD, device=local,
                        endpoint=args.clock_endpoint or os.environ.get("MASTER_ADDR", "7.248.102.57") + ":49754",
                        domain=args.clock_domain,
                        transport="memory", timeout_ms=15000)
manifest = dict(plan=plan, clock_package=version("tilexr"),
                clock_module_sha256=hashlib.sha256(Path(clock.__file__).read_bytes()).hexdigest(),
                rank=rank, actual_world=dist.get_world_size(),
                native_peer_count=len(arena.buffer_ptrs), transport="urma",
                lanes=dict(lane0_bw_coeff=6, lane1_bw_coeff=2) if WORLD == 32 else dict(lane0_bw_coeff=None),
                endpoint_selection=plan["endpoint_selection"], owners_per_lane=32,
                jetty_layout="combine_lane(worker, rank, %d)" % WORLD, batches=[8, 4],
                deployment=deployment)
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
stream = torch.npu.current_stream()
summary = []
byte = np.arange(ROW_BYTES, dtype=np.int64)


def token_payload(sender, token, iteration):
    return ((sender * 17 + token * 7 + byte * 13 + byte // 251 * 19 + iteration * 23)
            % 127 + 1).astype(np.int8)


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


def profile_trace(raw, info, peer, worker, lane):
    labels = ["INIT"] + [name for _ in range(2) for name in
              ["WQE_BUFFER_WAIT", "WQE_BUILD", "SQ_COPY_ISSUE", "SQ_COPY_WAIT", "DOORBELL"]] + ["CQ_WAIT"]
    boundaries = [raw[0], *raw[2:2 + len(labels) - 1], raw[1]]
    assert all(value > 0 for value in boundaries)
    assert all(b >= a for a, b in zip(boundaries, boundaries[1:]))
    events = [dict(ph="M", name="process_name", pid=rank, args=dict(name="rank00 / node0")),
              dict(ph="M", name="thread_name", pid=rank, tid=1000,
                   args=dict(name="URMA worker %d / lane%d -> rank%02d" % (worker, lane, peer)))]
    for name, start, end in zip(labels, boundaries, boundaries[1:]):
        events.append(dict(ph="X", name=name, cat="URMA", pid=rank, tid=1000,
                           ts=(start + info["offset_cycles"] - info["reference_cycle"]) / info["cycles_per_us"],
                           dur=(end - start) / info["cycles_per_us"], args=dict(peer=peer, sender=rank, worker=worker, lane=lane)))
    return dict(traceEvents=events, displayTimeUnit="us"), boundaries[-1] - boundaries[-2]


try:
    for peer, worker in [(p, w) for p in selected_peers for w in plan["workers"]]:
        lane = 1 if WORLD == 32 and worker == 0 else 0
        case = "peer%02d-lane%d" % (peer, lane)
        measured = []
        for iteration in range(8):
            profile = iteration == 7
            checkpoint("payload_preparing", peer=peer, worker=worker, lane=lane, iteration=iteration)
            tag = peer * 16 + iteration
            arena.buffer.zero_()
            if rank == 0:
                data = np.stack([token_payload(rank, token, tag) for token in range(BS)])
                arena.buffer[:SOURCE_BYTES].copy_(torch.from_numpy(data.reshape(-1)).to("npu"))
            reference = np.zeros(BUFFER_BYTES - SOURCE_BYTES, dtype=np.int8)
            if rank == peer:
                for ordinal, token in enumerate(plan["source_tokens_by_peer"][str(peer)]):
                    reference[ordinal * ROW_BYTES:(ordinal + 1) * ROW_BYTES] = token_payload(0, token, tag)
            ticks.zero_()
            stream.synchronize()
            dist.barrier()
            checkpoint("clock_aligning", peer=peer, worker=worker, lane=lane, iteration=iteration)
            with aligned() as info:
                rc = lib.ep32_urma_send(handle, arena.buffer.data_ptr(), channels,
                                         rank, peer, worker, ticks.data_ptr(), int(stream.npu_stream), int(profile))
                assert rc == 0, "ACL kernel launch rc=" + str(rc)
            stream.synchronize()
            dist.barrier()
            raw = ticks.cpu().tolist()
            actual = arena.buffer[SOURCE_BYTES:].cpu()
            valid = torch.equal(actual, torch.from_numpy(reference))
            if not valid:
                received = actual.numpy()
                bad = np.flatnonzero(received != reference)
                (out / "mismatch.json").write_text(json.dumps(dict(
                    rank=rank, world=WORLD, peer=peer, worker=worker, lane=lane, iteration=iteration,
                    mismatched_bytes=int(bad.size), source_tokens=plan["source_tokens_by_peer"][str(peer)],
                    examples=[dict(offset=int(i), expected=int(reference[i]), actual=int(received[i]))
                              for i in bad[:8]])))
            active = rank == 0
            own = dict(rank=rank, valid=valid, active=active, reference_cycle=info["reference_cycle"],
                       error_bound_cycles=info["error_bound_cycles"], cycles_per_us=info["cycles_per_us"])
            if active:
                assert raw[worker][63] == lane
                assert raw[worker][0] > 0 and raw[worker][1] > raw[worker][0]
                own.update(start=raw[worker][0] + info["offset_cycles"], end=raw[worker][1] + info["offset_cycles"])
            rows = gather(own)
            assert len(rows) == WORLD and {r["rank"] for r in rows} == set(range(WORLD))
            assert all(r["valid"] for r in rows), "payload verification failed"
            assert len({r["reference_cycle"] for r in rows}) == 1
            assert len({r["cycles_per_us"] for r in rows}) == 1
            duration = (rows[0]["end"] - rows[0]["start"]) / info["cycles_per_us"]
            record = dict(peer=peer, worker=worker, lane=lane, iteration=iteration, profile=profile, global_us=duration,
                          valid=True, clock=info, ticks=raw[worker] if active else None)
            with (out / "rounds.jsonl").open("a") as log:
                log.write(json.dumps(record) + "\n")
            if 2 <= iteration < 7:
                measured.append(duration)
            if profile and active:
                trace, cq_wait = profile_trace(raw[worker], info, peer, worker, lane)
                (out / (case + ".perfetto.json")).write_text(json.dumps(trace))
                (out / (case + "-profile.json")).write_text(json.dumps(
                    dict(global_us=duration, cq_wait_us=cq_wait / info["cycles_per_us"], clock=info, ticks=raw[worker])))
        result = dict(case=case, worker=worker, lane=lane, bw_coeff=(2 if lane == 1 else 6) if WORLD == 32 else None,
                      peer=peer, target_node=peer // 8, target_local_device=peer % 8,
                      senders=1, workers_per_sender=1, bytes_per_sender=61440,
                      samples=len(measured), p50_us=statistics.median(measured),
                      min_us=min(measured), max_us=max(measured), status="PASS")
        assert len(measured) == 5
        summary.append(result)
        (out / "partial-summary.json").write_text(json.dumps(summary))
    checkpoint("measurements_complete")
    (out / "measurement-summary.json").write_text(json.dumps(summary))
except Exception as exc:
    (out / "failure.json").write_text(json.dumps(dict(error=str(exc)[:800], completed_cases=len(summary))))
    raise
finally:
    checkpoint("kernel_closing")
    torch.npu.synchronize()
    close_rc = lib.ep32_urma_close(handle)
    checkpoint("clock_closing", kernel_close_rc=close_rc)
    session.close()
    del arena
    checkpoint("group_closing")
    dist.destroy_process_group()
    checkpoint("closed")
if len(summary) == plan["cases"]:
    assert close_rc == 0
    (out / "summary.json").write_text(json.dumps(summary))
    if rank == 0:
        print(json.dumps(summary), flush=True)
