"""Logical-window and peer-offset contract for the MEM mapping comparison."""
ROW_BYTES, BS, ROWS, WORDS, WORKERS = 5120, 64, 12, 64, 16
WINDOW_BYTES = (BS + 192) * ROW_BYTES
EXTRA_BYTES = 1024 * 1024
# Reference memory-only domain: 8 MiB workspace, 4 MiB flags, 1 MiB padding,
# and a 512-byte barrier slot. Our business view uses only WINDOW_BYTES.
DOMAIN_BYTES = 13 * 1024 * 1024 + 512
MODES = ['hccl_exact', 'hccl_padded', 'hccl_shifted', 'ipc_padded', 'ipc_shifted', 'tilexr_domain']


def logical_mapping(raw, mapped, rank, stride, allocation_bytes):
    world = len(mapped)
    assert world in (16, 32) and 0 <= rank < world
    assert mapped[rank] == raw and all(p > 0 for p in mapped)
    assert stride in (0, 1024)
    assert WINDOW_BYTES + (world - 1) * stride <= allocation_bytes
    local = raw + rank * stride
    peers = [pointer + peer * stride for peer, pointer in enumerate(mapped)]
    offsets = [pointer - local for pointer in peers]
    assert offsets[rank] == 0 and all(-(1 << 63) <= x < (1 << 63) for x in offsets)
    return local, offsets


def source_tokens(peer, world):
    return [(peer + ordinal * world) // 6 for ordinal in range(ROWS)]


def targets(world):
    assert world in (16, 32)
    return [peer for node in range(1, world // 8) for peer in (node * 8, node * 8 + 4)]
