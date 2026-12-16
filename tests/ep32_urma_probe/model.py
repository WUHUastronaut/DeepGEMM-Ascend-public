"""URMA lane comparison at 60 KiB per destination, using the BS64/TopK6 routing for EP32."""
from collections import Counter

WORLD, BS, TOPK, ROW_BYTES = 32, 64, 6, 5120
ROWS, WORKERS, WORDS = 12, 16, 64
SOURCE_BYTES = BS * ROW_BYTES
BUFFER_BYTES = (BS + 192) * ROW_BYTES
TARGETS = [8, 12, 16, 20, 24, 28]


def tokens(peer, world=WORLD):
    return [(peer + ordinal * world) // TOPK for ordinal in range(ROWS)]


def payload(sender, token, iteration):
    return bytes((sender * 17 + token * 7 + byte * 13 + (byte // 251) * 19 +
                  iteration * 23) % 127 + 1 for byte in range(ROW_BYTES))


def validate_plan(world=WORLD, targets=None):
    assert world in (16, 32)
    targets = list(targets) if targets is not None else (TARGETS if world == 32 else [8, 12])
    assert targets and len(targets) == len(set(targets)) and all(8 <= p < world for p in targets)
    full_routes = {peer: [] for peer in range(world)}
    for token in range(BS):
        for choice in range(TOPK):
            full_routes[(token * TOPK + choice) % world].append(token)
    # Keep 12 rows / 60 KiB at either world size. EP16 samples the first half
    # of each peer's 24-row route; this is a matched P2P diagnostic.
    reference = Counter((peer, token) for peer in range(world)
                        for token in full_routes[peer][:ROWS])
    inverse = Counter((peer, token) for peer in range(world) for token in tokens(peer, world))
    assert reference == inverse and all(len(set(tokens(peer, world))) == ROWS for peer in range(world))
    for senders in [1, 8]:
        covered = set()
        for sender in range(senders):
            for ordinal in range(ROWS):
                offset = (BS + (sender % 8) * 24 + ordinal) * ROW_BYTES
                assert SOURCE_BYTES <= offset < offset + ROW_BYTES <= BUFFER_BYTES
                assert offset not in covered
                covered.add(offset)
    return dict(world=world, bs_per_rank=BS, topk=TOPK, row_bytes=ROW_BYTES,
                active_senders=1, active_workers_per_sender=1, launched_blocks_per_rank=WORKERS,
                rows_per_sender=ROWS, bytes_per_sender=ROWS * ROW_BYTES, targets=targets,
                source_tokens_by_peer={str(peer):tokens(peer,world) for peer in targets},
                cases=len(targets) * (2 if world == 32 else 1), warmups=2, samples=5, profile_samples=1,
                workers=[0, 1] if world == 32 else [0],
                worker_lanes=[1, 0] if world == 32 else [0],
                lane_bw_coeffs=[6, 2] if world == 32 else None,
                endpoint_selection="bandwidth coefficient 6/2" if world == 32 else "first UBC_CTP link",
                measurement="matched URMA destination/lane probe, not full all-to-all bandwidth")


if __name__ == "__main__":
    import json
    print(json.dumps(validate_plan()))
