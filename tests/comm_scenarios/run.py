#!/usr/bin/env python3
"""List communication scenarios and construct rank operation tables on CPU."""
import argparse
from dataclasses import replace
from itertools import product
import json

from cases import Case, describe, jetty_counts, matrix, plans


def jetty_arg(value):
    try:
        jetty_counts(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return value.replace(':', '_')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument('--list', action='store_true', help='list a suite without importing torch')
    action.add_argument('--plan', action='store_true', help='emit one rank operation table on CPU')
    p.add_argument('--suite', choices=('bandwidth', 'controls', 'grouped', 'paced', 'probe'), default='bandwidth')
    p.add_argument('--world', type=int, default=64)
    p.add_argument('--local-world', type=int, default=8, help='ranks per host; variable only for probe')
    p.add_argument('--bs', type=int, choices=(32, 64, 128, 256, 512, 1024))
    p.add_argument('--hidden', type=int, default=5120)
    p.add_argument('--direction', choices=('read', 'write'))
    p.add_argument('--dtype', choices=('bf16', 'fp8_scale'))
    p.add_argument('--plane', choices=('clos_only', 'fullmesh_only', 'clos_fullmesh'))
    p.add_argument('--mode', choices=('flat64p', 'group32p', 'group32p_nodrain'))
    p.add_argument('--pack', type=int, choices=range(1, 5))
    p.add_argument('--batch', type=int, choices=(4, 8, 16, 32))
    p.add_argument('--pause-us', type=int, nargs='+')
    p.add_argument('--wait-stages', type=int, nargs='+')
    p.add_argument('--scope', choices=('peer', 'expert_peer'))
    p.add_argument('--layout', choices=('direct', 'pre_aggregated'))
    p.add_argument('--builder', choices=('single', 'simt', 'simd'))
    p.add_argument('--probe', choices=('normal', 'wrap'))
    p.add_argument('--jetties', type=jetty_arg, nargs='+', default=['native'], help='native or SIX:TWO; accepts named SIX_TWO layouts')
    p.add_argument('--sge-layout', choices=('auto', 'contiguous', 'discrete'), nargs='+', default=['auto'])
    p.add_argument('--read-working-set-mib', type=int, nargs='+',
                   help='READ source target: matrix defaults to 128 MiB, single cases to 0 (one slot)')
    p.add_argument('--rank', type=int, default=0, help='rank whose CPU plan is emitted')
    return p


def selected(args):
    filters = {name: getattr(args, name) for name in (
        'bs', 'direction', 'dtype', 'plane', 'mode', 'pack', 'batch', 'scope', 'layout', 'builder', 'probe')
        if getattr(args, name) is not None}
    axes = dict(jetties=args.jetties, sge_layout=args.sge_layout)
    for name in ('pause_us', 'wait_stages', 'read_working_set_mib'):
        if getattr(args, name) is not None:
            axes[name] = getattr(args, name)
    # The source paced runner used single-SGE only; allow the native builders
    # as explicit selections without filtering away its entire matrix.
    if args.suite == 'paced' and 'builder' in filters:
        axes['builder'] = [filters.pop('builder')]
    choices = [dict(zip(axes, values), hidden=args.hidden) for values in product(*axes.values())]
    if args.list:
        seen = set()
        for case in matrix(args.suite, args.world, args.local_world):
            if all(getattr(case, k) == v for k, v in filters.items()):
                for overrides in choices:
                    candidate = replace(case, local_world=args.local_world, **overrides)
                    if candidate.read_working_set_mib and candidate.direction != 'read':
                        continue
                    if candidate.sge_layout == 'discrete' and candidate.builder == 'single':
                        continue
                    # Merged groups cannot wait past the end of their phase.
                    limit = candidate.stages // 2 if candidate.mode == 'group32p' else candidate.stages
                    if candidate.suite == 'paced' and candidate.wait_stages >= limit:
                        continue
                    if candidate not in seen:
                        seen.add(candidate)
                        yield candidate
    else:
        defaults = dict(suite=args.suite, world=args.world, local_world=args.local_world,
                        plane='fullmesh_only' if args.world == 8 else 'clos_fullmesh')
        if args.suite == 'paced':
            defaults.update(scope='peer', pause_us=10)
        if args.suite == 'probe':
            defaults.update(builder='simt', probe='normal',
                            plane='fullmesh_only' if args.world <= args.local_world else 'clos_only')
        if args.suite == 'controls':
            defaults.update(plane='clos_only')
        if args.direction == 'read' and args.dtype is None:
            defaults.update(dtype='fp8_scale')
        for overrides in choices:
            yield Case(**(defaults | filters | overrides))


def main():
    p = parser()
    args = p.parse_args()
    chosen = list(dict.fromkeys(selected(args)))
    if not chosen:
        p.error('no cases match the selection')
    try:
        for c in chosen:
            c.validate()
    except ValueError as error:
        p.error(str(error))
    if args.list:
        for c in chosen:
            print(json.dumps(describe(c)))
        return
    if not 0 <= args.rank < args.world:
        p.error('rank outside world')
    if len(chosen) != 1:
        p.error('--plan describes one case; select one value per option')
    c = chosen[0]
    print(json.dumps(describe(c) | dict(rank=args.rank, plan=plans(c)[args.rank])))


if __name__ == '__main__':
    main()
