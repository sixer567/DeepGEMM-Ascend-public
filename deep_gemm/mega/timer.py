"""Allocate and decode native MegaMoE traces. The decoder does not require torch."""

import argparse
from array import array
import csv
import json
from pathlib import Path
import sys


# Keep in sync with include/deep_gemm/mega_moe_timer.hpp.
TIMER_PROTOCOL_VERSION = 11
FIXED_NAMES = [
    'KERNEL_TIMING', 'AIV_METADATA', 'AIC_METADATA_WAIT', 'AIC_END_SYNC',
    'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC', 'AIV_FINAL_REDUCE_POLL',
]
DYNAMIC_NAMES_V4 = [
    'AIV_DISPATCH_WAIT', 'AIV_DISPATCH_ISSUE', 'AIV_DISPATCH_SYNC',
    'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE', 'AIC_GMM1_WAIT',
    'AIC_GMM2_WAIT', 'AIC_GMM1_ISSUE', 'AIC_GMM2_ISSUE', 'AIC_SHARED_GMM1_ISSUE',
    'AIC_SHARED_GMM2_ISSUE', 'AIV_SWIGLU_ISSUE', 'AIV_SHARED_SWIGLU_ISSUE',
    'AIV_COMBINE_WAIT', 'AIV_SHARED_GMM2_WAIT', 'AIV_COMBINE_ISSUE', 'AIV_REDUCE_ISSUE',
    'AIV1_SCHED_POLL',
]
WORK_FAMILIES = ('AIV_DISPATCH_BLOCK', 'AIV_SWIGLU_TILE', 'AIV_SHARED_SWIGLU_TILE', 'AIV_COMBINE_BLOCK')
LEGACY_ISSUES = ('AIV_DISPATCH_ISSUE', 'AIV_SWIGLU_ISSUE', 'AIV_SHARED_SWIGLU_ISSUE', 'AIV_COMBINE_ISSUE')
_REPLACEMENTS = dict(zip(LEGACY_ISSUES, WORK_FAMILIES))
DYNAMIC_NAMES = [_REPLACEMENTS.get(name, name) for name in DYNAMIC_NAMES_V4]
MAX_DYNAMIC_ITER = 8192
N_CORE_COUNT = 96
COUNTERS_PER_CORE = ((len(FIXED_NAMES) + len(DYNAMIC_NAMES) * MAX_DYNAMIC_ITER) * 2 + 15) // 16 * 16
DYNAMIC_ITER_PER_CORE = (len(DYNAMIC_NAMES) + 15) // 16 * 16
N_TIMING_COUNTER = N_CORE_COUNT * COUNTERS_PER_CORE
N_TIMING_COUNT_END = N_TIMING_COUNTER + N_CORE_COUNT * DYNAMIC_ITER_PER_CORE
MAX_TAGGED_ITER = 256
TAG_FAMILIES_V4 = ('AIV_DISPATCH_WAIT', 'AIV_DISPATCH_ISSUE', 'AIV_DISPATCH_SYNC', 'AIC_GMM1_ISSUE')
TAG_FAMILIES = ('AIV_DISPATCH_WAIT', 'AIV_DISPATCH_SYNC', 'AIC_GMM1_ISSUE')
TAGS_PER_CORE = len(TAG_FAMILIES) * MAX_TAGGED_ITER
V4_BUFFER_SIZE = N_TIMING_COUNT_END + N_CORE_COUNT * len(TAG_FAMILIES_V4) * MAX_TAGGED_ITER
WORK_TAG_BASE = N_TIMING_COUNT_END + N_CORE_COUNT * TAGS_PER_CORE
WORK_TAGS_PER_CORE = len(WORK_FAMILIES) * MAX_DYNAMIC_ITER
V8_BUFFER_SIZE = WORK_TAG_BASE + (N_CORE_COUNT // 3) * WORK_TAGS_PER_CORE
SEND_NAMES = ('AIV_DISPATCH_SEND_INIT', 'AIV_DISPATCH_SOURCE_WAIT', 'AIV_DISPATCH_PEER_WAIT',
              'AIV_DISPATCH_PACK', 'AIV_DISPATCH_WRITE_ISSUE')
SEND_TIMING_BASE = V8_BUFFER_SIZE
SEND_COUNTERS_PER_CORE = len(SEND_NAMES) * MAX_DYNAMIC_ITER * 2
SEND_COUNTS_BASE = SEND_TIMING_BASE + (N_CORE_COUNT // 3) * SEND_COUNTERS_PER_CORE
SEND_TAG_BASE = SEND_COUNTS_BASE + (N_CORE_COUNT // 3) * len(SEND_NAMES)
SEND_TAGS_PER_CORE = len(SEND_NAMES) * MAX_DYNAMIC_ITER
TOTAL_BUFFER_SIZE = SEND_TAG_BASE + (N_CORE_COUNT // 3) * SEND_TAGS_PER_CORE
VERSION_OFFSET = COUNTERS_PER_CORE - 1
CYCLES_PER_US = 1000  # asc_get_system_cycle uses the 1 GHz system counter.

LANES = ('AIC', 'AIV0', 'AIV1')
TRACKS_V8 = ('AIC_0', 'AIV_0', 'AIV_1_Dispatch', 'AIV_1_SwiGLU', 'AIV_1_Combine')
TRACKS = ('AIC_0', 'AIV_0', 'AIV_1_Dispatch_Recv', 'AIV_1_SwiGLU', 'AIV_1_Combine', 'AIV_1_Dispatch_Send')
WORK_TRACK = dict(zip(WORK_FAMILIES, (2, 3, 3, 4)))
AIV0_ONLY = {'AIV_METADATA', 'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE'}
AIV_BOTH = {'AIV_REDUCE_ISSUE', 'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC', 'AIV_FINAL_REDUCE_POLL'}
ENVELOPES = {'KERNEL_TIMING', 'AIV1_SCHED_POLL', 'AIV_FINAL_REDUCE_POLL'}


def allocate_timer(device):
    import torch

    return torch.zeros(TOTAL_BUFFER_SIZE, dtype=torch.int64, device=device)


def category(family):
    if family in WORK_FAMILIES:
        return 'completion'
    if family.endswith('_ISSUE'):
        return 'issue'
    if family.endswith('_WAIT'):
        return 'native_wait'
    if family.endswith('_SYNC'):
        return 'native_sync'
    if family.endswith('_POLL'):
        return 'poll_envelope'
    return 'scalar_envelope'


def _work_tag(raw, core, family, index):
    pos = WORK_TAG_BASE + core * WORK_TAGS_PER_CORE + WORK_FAMILIES.index(family) * MAX_DYNAMIC_ITER + index
    tag = int(raw[pos])
    block, n = tag & 0xffffff, (tag >> 24) & 0xffff
    rows, phase, pairs = (tag >> 40) & 0x3ff, (tag >> 50) & 3, (tag >> 52) & 15
    urma = (tag >> 56) & 1
    if tag >> 57 or not 1 <= rows <= 256 or pairs * 2 > rows:
        raise ValueError(f'invalid {family}[{index}] work tag {tag}')
    args = dict(m_block=block, rows=rows)
    if family in ('AIV_SWIGLU_TILE', 'AIV_SHARED_SWIGLU_TILE'):
        args['n_block'] = n
    else:
        args['pass_id'] = phase
        if family == 'AIV_DISPATCH_BLOCK':
            args['dispatch_pairs'] = pairs
        else:
            args['completion'] = 'CQ+MTE3' if urma else 'MTE3'
    return args


def _decode(raw, rank):
    if len(raw) not in (V4_BUFFER_SIZE, V8_BUFFER_SIZE, TOTAL_BUFFER_SIZE):
        raise ValueError(f'rank {rank}: expected {V4_BUFFER_SIZE}, {V8_BUFFER_SIZE} or {TOTAL_BUFFER_SIZE} int64 values, got {len(raw)}')
    legacy = len(raw) == V4_BUFFER_SIZE
    protocol = 4 if legacy else 8 if len(raw) == V8_BUFFER_SIZE else int(raw[VERSION_OFFSET])
    if protocol not in (4, 8, 9, 10, 11):
        raise ValueError(f'rank {rank}: unsupported timer version {protocol}')
    dynamic = DYNAMIC_NAMES_V4 if legacy else DYNAMIC_NAMES
    tags = TAG_FAMILIES_V4 if legacy else TAG_FAMILIES
    events = []
    for lane in range(N_CORE_COUNT):
        core, lane_idx = divmod(lane, len(LANES))
        base = lane * COUNTERS_PER_CORE
        count_base = N_TIMING_COUNTER + lane * DYNAMIC_ITER_PER_CORE
        version = int(raw[base + VERSION_OFFSET])
        if version != protocol:
            raise ValueError(f'rank {rank} lane {lane}: timer version {version}, expected {protocol}; '
                             'check that the kernel finished and the wheel/JIT headers match the decoder')
        first, last = int(raw[base]), int(raw[base + 1])
        if not 0 < first <= last:
            raise ValueError(f'rank {rank} lane {lane}: invalid kernel clock range {first}, {last}')

        def record(family, index, slot, optional=False):
            start, end = int(raw[base + slot * 2]), int(raw[base + slot * 2 + 1])
            if optional and start == end == 0:
                return
            if not first <= start <= end <= last:
                raise ValueError(f'rank {rank} lane {lane}: invalid {family}[{index}] range {start}, {end}')
            if family.startswith('AIC_'):
                allowed = (0,)
            elif family in AIV0_ONLY:
                allowed = (1,)
            elif family in AIV_BOTH:
                allowed = (1, 2)
            elif family.startswith(('AIV_', 'AIV1_')):
                allowed = (2,)
            else:
                allowed = (0, 1, 2)
            if lane_idx not in allowed:
                raise ValueError(f'rank {rank} lane {lane}: unexpected event {family}')
            tile, rows = None, None
            args = {}
            if family in WORK_FAMILIES:
                args = _work_tag(raw, core, family, index)
                if family != 'AIV_SHARED_SWIGLU_TILE':
                    tile = args['m_block']
                if family == 'AIV_DISPATCH_BLOCK':
                    rows = args['rows']
            elif family in tags and 0 <= index < MAX_TAGGED_ITER:
                tag = int(raw[N_TIMING_COUNT_END + (lane * len(tags) + tags.index(family)) * MAX_TAGGED_ITER + index])
                if tag < 2 or (family != 'AIV_DISPATCH_ISSUE' and tag & 1):
                    raise ValueError(f'rank {rank} lane {lane}: missing or invalid {family}[{index}] tile tag {tag}')
                tile = (tag >> 1) - 1
                if family == 'AIV_DISPATCH_ISSUE':
                    rows = 1 + (tag & 1)
            events.append((rank, core, LANES[lane_idx], family, index, start, end, tile, rows, args))

        for slot, family in enumerate(FIXED_NAMES):
            record(family, -1, slot, optional=slot != 0)
        for event_type, family in enumerate(dynamic):
            count = int(raw[count_base + event_type])
            if not 0 <= count <= MAX_DYNAMIC_ITER:
                raise ValueError(f'rank {rank} lane {lane}: {family} count {count} exceeds capacity '
                                 f'{MAX_DYNAMIC_ITER} or is invalid; refusing a truncated trace')
            offset = len(FIXED_NAMES) + event_type * MAX_DYNAMIC_ITER
            for index in range(count):
                record(family, index, offset + index)
        if protocol >= 9 and lane_idx == 2:
            for event_type, family in enumerate(SEND_NAMES):
                count = int(raw[SEND_COUNTS_BASE + core * len(SEND_NAMES) + event_type])
                if not 0 <= count <= MAX_DYNAMIC_ITER:
                    raise ValueError(f'rank {rank} core {core}: {family} count {count} exceeds capacity; refusing a truncated trace')
                for index in range(count):
                    slot = core * SEND_COUNTERS_PER_CORE + (event_type * MAX_DYNAMIC_ITER + index) * 2
                    start, end = int(raw[SEND_TIMING_BASE + slot]), int(raw[SEND_TIMING_BASE + slot + 1])
                    if not first <= start <= end <= last:
                        raise ValueError(f'rank {rank} core {core}: invalid {family}[{index}] range {start}, {end}')
                    tag = int(raw[SEND_TAG_BASE + core * SEND_TAGS_PER_CORE + event_type * MAX_DYNAMIC_ITER + index])
                    expert, chunk, peer, rows = ((tag >> shift) & 0xffff for shift in (0, 16, 32, 48))
                    # UINT16_MAX in the expert field denotes a cross-peer SIMT batch.
                    if expert == 0xffff and family in ('AIV_DISPATCH_PACK', 'AIV_DISPATCH_WRITE_ISSUE'):
                        args = dict(transport='urma', chunks=chunk, prefix=bool(peer), wqes=rows)
                        events.append((rank, core, 'AIV1', family, index, start, end, None, None, args))
                        continue
                    if tag < 0 or rows > 16 or (family in SEND_NAMES[2:] and rows == 0):
                        raise ValueError(f'rank {rank} core {core}: invalid {family}[{index}] send tag {tag}')
                    mte = protocol >= 10 and bool(peer & 0x8000)
                    if protocol >= 10:
                        peer &= 0x7fff
                    args = {} if family == SEND_NAMES[0] else dict(expert=expert, chunk=chunk, peer=peer, rows=rows,
                                                                 transport='mte' if mte else 'urma')
                    event_family = family
                    if mte:
                        if family == 'AIV_DISPATCH_PACK' and protocol >= 11:
                            event_family = 'AIV_DISPATCH_MTE_TOKEN_SEND'
                        elif family == 'AIV_DISPATCH_WRITE_ISSUE':
                            event_family = 'AIV_DISPATCH_MTE_BARRIER' if protocol >= 11 else 'AIV_DISPATCH_MTE_PUBLISH'
                    events.append((rank, core, 'AIV1', event_family, index, start, end, None, None, args))
    return protocol, events


def decode(raw, rank=0):
    """Preserve the nine-field event tuple used by offline analysis."""
    return [event[:9] for event in _decode(raw, rank)[1]]


def _track(lane, family):
    if lane == 'AIC':
        return None if family.endswith('_WAIT') else 0
    if lane == 'AIV0':
        return 1
    return 5 if family in SEND_NAMES or family in ('AIV_DISPATCH_MTE_PUBLISH', 'AIV_DISPATCH_MTE_TOKEN_SEND', 'AIV_DISPATCH_MTE_BARRIER') else WORK_TRACK.get(_REPLACEMENTS.get(family, family))


def export_trace(raw, directory, rank=0, clock_alignment=None):
    """Write a lossless cycle CSV and compact Chrome/Perfetto JSON for one rank."""
    protocol, events = _decode(raw, rank)
    tracks = TRACKS if protocol >= 9 else TRACKS_V8
    offset = clock_alignment['offset_cycles'] if clock_alignment else 0
    origin = clock_alignment['reference_cycle'] if clock_alignment else min(event[5] for event in events)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f'rank{rank:04d}_timer'
    with (directory / f'{stem}.csv').open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        details = ('m_block', 'n_block', 'pass_id', 'rows', 'dispatch_pairs', 'completion', 'expert', 'chunk', 'peer', 'transport', 'chunks', 'prefix', 'wqes')
        writer.writerow(('rank', 'core', 'lane', 'family', 'local_index', 'start_cycle', 'end_cycle',
                         'routed_tile', 'dispatch_rows', 'category', *details))
        for event in events:
            writer.writerow((*event[:9], category(event[3]), *(event[9].get(k) for k in details)))

    with (directory / f'{stem}.json').open('w', encoding='utf-8') as out:
        # Stream JSON records: don't keep a second full list of Python event objects.
        out.write('{"traceEvents":[')
        for lane in range(N_CORE_COUNT // len(LANES) * len(tracks)):
            core, lane_idx = divmod(lane, len(tracks))
            label = tracks[lane_idx]
            for name, args in (('thread_name', {'name': f'group_{core:02d}_{label}'}),
                               ('thread_sort_index', {'sort_index': lane})):
                if lane or name != 'thread_name':
                    out.write(',')
                json.dump(dict(ph='M', name=name, pid=rank, tid=lane, args=args), out, separators=(',', ':'))
        visible = 0
        for _, core, lane, family, index, start, end, tile, rows, details in events:
            track = _track(lane, family)
            if track is None:
                continue
            name = family if index < 0 else f'{family}_{index}'
            tid = core * len(tracks) + track
            duration = (end - start) / CYCLES_PER_US
            event = dict(ph='X', name=name, cat=category(family), pid=rank, tid=tid,
                         ts=(start + offset - origin) / CYCLES_PER_US)
            if family in ENVELOPES:
                # 包络与实际工作重叠，用同轨标记保留区间，避免查看器再堆一层泳道。
                event.update(ph='i', s='t', args={'duration_us': duration})
            else:
                event['dur'] = duration
            if details:
                event['args'] = details
            if tile is not None:
                event.setdefault('args', {})['routed_tile'] = tile
                if rows is not None:
                    event['args']['dispatch_rows'] = rows
            out.write(',')
            json.dump(event, out, separators=(',', ':'))
            visible += 1
        out.write('],"metadata":')
        json.dump(dict(timer_protocol=protocol, cycles_per_us=CYCLES_PER_US,
                       raw_event_count=len(events), visible_event_count=visible,
                       origin_cycle=origin, clock_alignment=clock_alignment,
                       kernel_span_us=(max(event[6] for event in events if event[3] == 'KERNEL_TIMING') -
                                       min(event[5] for event in events if event[3] == 'KERNEL_TIMING')) / CYCLES_PER_US,
                       envelopes='Thread markers carry the full interval in args.duration_us',
                       clock='rank0-calibrated' if clock_alignment else 'rank-relative; not synchronized across ranks',
                       issue='Scalar command issue, not hardware completion',
                       poll='Scalar polling envelopes can include useful work; gaps are not proof of idle hardware',
                       dispatch_sync='payload drain and progress submission; GMM1 issue marks consumer observation',
                       dispatch_send='Source wait ends at AIV1 ready observation, not AIV0 publication. '
                                     'Pack includes local MTE3 completion. Write issue ends after doorbell submission, not remote completion. '
                                     'MTE publish ends after its ordered tail transfer. Peer wait protects previous inbox readers.',
                       tags=f'Work spans carry full M/N or pass tags. Early issue/wait tags cover {MAX_TAGGED_ITER} records.',
                       index='sequence within this lane and event family, not a global tile ID'),
                  out, separators=(',', ':'))
        out.write('}\n')
    return len(events)


def main():
    parser = argparse.ArgumentParser(description='Decode a little-endian int64 timer buffer without an NPU')
    parser.add_argument('raw', type=Path, help='raw snapshot, e.g. timer.cpu().numpy().tofile(path)')
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--rank', default=0, type=int)
    args = parser.parse_args()
    size = args.raw.stat().st_size
    if size not in (V4_BUFFER_SIZE * 8, V8_BUFFER_SIZE * 8, TOTAL_BUFFER_SIZE * 8):
        parser.error(f'expected a v4, v8, v9 or v{TIMER_PROTOCOL_VERSION} timer buffer')
    raw = array('q')
    with args.raw.open('rb') as stream:
        raw.fromfile(stream, size // 8)
    if sys.byteorder != 'little':
        raw.byteswap()
    print(f'{export_trace(raw, args.out_dir, args.rank)} events written to {args.out_dir}')


if __name__ == '__main__':
    main()
