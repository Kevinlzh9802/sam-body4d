"""Identity consistency repair of a Stage 1 mask folder, before the backward gap-fill (CPU only).

Rule of thumb of the dataset: people do not appear, vanish or teleport in the middle of a view.

  wrong prompt  a person's mask jumps both at the start and at the end of clip k (relative to the end of k-1 and the
                start of k+1): the label in clip k is wrong. That consecutive id is relabelled -2 (a person in the
                frame, kept for occlusion only); the gap-fill then brings the real person back from clip k+1.
  takeover      a mask collapses away from the image edge (for at least collapse_run frames) while a neighbouring mask
                covers where it was. The person is tracked again by the gap-fill, backward from where their own mask
                recovers (or from the next clip's prompt), and that fill may take the neighbours' pixels.
  cut track     a person whose mask ends mid-clip (not at the edge... any reason) but who is prompted in the next clip:
                gap-fill backward from that prompt until it reaches their own track.
  swollen mask  per segment, each id's median area is stored; the gap-fill may take pixels of a mask that is more
                than swollen x its median (two people under one mask).

The jobs go to the gap-fill through id_mapping.json (segment['consistency_fill'], segment['median_area']).
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from utils.backfill import MaskArchive, _write_json, encode_png, seg_c2a


@dataclass
class ConsistencyConfig:
    min_area: int = 1500          # px; smaller masks (people entering/leaving, far away) are not judged
    jump: float = 0.8             # boundary jump, in mask widths (sqrt of the smaller area)
    edge: int = 25                # px from the border that counts as the edge
    collapse: float = 0.25        # area below this fraction of the running median = collapsed
    collapse_run: int = 15        # frames it must stay collapsed
    grow: float = 1.3             # neighbour area growth across the collapse
    follow: float = 1.5           # neighbour's clip end vs the collapsed person's next-clip start, in widths


@dataclass
class SegStats:
    """Per frame of a segment and per consecutive id: area and centroid (computed with bincount)."""
    area: np.ndarray              # (L, 256)
    cx: np.ndarray
    cy: np.ndarray


def segment_stats(arc: MaskArchive, f0: int, L: int) -> SegStats:
    area = np.zeros((L, 256), np.int64)
    sx = np.zeros((L, 256))
    sy = np.zeros((L, 256))
    for i in range(L):
        if not arc.has(f0 + i):
            continue
        m = arc.read(f0 + i)
        H, W = m.shape
        flat = m.ravel()
        area[i] = np.bincount(flat, minlength=256)
        sx[i] = np.bincount(flat, weights=np.tile(np.arange(W), H), minlength=256)
        sy[i] = np.bincount(flat, weights=np.repeat(np.arange(H), W), minlength=256)
    with np.errstate(invalid='ignore', divide='ignore'):
        return SegStats(area, sx / area, sy / area)


def _pos(st: SegStats, i: int, c: int) -> Optional[Tuple[float, float, int]]:
    a = int(st.area[i, c])
    return (float(st.cx[i, c]), float(st.cy[i, c]), a) if a else None


def _far(p, q) -> float:
    return float(np.hypot(p[0] - q[0], p[1] - q[1]) / max(np.sqrt(min(p[2], q[2])), 1.0))


def _bbox(m: np.ndarray):
    ys, xs = np.nonzero(m)
    return (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else None


def find_repairs(arc: MaskArchive, cfg: ConsistencyConfig, next_arc: Optional[MaskArchive] = None,
                 only: Optional[set] = None, log=print) -> Dict:
    """only: 0-based segment indices to judge (default all); their neighbours (two each side) are read too."""
    segs = arc.segments
    n = len(segs)
    need = set(range(n)) if only is None else {j for k in only for j in range(k - 2, k + 3)}
    stats: List[Optional[SegStats]] = []
    for j, s in enumerate(segs):
        f0, f1 = int(s['frame_start']), int(s['frame_end'])
        stats.append(segment_stats(arc, f0, f1 - f0 + 1) if s['consecutive_to_actual'] and j in need else None)
    nxt_first = None
    if next_arc is not None and next_arc.segments and n - 1 in need:
        s0 = next_arc.segments[0]
        if next_arc.has(int(s0['frame_start'])):
            nxt_first = (seg_c2a(s0), segment_stats(next_arc, int(s0['frame_start']), 1))

    def ok(p):
        return p is not None and p[2] >= cfg.min_area

    def cid_of(k, a):
        if k == n:
            return None if nxt_first is None else {v: c for c, v in nxt_first[0].items()}.get(a)
        return {v: c for c, v in seg_c2a(segs[k]).items()}.get(a)

    def start_pos(k, a):
        c = cid_of(k, a)
        if c is None:
            return None
        st = nxt_first[1] if k == n else stats[k]
        return None if st is None else _pos(st, 0, c)

    def end_pos(k, a):
        if k < 0 or stats[k] is None:
            return None
        c = cid_of(k, a)
        return None if c is None else _pos(stats[k], stats[k].area.shape[0] - 1, c)

    def next_prompt(k, a):
        """(segment index, position) of the next clip start (k+1 or k+2) where `a` has a mask (people prompted only
        later in a clip are listed there without one)."""
        for j in (k + 1, k + 2):
            if j <= n and cid_of(j, a) is not None:
                p = start_pos(j, a)
                if p is not None:
                    return j, p
        return None, None

    def prev_end(k, a):
        for j in (k - 1, k - 2):
            if j >= 0 and cid_of(j, a) is not None:
                p = end_pos(j, a)
                if p is not None:
                    return j, p
        return None, None

    rep: Dict = {'config': cfg.__dict__, 'wrong_prompt': [], 'takeover': [], 'cut_track': [],
                 'boundary_single': [], 'median_area': {}}
    for k, s in enumerate(segs):
        if stats[k] is None or (only is not None and k not in only):
            continue
        c2a = seg_c2a(s)
        st = stats[k]
        L = st.area.shape[0]
        f0 = int(s['frame_start'])
        med_area = {c: float(np.median(st.area[:, c][st.area[:, c] > 0])) for c in c2a if (st.area[:, c] > 0).any()}
        rep['median_area'][k] = med_area
        relabelled = set()
        # --- boundary jumps
        for c, a in c2a.items():
            if a == -2:
                continue
            p_in, p_out = _pos(st, 0, c), _pos(st, L - 1, c)
            _, e_prev = prev_end(k, a)
            _, s_next = next_prompt(k, a)
            j_in = ok(p_in) and ok(e_prev) and _far(e_prev, p_in) > cfg.jump
            j_out = ok(p_out) and ok(s_next) and _far(p_out, s_next) > cfg.jump
            if j_in and j_out:
                relabelled.add(c)
                # whose track does this mask continue? someone not prompted in this clip whose previous-clip end or
                # next-clip start lies where this mask starts or ends; else -2 (occlusion only)
                now, best = -2, None
                ids_here = set(c2a.values())
                cands = {v for j in (k - 1, k + 1) if 0 <= j < n and stats[j] is not None
                         for v in seg_c2a(segs[j]).values()} - ids_here - {-2}
                for b_ in cands:
                    for q, p_ in ((prev_end(k, b_)[1], p_in), (next_prompt(k, b_)[1], p_out)):
                        if ok(q) and ok(p_):
                            d = _far(q, p_)
                            if d <= cfg.jump and (best is None or d < best):
                                now, best = b_, d
                rep['wrong_prompt'].append({'seg': k, 'segment_key': s['segment_key'], 'cid': c, 'id': a, 'now': now,
                                            'start': [round(p_in[0]), round(p_in[1])],
                                            'prev_end': [round(e_prev[0]), round(e_prev[1])],
                                            'next_start': [round(s_next[0]), round(s_next[1])]})
            elif j_in or j_out:
                rep['boundary_single'].append({'segment_key': s['segment_key'], 'id': a,
                                               'side': 'start' if j_in else 'end'})
        # --- takeovers and cut tracks
        for c, a in c2a.items():
            if a == -2 or c in relabelled:
                continue
            ar = st.area[:, c]
            j_next, s_next = next_prompt(k, a)
            in_next = j_next == k + 1
            good = np.nonzero(ar >= cfg.min_area)[0]
            if len(good) == 0:
                continue
            for i in range(1, L - cfg.collapse_run):
                med = np.median(ar[max(0, i - 60):i])
                if med < cfg.min_area or ar[i] >= cfg.collapse * med:
                    continue
                if not (ar[i:i + cfg.collapse_run] < cfg.collapse * med).all():
                    continue
                m_prev = arc.read(f0 + i - 1)
                H, W = m_prev.shape
                vm = m_prev == c
                bb = _bbox(vm)
                if bb is None or bb[0] < cfg.edge or bb[1] < cfg.edge or bb[2] > W - 1 - cfg.edge \
                        or bb[3] > H - 1 - cfg.edge:
                    break   # left the view at the edge: normal (a cut track if prompted again next clip)
                rec_i = np.nonzero(ar[i:] >= 0.5 * med)[0]
                j = i + int(rec_i[0]) if len(rec_i) else L
                if j == L and not in_next:
                    rep['takeover'].append({'seg': k, 'segment_key': s['segment_key'], 'id': a, 'frame': i,
                                            'clip_s': round(i / 59.94, 1), 'action': 'none: not prompted next clip'})
                    break
                m_after = arc.read(f0 + min(i + 3, L - 1))
                cover = [int(g) for g in np.unique(m_after[vm]) if g not in (0, c)
                         and (m_after[vm] == g).sum() > 0.3 * vm.sum()]
                rep['takeover'].append({'seg': k, 'segment_key': s['segment_key'], 'cid': c, 'id': a,
                                        'frame': i, 'clip_s': round(i / 59.94, 1), 'recovered': j if j < L else None,
                                        'area_before': int(med), 'area_after': int(ar[i]),
                                        'covered_by': [c2a.get(g, g) for g in cover],
                                        'fill': {'id': a, 'cid': c, 'prompt_frame': j, 'stop_frame': i - 1,
                                                 'override': cover, 'why': 'takeover'}})
                break
            else:
                # no takeover: a track that ends mid-clip while the person is prompted again next clip
                last = int(good[-1])
                if in_next and last < L - 1 - cfg.collapse_run:
                    rep['cut_track'].append({'seg': k, 'segment_key': s['segment_key'], 'id': a, 'last_frame': last,
                                             'fill': {'id': a, 'cid': c, 'prompt_frame': L, 'stop_frame': last,
                                                      'override': [], 'why': 'cut_track'}})
    log(f'[INFO] repairs: {len(rep["wrong_prompt"])} wrong prompts relabelled '
        f'({sum(w["now"] != -2 for w in rep["wrong_prompt"])} to the id they continue, the rest -2), '
        f'{sum("fill" in t for t in rep["takeover"])}/{len(rep["takeover"])} takeovers to re-track, '
        f'{len(rep["cut_track"])} cut tracks to fill, {len(rep["boundary_single"])} one-sided jumps (reported only)')
    return rep


def apply_repairs(arc: MaskArchive, rep: Dict, seq_out: str) -> None:
    """Write the repaired folder: masks.zip (unchanged, linked or copied), id_mapping.json with relabels and fill
    jobs, masklets_meta.json, consistency_report.json."""
    os.makedirs(seq_out, exist_ok=True)
    segs = json.loads(json.dumps(arc.segments))
    for w in rep['wrong_prompt']:
        now = w.get('now', -2)
        segs[w['seg']]['consecutive_to_actual'][str(w['cid'])] = now
        segs[w['seg']].setdefault('consistency', []).append({'wrong_prompt': w['id'], 'cid': w['cid'], 'now': now})
    for kind in ('takeover', 'cut_track'):
        for t in rep[kind]:
            if 'fill' in t:
                segs[t['seg']].setdefault('consistency_fill', []).append(t['fill'])
    for k, med in rep['median_area'].items():
        segs[int(k)]['median_area'] = {str(c): v for c, v in med.items()}
    dst = os.path.join(seq_out, 'masks.zip')
    src = os.path.join(arc.seq_dir, 'masks.zip')
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:
        import shutil
        shutil.copyfile(src, dst)
    idm = dict(arc.id_mapping)
    idm['segments'] = segs
    _write_json(os.path.join(seq_out, 'id_mapping.json'), idm)
    for name in ('mask_bbox.json',):
        p = os.path.join(arc.seq_dir, name)
        if os.path.exists(p) and not os.path.exists(os.path.join(seq_out, name)):
            import shutil
            shutil.copyfile(p, os.path.join(seq_out, name))
    meta_path = os.path.join(arc.seq_dir, 'masklets_meta.json')
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    meta['segment_id_mappings'] = segs
    meta['consistency'] = {'source': os.path.abspath(arc.seq_dir), 'report': 'consistency_report.json'}
    _write_json(os.path.join(seq_out, 'masklets_meta.json'), meta)
    _write_json(os.path.join(seq_out, 'consistency_report.json'), rep)
