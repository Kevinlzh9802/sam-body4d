"""
Backward gap-fill of SAM-3 masklets.

Stage 1 prompts SAM-3 on frame 0 of every 10 s segment and tracks forward only, so a person who enters the view
during segment k has no mask until segment k+1, where they are prompted. This module tracks those people backward:
the people prompted at the first frame of segment k+1 but not at segment k are prompted with their own mask on that
frame (as appended frame L of a clip made of segment k's L frames + that frame) and propagated in reverse to frame 0.

A backward track ends (and is not written from there on, towards the segment start) when
  - its mask stays empty for `empty_run` frames in a row (the person left the view; its last non-empty frame is kept),
  - more than `max_covered` of its mask lies on existing (forward) masks: SAM-3 probably jumped to another person.
Forward masks win: backward pixels are written only on background. The new people get the next free consecutive
IDs of segment k; `consecutive_to_actual` is extended and every segment gets a `backfill` list.

Inputs/outputs use the Stage 1 layout: masks.zip (palette PNGs %08d.png, value = consecutive ID), id_mapping.json,
mask_bbox.json, masklets_meta.json. The input folder is only read; changed PNGs are written to a new masks.zip, the
others copied byte for byte.
"""
from __future__ import annotations

import gc
import io
import json
import os
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from utils.mask_bbox import bbox_from_mask_convex_hull

try:
    from utils import DAVIS_PALETTE
except Exception:  # pragma: no cover - the palette lives in utils/__init__ with heavy imports
    DAVIS_PALETTE = None


# ---------------------------------------------------------------------------
# Mask archives
# ---------------------------------------------------------------------------

class MaskArchive:
    """Read access to a Stage 1 output folder: masks.zip + id_mapping.json (+ mask_bbox.json)."""

    def __init__(self, seq_dir: str):
        self.seq_dir = seq_dir
        self.zip = zipfile.ZipFile(os.path.join(seq_dir, 'masks.zip'))
        self.names: Dict[int, str] = {}
        for n in self.zip.namelist():
            base = os.path.basename(n)
            if base.endswith('.png'):
                self.names[int(base[:-4])] = n
        with open(os.path.join(seq_dir, 'id_mapping.json')) as f:
            self.id_mapping = json.load(f)
        self.segments = self.id_mapping['segments']
        self._palette = None

    def has(self, frame: int) -> bool:
        return frame in self.names

    def raw(self, frame: int) -> bytes:
        return self.zip.read(self.names[frame])

    def read(self, frame: int) -> np.ndarray:
        im = Image.open(io.BytesIO(self.raw(frame)))
        if self._palette is None and im.mode == 'P':
            self._palette = im.getpalette()
        return np.array(im)

    @property
    def palette(self):
        if self._palette is None:
            self.read(min(self.names))
        return self._palette if self._palette is not None else DAVIS_PALETTE


def seg_c2a(seg: Dict) -> Dict[int, int]:
    return {int(k): int(v) for k, v in seg.get('consecutive_to_actual', {}).items()}


def encode_png(mask: np.ndarray, palette) -> bytes:
    im = Image.fromarray(mask.astype(np.uint8)).convert('P')  # as stage1_masklet.py: indices kept
    if palette is not None:
        im.putpalette(palette)
    buf = io.BytesIO()
    im.save(buf, format='PNG')
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Clip frames
# ---------------------------------------------------------------------------

def read_video_frames(path: str, size: Tuple[int, int], start: int = 0, count: Optional[int] = None) -> List[np.ndarray]:
    """BGR frames start..start+count-1 of a video, resized to size=(W, H) with INTER_AREA."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    while count is None or len(out) < count:
        ok, fr = cap.read()
        if not ok:
            break
        if (fr.shape[1], fr.shape[0]) != size:
            fr = cv2.resize(fr, size, interpolation=cv2.INTER_AREA)
        out.append(fr)
    cap.release()
    return out


def write_jpg_folder(frames: List[np.ndarray], folder: str) -> None:
    os.makedirs(folder, exist_ok=True)
    for i, fr in enumerate(frames):
        cv2.imwrite(os.path.join(folder, f'{i:05d}.jpg'), fr, [cv2.IMWRITE_JPEG_QUALITY, 95])


# ---------------------------------------------------------------------------
# Backward tracking of one clip
# ---------------------------------------------------------------------------

@dataclass
class BackfillConfig:
    empty_run: int = 15           # frames in a row with an empty mask -> the person left the view
    min_area: int = 20            # pixels; smaller counts as empty
    max_covered: float = 0.5      # fraction of the backward mask on forward masks -> SAM jumped to someone else
    offload_to_cpu: bool = False
    forward_carry: bool = True    # also track people forward into a next clip that has no prompt for them
    merged_frames: int = 10       # covered by one forward mask within this many frames of the prompt: that mask already
                                  # holds this person too (merged), so the track passes it and may take its pixels
    swollen: float = 1.6          # a forward mask over this x its clip median (two people under one mask) does not stop
                                  # a filled track, and the filled person may take its pixels
    over_minus2: bool = True      # -2 (in view, kept for occlusion only) never stops a filled real person, who takes its
                                  # pixels (a -2 track that drifted onto them)
    minus2_keep: float = 0.3      # -2 cleanup on every frame: pieces of a -2 mask below this x its largest piece are
                                  # dropped, or given to the one real person they touch (0 = off)
    max_chain: int = 6            # a filled track still on the person at its clip's first frame, and that person not
                                  # prompted in the clip before either, continues backward into it (up to this many
                                  # clips beyond the one it was prompted for; 0 = off)


@dataclass
class Track:
    actual_id: int
    sam_id: int
    prompt_area: int
    frames: Dict[int, np.ndarray] = field(default_factory=dict)   # local frame -> packed bool mask
    alive: bool = True
    empty: int = 0
    end_reason: str = 'clip_start'
    end_frame: Optional[int] = None   # local frame where the track was stopped (not written)
    last_nonempty: Optional[int] = None
    merged: set = field(default_factory=set)   # forward ids found holding this person right at the prompt
    forward_end: Optional[str] = None           # mid-clip prompts: how the forward part from the prompt ended


def track_backward(
    predictor,
    frame_folder: str,
    prompt_frame: int,
    prompts: Dict[int, np.ndarray],
    forward: Callable[[int], np.ndarray],
    cfg: BackfillConfig,
    stop_on_forward: bool = True,
    stop_at: Optional[Dict[int, int]] = None,
    passable: Optional[Callable[[int, int], set]] = None,
    reverse: bool = True,
) -> Dict[int, Track]:
    """Prompt `prompts` (actual id -> HxW bool mask) at `prompt_frame` of the JPEG folder, propagate in reverse to 0.

    forward(local_frame) -> HxW uint8 forward mask of that frame (0 = background), used for the stop rule.
    stop_at: actual id -> local frame; the track ends there ('joined_own_track', that frame and before not kept;
             with reverse=False that frame and after).
    passable(local_frame, actual id) -> forward ids (consecutive) not counted as covering for the stop rule.
    Returns actual id -> Track with the packed masks of the frames kept (local frames < prompt_frame).
    """
    import torch

    state = predictor.init_state(video_path=frame_folder, offload_video_to_cpu=cfg.offload_to_cpu,
                                 offload_state_to_cpu=cfg.offload_to_cpu)
    predictor.clear_all_points_in_video(state)
    tracks: Dict[int, Track] = {}
    for i, (aid, m) in enumerate(sorted(prompts.items())):
        sam_id = i + 1
        predictor.add_new_mask(inference_state=state, frame_idx=prompt_frame, obj_id=sam_id,
                               mask=torch.from_numpy(m.astype(np.float32)))
        tracks[aid] = Track(actual_id=aid, sam_id=sam_id, prompt_area=int(m.sum()))
    by_sam = {t.sam_id: t for t in tracks.values()}

    if not reverse:
        for t in tracks.values():
            t.end_reason = 'clip_end'
    n_frames = int(state['num_frames']) if 'num_frames' in state else None
    for frame_idx, obj_ids, _lo, video_res_masks, _os, _ious in predictor.propagate_in_video(
            state, start_frame_idx=prompt_frame,
            max_frame_num_to_track=prompt_frame + 1 if reverse else (n_frames - prompt_frame if n_frames else None),
            reverse=reverse, propagate_preflight=True, tqdm_disable=True):
        f = int(frame_idx)
        if (f >= prompt_frame) if reverse else (f <= prompt_frame):
            continue
        if not any(t.alive for t in tracks.values()):
            break
        fwd = forward(f) if stop_on_forward else None
        masks = (video_res_masks > 0.0).cpu().numpy()
        for i, oid in enumerate(obj_ids):
            t = by_sam[int(oid)]
            if not t.alive:
                continue
            if stop_at and t.actual_id in stop_at and ((f <= stop_at[t.actual_id]) if reverse
                                                        else (f >= stop_at[t.actual_id])):
                t.alive, t.end_reason, t.end_frame = False, 'joined_own_track', f
                continue
            m = masks[i, 0]
            area = int(m.sum())
            if area < cfg.min_area:
                t.empty += 1
                if t.empty >= cfg.empty_run:
                    t.alive, t.end_reason, t.end_frame = False, 'left_view', f
                continue
            if fwd is not None:
                under = fwd[m]
                skip = (passable(f, t.actual_id) if passable is not None else set()) | t.merged
                if skip:
                    under = under[~np.isin(under, list(skip))]
                covered = float((under > 0).sum() / max(1, m.sum()))
                if covered > cfg.max_covered and abs(prompt_frame - f) <= cfg.merged_frames:
                    ids, cnt = np.unique(under[under > 0], return_counts=True)
                    top = int(ids[np.argmax(cnt)])
                    if cnt.max() > cfg.max_covered * m.sum():
                        t.merged.add(top)
                        under = under[under != top]
                        covered = float((under > 0).sum() / max(1, m.sum()))
                if covered > cfg.max_covered:
                    t.alive, t.end_reason, t.end_frame = False, 'on_forward_mask', f
                    continue
            t.empty = 0
            t.last_nonempty = f
            t.frames[f] = np.packbits(m)
    del state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # frames after the last non-empty one (towards frame 0) that were empty are simply absent
    return tracks


def minus2_cleanup(m: np.ndarray, m2c: List[int], real: set, keep: float) -> int:
    """In place: pieces of each -2 mask (consecutive ids m2c) smaller than `keep` x its largest piece are given to the
    one real person (consecutive ids `real`) they touch, or cleared. Returns the number of pixels changed."""
    moved = 0
    for c in m2c:
        b = (m == c).astype(np.uint8)
        if not b.any():
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        if n <= 2:
            continue
        areas = st[1:, cv2.CC_STAT_AREA]
        big = areas.max()
        for i in np.nonzero(areas < keep * big)[0] + 1:
            piece = lab == i
            ring = cv2.dilate(piece.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~piece
            near = {int(x) for x in np.unique(m[ring])} & real
            m[piece] = near.pop() if len(near) == 1 else 0
            moved += int(piece.sum())
    return moved


def unpack(packed: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    return np.unpackbits(packed, count=shape[0] * shape[1]).reshape(shape).astype(bool)


def edge_distance(mask: np.ndarray) -> float:
    """Pixels from the mask's bbox to the nearest image border (0 = touching)."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return float('nan')
    H, W = mask.shape
    return float(min(xs.min(), ys.min(), W - 1 - xs.max(), H - 1 - ys.max()))


# ---------------------------------------------------------------------------
# A whole sequence (camXX_batchBB)
# ---------------------------------------------------------------------------

@dataclass
class SegmentSource:
    """Where the frames of a segment come from: a video and the first frame in it."""
    video: str
    start: int = 0


def backfill_sequence(
    predictor,
    seq_in: str,
    seq_out: str,
    segment_video: Callable[[str], SegmentSource],
    next_seq_in: Optional[str] = None,
    cfg: BackfillConfig = BackfillConfig(),
    size: Tuple[int, int] = (960, 540),
    segments: Optional[List[int]] = None,
    agree_sample: int = 0,
    work_dir: Optional[str] = None,
    log: Callable[[str], None] = print,
    prev_seq_in: Optional[str] = None,
    carry_only: bool = False,
) -> Dict:
    """Backward gap-fill of one Stage 1 output folder `seq_in`, written to `seq_out`.

    segment_video(segment_key[, True]) -> SegmentSource of that segment's frames (scaled to `size`); the second argument
    is given (True) for the next batch's first segment.
    next_seq_in: the next batch's folder, for the last segment (its first segment's frame 0 is the prompt frame).
    segments: 0-based indices of the segments to process (default all); others are copied unchanged.
    agree_sample: number of filled segments in which people prompted in both k and k+1 are also tracked backward
                  (not written) and compared with their forward masks (IoU), as a check of the method.
    prev_seq_in: the previous batch's folder: people on its last frame (away from the edge) with no prompt in this
                 batch's first clip are carried forward into it, and on through the next clips while they stay
                 unprompted (max_chain), as the forward carry does between clips of one batch; segment_video gets -1
                 as its second argument for the previous batch's last segment.
    carry_only: only that carry from the previous batch (the batch's own gap-fill ran already in its Stage 1).
    Returns the report (also written to seq_out/backfill_report.json).
    """
    arc = MaskArchive(seq_in)
    nxt = MaskArchive(next_seq_in) if next_seq_in else None
    prv = MaskArchive(prev_seq_in) if prev_seq_in else None
    W, H = size
    segs = arc.segments
    todo = set(range(len(segs))) if segments is None else set(segments)
    os.makedirs(seq_out, exist_ok=True)
    work_dir = work_dir or tempfile.mkdtemp(prefix='backfill_')
    report: Dict = {'input': os.path.abspath(seq_in), 'next_input': next_seq_in and os.path.abspath(next_seq_in),
                    'prev_input': prev_seq_in and os.path.abspath(prev_seq_in), 'carry_only': carry_only,
                    'config': cfg.__dict__, 'segments': []}
    changed: Dict[int, bytes] = {}
    new_segments = json.loads(json.dumps(segs))
    agree_left = agree_sample
    # segments are processed last to first, so a filled track that reaches its clip's first frame can carry on into
    # the clip before (people the annotators left out of several clips in a row): actual id -> (mask at the first
    # frame of the segment just processed, chain depth)
    carry: Dict[int, Tuple[np.ndarray, int]] = {}

    for k in range(len(segs) - 1, -1, -1):
        seg = segs[k]
        if carry_only:
            report['segments'].append({'segment_key': seg['segment_key'], 'frame_start': int(seg['frame_start']),
                                       'frame_end': int(seg['frame_end']), 'filled': []})
            continue
        carried, carry = carry, {}
        key = seg['segment_key']
        f0, f1 = int(seg['frame_start']), int(seg['frame_end'])
        L = f1 - f0 + 1
        new_segments[k]['backfill'] = []
        if k + 1 < len(segs):
            nseg, narc = segs[k + 1], arc
        elif nxt is not None and nxt.segments:
            nseg, narc = nxt.segments[0], nxt
        else:
            nseg = narc = None
        rec = {'segment_key': key, 'frame_start': f0, 'frame_end': f1, 'filled': []}
        if nseg is None and k in todo and any(int(j['prompt_frame']) < L for j in seg.get('consistency_fill', [])):
            # no next clip (the last of a batch without the next batch, e.g. Stage 1): its own jobs (mid-clip prompts)
            # are still tracked; nobody is filled from a next clip
            nseg = {'segment_key': None, 'frame_start': f1 + 1, 'consecutive_to_actual': {}}
            rec['no_next_segment'] = True
        if nseg is None or k not in todo:
            rec['skipped'] = 'no next segment' if nseg is None else 'not selected'
            report['segments'].append(rec)
            continue
        here = seg_c2a(seg)
        there = seg_c2a(nseg)
        mid_next = {int(j['id']) for j in nseg.get('consistency_fill', []) if j.get('why') == 'mid_clip_prompt'} \
            if nseg is not None else set()
        chained = {a: v for a, v in carried.items() if a not in here.values()
                   and (a not in there.values() or a in mid_next)}
        # -2 (a person in the frame, kept for occlusion only) is never filled: a -2 prompt that drifted onto someone
        # would take that person's pixels
        new_actual = sorted(set(there.values()) - set(here.values()) - {-2})
        rec['next_segment'] = nseg['segment_key']
        rec['new_people'] = new_actual
        if chained:
            rec['chained_people'] = sorted(chained)
        new_actual = sorted(set(new_actual) | set(chained))
        jobs = {int(j['id']): j for j in seg.get('consistency_fill', [])}
        med_area = {int(c): float(v) for c, v in seg.get('median_area', {}).items()}
        if jobs:
            rec['consistency_jobs'] = sorted(jobs)
        if not new_actual and not jobs and agree_left <= 0:
            report['segments'].append(rec)
            continue
        pf = int(nseg['frame_start'])
        if narc is None:
            pmask = np.zeros((H, W), np.uint8)
        elif not narc.has(pf):
            rec['skipped'] = f'no mask PNG for frame {pf} of {nseg["segment_key"]}'
            report['segments'].append(rec)
            continue
        else:
            pmask = narc.read(pf)
        if pmask.shape != (H, W):
            raise ValueError(f'{nseg["segment_key"]} mask {pmask.shape} != {(H, W)}')
        a2c_there = {a: c for c, a in there.items()}
        for a, j in list(jobs.items()):
            if int(j['prompt_frame']) >= L and (a not in a2c_there or (pmask == a2c_there[a]).sum() < cfg.min_area):
                rec.setdefault('job_no_prompt', []).append(a)
                del jobs[a]
        prompts = {}
        for a in new_actual:
            m = chained[a][0] if a in chained else pmask == a2c_there[a]
            if m.sum() >= cfg.min_area:
                prompts[a] = m
            else:
                rec.setdefault('no_prompt', []).append(a)
        check_ids: List[int] = []
        if agree_left > 0 and new_actual:
            both = sorted(set(there.values()) & set(here.values()))
            for a in both[:3]:
                m = pmask == a2c_there[a]
                if m.sum() >= cfg.min_area:
                    check_ids.append(a)
        if not prompts and not check_ids and not jobs:
            report['segments'].append(rec)
            continue

        # clip frames: segment k (L frames) + frame 0 of the next segment
        src = segment_video(key)
        frames = read_video_frames(src.video, size, src.start, L)
        # the next batch's first segment: batch-local names repeat (camXX_seg001 in every batch), so say which one
        if narc is None:
            frames += frames[-1:]   # no next clip: a stand-in frame L (nothing is prompted there)
        else:
            nsrc = segment_video(nseg['segment_key'], True) if narc is nxt else segment_video(nseg['segment_key'])
            frames += read_video_frames(nsrc.video, size, nsrc.start, 1)
        if len(frames) != L + 1:
            raise RuntimeError(f'{key}: read {len(frames)} frames, expected {L + 1}')
        folder = os.path.join(work_dir, key)
        write_jpg_folder(frames, folder)
        del frames

        fwd_cache: Dict[int, np.ndarray] = {}

        def forward(f: int) -> np.ndarray:
            if f not in fwd_cache:
                g = f0 + f
                fwd_cache[f] = arc.read(g) if arc.has(g) else np.zeros((H, W), np.uint8)
            return fwd_cache[f]

        sw_cache: Dict[int, set] = {}

        def swollen(f: int) -> set:
            if f not in sw_cache:
                ar = np.bincount(forward(f).ravel(), minlength=256)
                sw_cache[f] = {c for c, m in med_area.items() if m >= cfg.min_area and ar[c] > cfg.swollen * m}
            return sw_cache[f]

        m2 = {c for c, a in seg_c2a(segs[k]).items() if a == -2} if cfg.over_minus2 else set()

        def passable(f: int, a: int) -> set:
            j = jobs.get(a)
            return swollen(f) | m2 | (set(int(c) for c in j['override']) | {int(j['cid'])} if j else set())

        tracks = track_backward(predictor, folder, L, prompts, forward, cfg, passable=passable) if prompts else {}
        # consistency jobs (re-track after a takeover, fill a cut track), grouped by prompt frame
        for pfr in sorted({int(j['prompt_frame']) for j in jobs.values()}):
            grp = {a: j for a, j in jobs.items() if int(j['prompt_frame']) == pfr}
            pr = {}
            for a, j in grp.items():
                if j.get('mask_png'):   # a mid-clip prompt (not in the Stage 1 tracker run): its label PNG
                    lab = np.array(Image.open(j['mask_png']))
                    m = lab == int(j['mask_value'])
                    if m.shape != (H, W):
                        m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
                else:
                    m = (pmask == a2c_there[a]) if pfr >= L else (forward(pfr) == int(j['cid']))
                if m.sum() >= cfg.min_area:
                    pr[a] = m
            if pr:
                tb = track_backward(predictor, folder, min(pfr, L), pr, forward, cfg,
                                    stop_at={a: int(grp[a]['stop_frame']) for a in pr}, passable=passable)
                mid = {a: m for a, m in pr.items() if grp[a].get('why') == 'mid_clip_prompt' and pfr < L}
                if mid:
                    tf = track_backward(predictor, folder, pfr, mid, forward, cfg, passable=passable, reverse=False)
                    for a, m in mid.items():
                        tb[a].frames[pfr] = np.packbits(m)
                        tb[a].frames.update({f: v for f, v in tf[a].frames.items() if f < L})
                        tb[a].forward_end = tf[a].end_reason
                tracks.update(tb)

        # agreement check: people in both k and k+1, tracked backward without the stop rule, IoU vs forward masks
        if check_ids:
            chk = track_backward(predictor, folder, L, {a: pmask == a2c_there[a] for a in check_ids},
                                 forward, cfg, stop_on_forward=False)
            a2c_here = {a: c for c, a in here.items()}
            ag = {}
            for a, t in chk.items():
                ious = []
                for f in range(L):
                    fm = forward(f) == a2c_here[a]
                    bm = unpack(t.frames[f], (H, W)) if f in t.frames else np.zeros((H, W), bool)
                    u = (fm | bm).sum()
                    if u:
                        ious.append(float((fm & bm).sum() / u))
                ag[str(a)] = {'median_iou': float(np.median(ious)) if ious else None,
                              'iou_at_start': ious[0] if ious else None, 'frames': len(ious)}
            rec['agreement'] = ag
            agree_left -= 1
        shutil.rmtree(folder, ignore_errors=True)

        # merge
        next_c = max(here.keys(), default=0) + 1
        c2a_new = dict(here)
        for a in sorted(tracks):
            t = tracks[a]
            job = jobs.get(a)
            if job is not None:
                c = int(job['cid'])
            else:
                c = next_c
                next_c += 1
            if c > 255:
                raise ValueError(f'{key}: consecutive id {c} does not fit in an 8-bit mask')
            written = cut = 0
            first = last = None
            for f, packed in t.frames.items():
                g = f0 + f
                cur = changed.get(g)
                base = np.array(Image.open(io.BytesIO(cur))) if cur is not None else forward(f).copy()
                bm = unpack(packed, (H, W))
                ok = swollen(f) | m2 | t.merged | (set(int(x) for x in job['override']) if job else set())
                free = bm & ((base == 0) | (np.isin(base, list(ok)) if ok else False))
                cut += int(bm.sum() - free.sum())
                if not free.any():
                    continue
                base[free] = c
                changed[g] = encode_png(base, arc.palette)
                written += int(free.sum())
                first = g if first is None else min(first, g)
                last = g if last is None else max(last, g)
            depth = chained[a][1] if a in chained else 0
            if (job is None or job.get('why') == 'mid_clip_prompt') and t.end_reason == 'clip_start' and 0 in t.frames and depth < cfg.max_chain:
                carry[a] = (unpack(t.frames[0], (H, W)), depth + 1)
            if first is None:
                rec.setdefault('nothing_written', []).append({'id': a, 'end_reason': t.end_reason,
                                                              'end_frame': t.end_frame, 'frames': len(t.frames)})
                continue
            if job is None:
                c2a_new[c] = a
            earliest = unpack(t.frames[first - f0], (H, W))
            info = {'consecutive_id': c, 'actual_id': a, 'first_frame': first, 'last_frame': last,
                    'n_frames': len(t.frames), 'prompt': 'mask', 'prompt_area': t.prompt_area,
                    'chain_depth': depth, 'why': job['why'] if job else 'new_person', 'forward_end': t.forward_end,
                    'merged_with': sorted(c2a_new.get(int(x), int(x)) for x in t.merged),
                    'end_reason': t.end_reason, 'end_frame': None if t.end_frame is None else f0 + t.end_frame,
                    'edge_distance_at_first_frame': edge_distance(earliest),
                    'area_at_first_frame': int(earliest.sum()),
                    'pixels_written': written, 'pixels_cut_by_forward': cut,
                    'cut_fraction': cut / max(1, cut + written)}
            rec['filled'].append(info)
            new_segments[k]['backfill'].append(info)
        new_segments[k]['consecutive_to_actual'] = {str(c): a for c, a in sorted(c2a_new.items())}
        log(f'[INFO] {key}: new {new_actual} -> filled '
            f'{[(i["actual_id"], i["first_frame"] - f0, i["end_reason"]) for i in rec["filled"]]}'
            + (f'; agreement {rec["agreement"]}' if 'agreement' in rec else ''))
        report['segments'].append(rec)
        fwd_cache.clear()

    # forward carry: a person on the last frame of clip k (away from the edge) with no prompt in clip k+1 (people the
    # annotators left out) is tracked forward through k+1 from that mask; on to k+2 the same way (max_chain clips)
    if cfg.forward_carry:
        cur = lambda g: np.array(Image.open(io.BytesIO(changed[g]))) if g in changed else arc.read(g)
        depth_of: Dict[Tuple[int, int], int] = {}
        recs = {r['segment_key']: r for r in report['segments']}
        for k in range(-1 if prv is not None else 0, len(segs) - 1):
            if k < 0:   # from the previous batch's last clip into this batch's first
                if 0 not in todo or not prv.segments:
                    continue
                seg, nseg, src_arc = prv.segments[-1], new_segments[0], prv
                seg_src = segment_video(seg['segment_key'], -1)
            else:
                if k not in todo and k + 1 not in todo:
                    continue
                seg, nseg, src_arc = new_segments[k], new_segments[k + 1], arc
                seg_src = segment_video(seg['segment_key'])
            f1, g0, g1 = int(seg['frame_end']), int(nseg['frame_start']), int(nseg['frame_end'])
            if not src_arc.has(f1) or not arc.has(g0):
                continue
            last = prv.read(f1) if k < 0 else cur(f1)
            here = seg_c2a(seg)
            there_ids = set(seg_c2a(nseg).values())
            prompts, dep, stops = {}, {}, {}
            for c, a in here.items():
                if a == -2:
                    continue
                if a in there_ids:
                    # From the previous batch only: someone this batch prompts later in its first clip (and whose own
                    # mask starts after frame 0, e.g. its backward fill fell short) is carried until that mask starts
                    if k >= 0:
                        continue
                    cids = {cc for cc, aa in seg_c2a(nseg).items() if aa == a}
                    own = next((g for g in range(g0, g1 + 1) if arc.has(g) and np.isin(cur(g), list(cids)).any()),
                               None)
                    if own == g0:
                        continue
                    if own is not None:
                        stops[a] = own - g0 + 1   # local frame of the folder (frame 0 = the previous batch's last)
                if carry_only and k >= 0 and depth_of.get((k, a), 0) == 0:
                    continue   # only the people carried from the previous batch
                m = last == c
                if m.sum() < max(cfg.min_area, 500):   # people leaving at the edge end by themselves (left_view)
                    continue
                d = depth_of.get((k, a), 0)
                if d >= cfg.max_chain:
                    continue
                prompts[a], dep[a] = m, d
            if not prompts:
                continue
            L = g1 - g0 + 1
            src = segment_video(nseg['segment_key'])
            frames = read_video_frames(seg_src.video, size, seg_src.start + (f1 - int(seg['frame_start'])), 1)
            frames += read_video_frames(src.video, size, src.start, L)
            if len(frames) != L + 1:
                continue
            folder = os.path.join(work_dir, nseg['segment_key'] + '_fwd')
            write_jpg_folder(frames, folder)
            del frames
            med_area = {int(c): float(v) for c, v in nseg.get('median_area', {}).items()}
            fcache: Dict[int, np.ndarray] = {}

            def fwd_mask(i: int) -> np.ndarray:   # local frame i of the folder = frame g0 + i - 1
                if i not in fcache:
                    g = g0 + i - 1
                    fcache[i] = cur(g) if arc.has(g) else np.zeros((H, W), np.uint8)
                return fcache[i]

            nm2 = {c for c, a in seg_c2a(nseg).items() if a == -2} if cfg.over_minus2 else set()

            def sw(i: int) -> set:
                ar = np.bincount(fwd_mask(i).ravel(), minlength=256)
                return nm2 | {c for c, m in med_area.items() if m >= cfg.min_area and ar[c] > cfg.swollen * m}

            tracks = track_backward(predictor, folder, 0, prompts, fwd_mask, cfg,
                                    passable=lambda i, a: sw(i), reverse=False,
                                    stop_at={a: v for a, v in stops.items() if a in prompts})
            shutil.rmtree(folder, ignore_errors=True)
            c2a_new = seg_c2a(nseg)
            next_c = max(c2a_new.keys(), default=0) + 1
            rec = recs.get(nseg['segment_key'])
            for a in sorted(tracks):
                t = tracks[a]
                c = next_c
                if c > 255:
                    break
                written = 0
                first = lastf = None
                for i, packed in sorted(t.frames.items()):
                    g = g0 + i - 1
                    base = fwd_mask(i).copy()
                    bm = unpack(packed, (H, W))
                    ok = sw(i) | t.merged
                    free = bm & ((base == 0) | (np.isin(base, list(ok)) if ok else False))
                    if not free.any():
                        continue
                    base[free] = c
                    changed[g] = encode_png(base, arc.palette)
                    fcache[i] = base
                    written += int(free.sum())
                    first = g if first is None else first
                    lastf = g
                if first is None:
                    continue
                next_c += 1
                c2a_new[c] = a
                if t.end_reason == 'clip_end':
                    depth_of[(k + 1, a)] = dep[a] + 1
                info = {'consecutive_id': c, 'actual_id': a, 'first_frame': first, 'last_frame': lastf,
                        'why': 'forward_carry', 'chain_depth': dep[a], 'end_reason': t.end_reason,
                        'end_frame': None if t.end_frame is None else g0 + t.end_frame - 1,
                        'merged_with': sorted(c2a_new.get(int(x), int(x)) for x in t.merged),
                        'pixels_written': written}
                nseg.setdefault('backfill', []).append(info)
                if rec is not None:
                    rec.setdefault('filled', []).append(info)
            nseg['consecutive_to_actual'] = {str(c): a for c, a in sorted(c2a_new.items())}
            log(f'[INFO] {nseg["segment_key"]}: carried forward '
                f'{[(i["actual_id"], i["last_frame"] - g0, i["end_reason"]) for i in nseg.get("backfill", []) if i.get("why") == "forward_carry"]}')

    report['segments'].sort(key=lambda r: r['frame_start'])

    if cfg.minus2_keep > 0:
        n_px = n_fr = 0
        for k in sorted(todo):
            seg = new_segments[k]
            m2c = [c for c, a in seg_c2a(seg).items() if a == -2]
            if not m2c:
                continue
            real = {c for c, a in seg_c2a(seg).items() if a >= 0}
            for g in range(int(seg['frame_start']), int(seg['frame_end']) + 1):
                if not arc.has(g):
                    continue
                m = np.array(Image.open(io.BytesIO(changed[g]))) if g in changed else arc.read(g)
                moved = minus2_cleanup(m, m2c, real, cfg.minus2_keep)
                if moved:
                    changed[g] = encode_png(m, arc.palette)
                    n_px += moved
                    n_fr += 1
        report['minus2_cleanup'] = {'frames': n_fr, 'pixels': n_px}
        log(f'[INFO] -2 cleanup: {n_px} pixels in {n_fr} frames')

    # outputs
    tmp_zip = os.path.join(seq_out, 'masks.zip.part')
    with zipfile.ZipFile(tmp_zip, 'w', compression=zipfile.ZIP_STORED) as zout:
        for g in sorted(arc.names):
            zout.writestr(arc.names[g], changed[g] if g in changed else arc.raw(g))
    os.replace(tmp_zip, os.path.join(seq_out, 'masks.zip'))

    idm = dict(arc.id_mapping)
    idm['segments'] = new_segments
    all_ids = set()
    for s in new_segments:
        all_ids.update(int(v) for v in s['consecutive_to_actual'].values())
    idm['all_actual_ids'] = sorted(all_ids)
    _write_json(os.path.join(seq_out, 'id_mapping.json'), idm)

    bbox_path = os.path.join(seq_in, 'mask_bbox.json')
    if os.path.exists(bbox_path):
        with open(bbox_path) as f:
            bb = json.load(f)
        ann = bb.setdefault('annotations', {})
        seg_of = {}
        for s in new_segments:
            for g in range(int(s['frame_start']), int(s['frame_end']) + 1):
                seg_of[g] = s
        for g, png in changed.items():
            m = np.array(Image.open(io.BytesIO(png)))
            c2a = seg_c2a(seg_of[g])
            boxes = {}
            for c in np.unique(m):
                if c == 0:
                    continue
                b = bbox_from_mask_convex_hull(((m == c) * 255).astype(np.uint8))
                if b is not None:
                    boxes[str(c2a.get(int(c), int(c)))] = b
            ann[str(g)] = {'bbox': boxes}
        _write_json(os.path.join(seq_out, 'mask_bbox.json'), bb)

    meta_path = os.path.join(seq_in, 'masklets_meta.json')
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    meta['segment_id_mappings'] = new_segments
    meta['out_obj_ids'] = idm['all_actual_ids']
    meta['backfill'] = {'source': os.path.abspath(seq_in), 'config': cfg.__dict__,
                        'frames_changed': len(changed), 'report': 'backfill_report.json'}
    _write_json(os.path.join(seq_out, 'masklets_meta.json'), meta)

    report['frames_changed'] = len(changed)
    report['people_filled'] = sum(len(s['filled']) for s in report['segments'])
    _write_json(os.path.join(seq_out, 'backfill_report.json'), report)
    return report


def _write_json(path: str, obj) -> None:
    tmp = path + '.part'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)
