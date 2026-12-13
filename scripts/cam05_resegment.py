#!/usr/bin/env python3
"""
cam05 masks at 59.94 fps (session 2 top camera 05).

The released cam05 masks (4TU keypoints/sam3_output/cam05_batchBB) come from 10 s clips re-encoded at 25 fps (251
frames), so their frame numbers don't match cam05.mp4 or the other cameras (600 frames per clip at 59.94 fps). This
script remakes them in the layout of the other cameras, from the same manual prompts:

  segments  cut videos/mingling_session_videos/cam05.mp4 into 600-frame 960x540 clips: batch b, clip s (global
            number n = (b-1)*30 + s) is session frames (b-1)*18000 + (s-1)*600 ...; batch 7 ends where cam01's does.
            -> <out>/video_segs_10s/cam05/cam05_segNNN.mp4. --check-cam 1 cuts cam01 the same way for a few clips
            and compares them with the released cam01 clips (mean absolute grey difference per frame offset).
  match     finds the cam05.mp4 frame of every 25 fps clip's first frame (the annotated frame) by the mean absolute
            difference of small grey images, searched around (n-1)*599.4 ... (n-1)*600 frames
            -> <out>/cam05_frame_map.json (best frame, score, ratio to the best frame >= 3 frames away).
  stage1    prompts SAM-3 with the old run's masks of every annotated frame (the manual boxes' masks, real IDs from its
            id_mapping.json) at the matched frame of the 600-frame clip that holds it, and tracks forward to the end
            and backward to the start of that clip -> <out>/sam3_output/cam05_batchBB/ (Stage 1 layout).
            The gap fill (scripts/backfill_masklets.py) then runs on these folders as for the other cameras.

Frame numbers are cam05.mp4 frames, like the released data; cam05's world time is 654 ticks of 1/60 s behind (its
timecode tag), so multi-view use needs the shifted timestamp CSVs.

python scripts/cam05_resegment.py segments --out <root> [--batches 1-7] [--check-cam 1]
python scripts/cam05_resegment.py match --out <root>
python scripts/cam05_resegment.py stage1 --out <root> --batches 1-7
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
import zipfile

import cv2
import numpy as np
from PIL import Image

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from utils.cosilab_camera import ffmpeg_exe  # noqa: E402
from utils.backfill import MaskArchive, encode_png, seg_c2a, _write_json  # noqa: E402

TU = '/tudelft.net/staff-umbrella/CosiLabExternal/4TU_upload/processed'
SESSION_VIDEO = TU + '/videos/mingling_session_videos/{cam}.mp4'
OLD_STAGE1 = TU + '/keypoints/sam3_output'
OLD_SEGS = TU + '/keypoints/video_segs_raw/cam05'
BATCH_FRAMES = 18000
SEG = 600
SEGS_PER_BATCH = 30
SIZE = (960, 540)
SMALL = (160, 90)
SHIFT_TICKS = 654


def parse_spec(spec):
    out = []
    for part in str(spec).split(','):
        if '-' in part:
            a, b = part.split('-')
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def batch_frames(b: int) -> int:
    """Frames of batch b, as the released cam01 masks (batch 7 is shorter)."""
    p = os.path.join(OLD_STAGE1, f'cam01_batch{b:02d}', 'masklets_meta.json')
    with open(p) as f:
        return int(json.load(f)['total_frames'])


def clip_ranges(batches):
    """(global seg number, batch, first session frame, n frames) of every 600-frame clip."""
    out = []
    for b in batches:
        n_b = batch_frames(b)
        for s in range(SEGS_PER_BATCH):
            first = s * SEG
            if first >= n_b:
                break
            out.append(((b - 1) * SEGS_PER_BATCH + s + 1, b, (b - 1) * BATCH_FRAMES + first, min(SEG, n_b - first)))
    return out


class Writer:
    def __init__(self, path, fps='60000/1001'):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.tmp = path + '.part.mp4'
        self.path = path
        self.p = subprocess.Popen(
            [ffmpeg_exe(), '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{SIZE[0]}x{SIZE[1]}',
             '-r', fps, '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p',
             self.tmp], stdin=subprocess.PIPE)
        self.n = 0

    def write(self, fr):
        self.p.stdin.write(fr.tobytes())
        self.n += 1

    def close(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError(f'ffmpeg failed for {self.path}')
        os.replace(self.tmp, self.path)


def iter_frames(path, start=0):
    """Sequential decode (exact frame numbers) from frame `start`."""
    cap = cv2.VideoCapture(path)
    i = 0
    while True:
        if i < start:
            if not cap.grab():
                break
            i += 1
            continue
        ok, fr = cap.read()
        if not ok:
            break
        yield i, fr
        i += 1
    cap.release()


def cmd_segments(args):
    out_dir = os.path.join(args.out, 'video_segs_10s', 'cam05')
    clips = clip_ranges(parse_spec(args.batches))
    starts = {c[2]: c for c in clips}
    end = max(c[2] + c[3] for c in clips)
    w = None
    cur = None
    t0 = time.time()
    for i, fr in iter_frames(SESSION_VIDEO.format(cam='cam05'), min(starts)):
        if i >= end:
            break
        if i in starts:
            if w is not None:
                w.close()
            cur = starts[i]
            path = os.path.join(out_dir, f'cam05_seg{cur[0]:03d}.mp4')
            w = Writer(path)
        if w is None:
            continue
        w.write(cv2.resize(fr, SIZE, interpolation=cv2.INTER_AREA))
        if w.n == cur[3]:
            w.close()
            w = None
            print(f'[INFO] cam05_seg{cur[0]:03d}: {cur[3]} frames from {cur[2]} ({time.time() - t0:.0f} s)', flush=True)
    if w is not None:
        w.close()
    report = {'rule': 'batch b clip s = session frames (b-1)*18000 + (s-1)*600 ..., 960x540, libx264 crf 18',
              'clips': [{'segment': f'cam05_seg{c[0]:03d}', 'batch': c[1], 'session_frame': c[2], 'frames': c[3]}
                        for c in clips]}
    _write_json(os.path.join(args.out, 'cam05_segments.json'), report)

    if args.check_cam:
        # cut a few clips of an annotated camera the same way, compare with its released clips
        cam = f'cam{args.check_cam:02d}'
        res = {}
        for n in (2, 32, 100):
            b = (n - 1) // SEGS_PER_BATCH + 1
            first = (b - 1) * BATCH_FRAMES + ((n - 1) % SEGS_PER_BATCH) * SEG
            mine = {}
            for i, fr in iter_frames(SESSION_VIDEO.format(cam=cam), first - 1):
                if i > first + 1 and i not in (first + 299, first + 599):
                    if i > first + 599:
                        break
                    continue
                mine[i - first] = cv2.cvtColor(cv2.resize(fr, SIZE, interpolation=cv2.INTER_AREA),
                                               cv2.COLOR_BGR2GRAY).astype(np.float32)
            rel = {}
            for i, fr in iter_frames(os.path.join(TU, 'keypoints/video_segs_raw', cam, f'{cam}_seg{n:03d}.mp4')):
                if i in (0, 299, 599):
                    g = cv2.cvtColor(cv2.resize(fr, SIZE, interpolation=cv2.INTER_AREA),
                                     cv2.COLOR_BGR2GRAY).astype(np.float32)
                    rel[i] = {str(d): round(float(np.abs(g - mine[i + d]).mean()), 3)
                              for d in (-1, 0, 1) if i + d in mine}
            res[f'{cam}_seg{n:03d}'] = rel
            print(f'[CHECK] {cam}_seg{n:03d} (offset: MAD): {rel}', flush=True)
        report['check'] = res
        _write_json(os.path.join(args.out, 'cam05_segments.json'), report)


def small(fr):
    g = fr if fr.ndim == 2 else cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)


def cmd_match(args):
    old = []
    for b in range(1, 8):
        z = zipfile.ZipFile(os.path.join(TU, 'human_annotations/person_bbox_annotation', f'cam05_batch{b:02d}.zip'))
        for name in sorted(x for x in z.namelist() if x.endswith('_frame0.jpg')):
            key = os.path.basename(name)[:-len('_frame0.jpg')]
            n = int(key[-3:])
            im = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
            old.append((n, key, small(im)))
    lo = {n: int((n - 1) * 599.4) - args.window for n, _, _ in old}
    hi = {n: (n - 1) * SEG + args.window for n, _, _ in old}
    need = {}
    for n, _, _ in old:
        for f in range(max(0, lo[n]), hi[n] + 1):
            need.setdefault(f, []).append(n)
    scores = {n: {} for n, _, _ in old}
    ref = {n: s for n, _, s in old}
    last = max(need)
    t0 = time.time()
    for i, fr in iter_frames(SESSION_VIDEO.format(cam='cam05'), min(need)):
        if i > last:
            break
        if i not in need:
            continue
        s = small(fr)
        for n in need[i]:
            scores[n][i] = float(np.abs(s - ref[n]).mean())
        if i % 10000 == 0:
            print(f'[INFO] frame {i} ({time.time() - t0:.0f} s)', flush=True)
    out = []
    for n, key, _ in old:
        sc = scores[n]
        best = min(sc, key=sc.get)
        far = [v for f, v in sc.items() if abs(f - best) >= 3]
        out.append({'segment_key': key, 'n': n, 'frame': best, 'score': round(sc[best], 3),
                    'second_best_far': round(min(far), 3) if far else None,
                    'ratio': round(min(far) / max(sc[best], 1e-6), 2) if far else None,
                    'offset_vs_600': best - (n - 1) * SEG, 'offset_vs_599.4': best - round((n - 1) * 599.4)})
    offs = np.array([o['offset_vs_600'] for o in out])
    rep = {'window': args.window, 'clips': out,
           'summary': {'n': len(out), 'score_median': float(np.median([o['score'] for o in out])),
                       'ratio_min': float(min(o['ratio'] for o in out if o['ratio'])),
                       'offset_vs_600_unique': sorted(set(offs.tolist()))[:20]}}
    _write_json(os.path.join(args.out, 'cam05_frame_map.json'), rep)
    print(json.dumps(rep['summary'], indent=1))


def cmd_stage1(args):
    import torch
    from omegaconf import OmegaConf
    from utils.model_factory import build_sam3_from_config

    with open(os.path.join(args.out, 'cam05_frame_map.json')) as f:
        fmap = {c['segment_key']: c for c in json.load(f)['clips']}
    bad = [k for k, c in fmap.items() if c['ratio'] is None or c['ratio'] < args.min_ratio]
    if bad:
        print(f'[WARN] weak frame matches (ratio < {args.min_ratio}), not used: {bad}')
    # old prompts, real IDs. --prompts bbox (default): the old run prompted SAM-3 with the manual boxes scaled by 0.5
    # on 1920x1080 clips, so its masks lie in the top-left quarter at half scale; the bbox of an old frame-0 mask, in
    # 1920x1080 pixels, is ~ the manual box in 960x540 pixels (the box files themselves are not in the 4TU upload).
    # --prompts mask: the old frame-0 masks resized (wrong for the released cam05 run, kept for comparison).
    prompts = {}   # session frame -> (old key, {actual id: 960x540 bool mask or [x1, y1, x2, y2] in 960x540 px})
    for b in range(1, 8):
        sdir = os.path.join(OLD_STAGE1, f'cam05_batch{b:02d}')
        arc = MaskArchive(sdir)
        with open(os.path.join(sdir, 'mask_bbox.json')) as fh:
            old_bb = json.load(fh)['annotations']
        for seg in arc.segments:
            key = seg['segment_key']
            if key not in fmap or key in bad or not arc.has(int(seg['frame_start'])):
                continue
            ps = {}
            if args.prompts == 'json':
                # the manual boxes (4TU human_annotations/person_bbox_annotations, added 2026-12-08), drawn on the
                # 25 fps clip's frame 0 = this clip's matched frame; 1920x1080 px -> 960x540
                n = int(key[-3:])
                jp = os.path.join(args.box_root, f'cam05_batch{b:02d}', f'{key}_frame0.json')
                if not os.path.exists(jp):
                    print(f'[WARN] {key}: no box file {jp}')
                    continue
                with open(jp) as fh:
                    ann = json.load(fh)
                sx = SIZE[0] / float(ann.get('imageWidth', 1920))
                sy = SIZE[1] / float(ann.get('imageHeight', 1080))
                for sh in ann.get('shapes', []):
                    if sh.get('shape_type', 'rectangle') != 'rectangle' or sh.get('label') in (None, ''):
                        continue
                    (x0, y0), (x1, y1) = sh['points'][:2]
                    x0, x1 = sorted((x0 * sx, x1 * sx))
                    y0, y1 = sorted((y0 * sy, y1 * sy))
                    a = int(sh['label'])
                    if x1 - x0 >= 4 and y1 - y0 >= 4:
                        if a == -2:   # several -2 people: keep them apart (-2, -2.1, ...) via a negative key
                            a = -2 - 1000 * sum(1 for k in ps if k <= -2)
                        ps[a] = [max(0.0, x0), max(0.0, y0), min(SIZE[0] - 1.0, x1), min(SIZE[1] - 1.0, y1)]
            elif args.prompts == 'mask':
                m = arc.read(int(seg['frame_start']))
                m = cv2.resize(m, SIZE, interpolation=cv2.INTER_NEAREST)
                for c, a in seg_c2a(seg).items():
                    pm = m == c
                    if pm.sum() >= 20:
                        ps[a] = pm
            else:
                for a, (x, y, w, h) in old_bb.get(str(int(seg['frame_start'])), {}).get('bbox', {}).items():
                    px, py = args.pad * w, args.pad * h
                    x1, y1 = max(0.0, x - px), max(0.0, y - py)
                    x2, y2 = min(SIZE[0] - 1.0, x + w + px), min(SIZE[1] - 1.0, y + h + py)
                    if x2 - x1 >= 4 and y2 - y1 >= 4:
                        ps[int(a)] = [x1, y1, x2, y2]
            prompts[fmap[key]['frame']] = (key, ps)
    wanted = set(parse_spec(args.clips)) if args.clips else None
    _, predictor = build_sam3_from_config(OmegaConf.load(args.config))
    vid_dir = args.video_dir or os.path.join(args.out, 'video_segs_10s', 'cam05')
    for b in parse_spec(args.batches):
        seq = f'cam05_batch{b:02d}'
        out = os.path.join(args.out, args.out_name, seq)
        os.makedirs(out, exist_ok=True)
        clips = [c for c in clip_ranges([b]) if wanted is None or c[0] in wanted]
        if args.max_frames:  # quick checks: only the first N frames of each clip (--video-dir with clips that short)
            clips = [(n, bb, first, min(nfr, args.max_frames)) for n, bb, first, nfr in clips]
        if not clips:
            continue
        tmp_zip = os.path.join(out, 'masks.zip.part')
        segments = []
        palette = None
        with zipfile.ZipFile(tmp_zip, 'w', compression=zipfile.ZIP_STORED) as zout:
            for n, _b, first, nfr in clips:
                key = f'cam05_seg{n:03d}'
                f0 = first - (b - 1) * BATCH_FRAMES
                inside = [(f, prompts[f]) for f in prompts if first <= f < first + nfr]
                labels = np.zeros((nfr, SIZE[1], SIZE[0]), np.uint8)
                c2a = {}
                info = {'segment_key': key, 'frame_start': f0, 'frame_end': f0 + nfr - 1, 'consecutive_to_actual': {}}
                if inside:
                    pf, (okey, ps) = inside[0]
                    if len(inside) > 1:
                        print(f'[WARN] {key}: {len(inside)} annotated frames, using the first')
                    o = pf - first
                    items = sorted(ps.items())
                    for i, (a, _pm) in enumerate(items):
                        c2a[i + 1] = -2 if a <= -2 else a
                    g = args.group or len(items)
                    boxes = {}
                    for g0 in range(0, len(items), g):
                        # people tracked together in groups of --group (all at once by default); an earlier group's
                        # pixels are kept where groups overlap
                        state = predictor.init_state(video_path=os.path.join(vid_dir, f'{key}.mp4'),
                                                     offload_video_to_cpu=args.offload_to_cpu,
                                                     offload_state_to_cpu=args.offload_to_cpu)
                        predictor.clear_all_points_in_video(state)
                        for i, (a, pm) in enumerate(items[g0:g0 + g], start=g0):
                            if isinstance(pm, list):
                                boxes[i + 1] = pm
                                rel = np.array([pm[0] / SIZE[0], pm[1] / SIZE[1], pm[2] / SIZE[0], pm[3] / SIZE[1]],
                                               dtype=np.float32)
                                predictor.add_new_points_or_box(inference_state=state, frame_idx=o, obj_id=i + 1,
                                                                box=rel)
                            else:
                                predictor.add_new_mask(inference_state=state, frame_idx=o, obj_id=i + 1,
                                                       mask=torch.from_numpy(pm.astype(np.float32)))
                        for rev in (False, True):
                            for fi, oids, _lo, vm, _s, _i in predictor.propagate_in_video(
                                    state, start_frame_idx=o, max_frame_num_to_track=nfr, reverse=rev,
                                    propagate_preflight=not rev, tqdm_disable=True):
                                fi = int(fi)
                                if rev and fi == o:
                                    continue
                                ms = (vm > 0.0).cpu().numpy()
                                lab = labels[fi]
                                for jj, oid in enumerate(oids):
                                    lab[ms[jj, 0] & (lab == 0)] = int(oid)
                        del state
                        torch.cuda.empty_cache()
                    fill = {}
                    for c, bx in boxes.items():
                        x1, y1, x2, y2 = (int(round(v)) for v in bx)
                        inbox = (labels[o, y1:y2 + 1, x1:x2 + 1] == c).sum()
                        area = (labels[o] == c).sum()
                        fill[str(c2a[c])] = {'box': [round(v, 1) for v in bx],
                                             'mask_px': int(area),
                                             'fill_of_box': round(float(inbox) / max(1, (x2 - x1 + 1) * (y2 - y1 + 1)), 3),
                                             'inside_box': round(float(inbox) / max(1, area), 3)}
                    info.update({'consecutive_to_actual': {str(c): a for c, a in c2a.items()},
                                 'prompt_from': okey, 'prompt_frame': f0 + o, 'prompt_type': args.prompts,
                                 'prompt_check': fill})
                    print(f'[INFO] {key}: {len(ps)} people prompted at clip frame {o} (from {okey})', flush=True)
                else:
                    print(f'[INFO] {key}: no annotated frame inside, empty masks', flush=True)
                if palette is None:
                    palette = MaskArchive(os.path.join(OLD_STAGE1, seq)).palette
                for fi in range(nfr):
                    zout.writestr(f'{f0 + fi:08d}.png', encode_png(labels[fi], palette))
                segments.append(info)
        os.replace(tmp_zip, os.path.join(out, 'masks.zip'))
        all_ids = sorted({int(a) for s in segments for a in s['consecutive_to_actual'].values()})
        _write_json(os.path.join(out, 'id_mapping.json'), {'segments': segments, 'all_actual_ids': all_ids})
        total = sum(c[3] for c in clips)
        _write_json(os.path.join(out, 'masklets_meta.json'), {
            'folder_name': seq, 'fps': 60000 / 1001, 'total_frames': total, 'width': SIZE[0], 'height': SIZE[1],
            'num_segments': len(clips), 'out_obj_ids': all_ids, 'segment_id_mappings': segments,
            'input_folder': os.path.abspath(vid_dir), 'frame_map': os.path.join(args.out, 'cam05_frame_map.json'),
            'prompts': ('manual boxes, %s (1920x1080 px scaled to 960x540), real IDs' % args.box_root
                        if args.prompts == 'json' else
                        'boxes of the 25 fps run\'s frame-0 masks (mask_bbox.json, 1920x1080 px read as 960x540 px: '
                        'that run halved the manual boxes on full-size clips), padded by %.2f, real IDs' % args.pad
                        if args.prompts == 'bbox' else 'masks of the 25 fps run on the annotated frames, real IDs'),
            'frame_numbers': 'cam05.mp4 session frames - (batch-1)*18000',
            'world_time_note': f'cam05 timecode tag is {SHIFT_TICKS} ticks of 1/60 s behind the other cameras'})
        print(f'[INFO] {seq}: {total} frames written')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['segments', 'match', 'stage1'])
    ap.add_argument('--out', required=True, help='output root (cam05 folder of the backfill results)')
    ap.add_argument('--batches', default='1-7')
    ap.add_argument('--check-cam', type=int, default=0)
    ap.add_argument('--window', type=int, default=60)
    ap.add_argument('--min-ratio', type=float, default=1.3)
    ap.add_argument('--config', default=os.path.join(REPO_DIR, 'configs', 'body4d.yaml'))
    ap.add_argument('--offload-to-cpu', action='store_true')
    ap.add_argument('--prompts', choices=['json', 'bbox', 'mask'], default='json',
                    help='json: the manual boxes (--box-root); bbox: boxes rebuilt from the old masks; mask: old masks')
    ap.add_argument('--box-root', default='/mnt/cosilab_4tu/processed/human_annotations/person_bbox_annotations')
    ap.add_argument('--pad', type=float, default=0.05, help='bbox prompts: padding per side, fraction of the box')
    ap.add_argument('--clips', default=None, help='stage1: only these global clip numbers, e.g. 11-17')
    ap.add_argument('--out-name', default='sam3_output', help='stage1: output folder under --out')
    ap.add_argument('--max-frames', type=int, default=0, help='stage1: only the first N frames of each clip')
    ap.add_argument('--video-dir', default=None, help='stage1: clips from here instead of <out>/video_segs_10s/cam05')
    ap.add_argument('--group', type=int, default=0, help='stage1: track people in groups of N (small GPUs); 0 = all')
    args = ap.parse_args()
    {'segments': cmd_segments, 'match': cmd_match, 'stage1': cmd_stage1}[args.step](args)


if __name__ == '__main__':
    main()
