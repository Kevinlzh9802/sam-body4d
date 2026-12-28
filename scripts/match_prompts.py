#!/usr/bin/env python3
"""
Snap the projected Stage 1 prompts of a camera without annotations (scripts/project_prompts.py) onto the people SAM-3
actually finds in the frame, so a body projected onto empty wall or floor gives no prompt and every prompt box fits a
real person.

Per segment start (batch frame f0 = (s-1)*600):
  1. bodies: the fit's world bodies posed at f0 and projected into the camera (as project_prompts.py), plus a proxy
     for every -2 person of the fit's annotated cameras (a person kept only as an occluder, no fitted body): a
     vertical cylinder (--m2-radius, height 0..--m2-top cm) standing under the floor point where the ray through the
     -2 mask's centre in that top camera reaches --m2-height cm. Nearer bodies hide farther ones (visible fraction);
     bodies less than --min-visible visible or mostly outside the image get no prompt, as before.
  2. detections: SAM-3's text prompt "person" on frame 0 of the segment clip (score >= --det-thresh; overlapping
     detections of the same person merged by mask IoU).
  3. matching: a body and a detection may match when the detection's box is the body's visible box moved by at most
     --tight (bodies triangulated from two cameras) or --loose (bodies fitted from one camera, and -2 proxies) times
     the body box's diagonal, and their sizes (sqrt of box area) differ by at most --size-ratio. Cost = centre
     distance / diagonal + |log size ratio|. Pairs are taken cheapest first, each body and detection once (the best
     candidate wins automatically).
  4. prompts: matched bodies get the detection's box (padded by --pad), label = the body's real ID (-2 for proxies,
     which Stage 1 tracks so they hide others). Unmatched bodies get no prompt (listed with the reason).

The projected JSONs are kept in <annot>/<seq>/projected/; the matched ones replace them, so Stage 1 runs unchanged.
Report: <annot>/<seq>/match_report.json.

python scripts/match_prompts.py --mvfit <fit> --cam 13 --batch 1 --segments 11 --annot-root <video_frame_annotations>
    --video-root <video_segs_10s> --stage1-root <4TU sam3_output> [--m2-cams 1,3]
(one fit per call, like project_prompts.py: --segments are the segment starts that fit covers)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (REPO_DIR, os.path.join(REPO_DIR, 'models', 'sam_3d_body')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset.make_raw_segments import SEG_FRAMES, parse_range  # noqa: E402
from utils import cosilab_camera as cc  # noqa: E402
from utils.backfill import MaskArchive, seg_c2a  # noqa: E402
from utils.mhr_only import load_mhr_head  # noqa: E402
from utils.world_bodies import WorldBody, camera_from_floor, load_mvfit, project, visible_labels  # noqa: E402

M2_BASE = -1000   # internal ids of -2 proxies: M2_BASE - i (written as -2)


def box_of(m):
    ys, xs = np.nonzero(m)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float64)


def floor_point(cam, Rf, o, px, height_cm):
    """Floor-frame point (cm) where the ray of cam through pixel px reaches height_cm above the floor."""
    c = cam.centre
    r = cam.rays(np.asarray(px, np.float64)[None])[0]
    up = Rf[2]
    lam = (height_cm / 100.0 - up @ (c - o)) / (up @ r)
    return 100.0 * Rf @ (c + lam * r - o)


def cylinder(p_cm, radius, top, n_a=24, n_h=18):
    a = np.linspace(0, 2 * np.pi, n_a, endpoint=False)
    h = np.linspace(0, top, n_h)
    A, Hh = np.meshgrid(a, h)
    pts = np.stack([p_cm[0] + radius * np.cos(A), p_cm[1] + radius * np.sin(A), Hh], -1).reshape(-1, 3)
    return np.concatenate([pts, [[p_cm[0], p_cm[1], top]]])


def minus2_proxies(args, summary, f0):
    """(name, floor-frame vertices) of the -2 people at batch frame f0 in the fit's annotated top cameras."""
    Rf = np.asarray(summary['floor_frame']['R'])
    o = np.asarray(summary['floor_frame']['origin_m'])
    out, info = [], []
    for c in args.m2_cams:
        sdir = os.path.join(args.stage1_root, f'cam{c:02d}_batch{args.batch:02d}')
        if not os.path.exists(os.path.join(sdir, 'id_mapping.json')):
            continue
        arc = MaskArchive(sdir)
        seg = next((s for s in arc.segments if int(s['frame_start']) <= f0 <= int(s['frame_end'])), None)
        if seg is None or not arc.has(f0):
            continue
        ids = [cid for cid, a in seg_c2a(seg).items() if a == -2]
        if not ids:
            continue
        m = arc.read(f0)
        tcam = cc.load_camera(c).scaled(m.shape[1] / cc.FULL_SIZE[0])
        for cid in ids:
            ys, xs = np.nonzero(m == cid)
            if len(xs) < 50:
                continue
            p = floor_point(tcam, Rf, o, (xs.mean(), ys.mean()), args.m2_height)
            out.append(cylinder(p, args.m2_radius, args.m2_top))
            info.append({'cam': f'cam{c:02d}', 'cam_num': c, 'floor_cm': [round(float(v), 1) for v in p[:2]]})
    # the same -2 person seen by two top cameras: keep one (floor points within 60 cm)
    keep = []
    for i, inf in enumerate(info):
        if all(np.hypot(*(np.array(inf['floor_cm']) - np.array(info[j]['floor_cm']))) > 60 for j in keep):
            keep.append(i)
    return [out[i] for i in keep], [info[i] for i in keep]


def detect_people(processor, frame_rgb, thresh, merge_iou=0.7):
    from PIL import Image
    state = processor.set_image(Image.fromarray(frame_rgb))
    processor.set_confidence_threshold(thresh, state)
    st = processor.set_text_prompt('person', state)
    masks = st['masks'][:, 0].cpu().numpy()
    scores = st['scores'].cpu().numpy()
    dets = []
    for i in np.argsort(-scores):
        m = masks[i]
        if m.sum() < 100:
            continue
        if any((m & d['mask']).sum() / max(1, (m | d['mask']).sum()) > merge_iou for d in dets):
            continue
        ys, xs = np.nonzero(m)
        robust = np.array([np.percentile(xs, 1), np.percentile(ys, 1), np.percentile(xs, 99) + 1,
                           np.percentile(ys, 99) + 1])
        dets.append({'mask': m, 'box': box_of(m), 'robust_box': robust, 'score': float(scores[i]),
                     'centre': np.array([xs.mean(), ys.mean()]), 'area': float(len(xs))})
    return dets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mvfit', required=True)
    ap.add_argument('--cam', type=int, required=True)
    ap.add_argument('--batch', type=int, required=True)
    ap.add_argument('--segments', required=True, help='1-based segment numbers')
    ap.add_argument('--annot-root', required=True, help='project_prompts.py output root (video_frame_annotations)')
    ap.add_argument('--video-root', required=True, help='segment clips root (<root>/<seq>/<cam>_segNNN.mp4)')
    ap.add_argument('--stage1-root', required=True, help='Stage 1 of the annotated cameras (for -2 people)')
    ap.add_argument('--m2-cams', default='1,3')
    ap.add_argument('--m2-height', type=float, default=120.0)
    ap.add_argument('--m2-radius', type=float, default=22.0)
    ap.add_argument('--m2-top', type=float, default=170.0)
    ap.add_argument('--extrinsics', nargs='*', default=[])
    ap.add_argument('--min-visible', type=float, default=0.5)
    ap.add_argument('--min-inside', type=float, default=0.5)
    ap.add_argument('--det-thresh', type=float, default=0.4)
    ap.add_argument('--tight', type=float, default=0.6)
    ap.add_argument('--loose', type=float, default=1.5)
    ap.add_argument('--size-ratio', type=float, default=1.8)
    ap.add_argument('--pad', type=float, default=0.03)
    ap.add_argument('--image-scale', type=float, default=0.5)
    ap.add_argument('--aniso', action='store_true',
                    help='bodies from one camera (and -2 proxies): allow --loose only along the direction that '
                         "camera's depth error runs in this image (its viewing ray through the body), --tight across")
    ap.add_argument('--sub-frame', type=int, default=0, metavar='T',
                    help='match at frame T of each clip (with a fit of that moment, --mvfit) and add prompts, with '
                         '"frame": T, only for people not prompted yet in the clip JSON (run after the frame-0 match)')
    ap.add_argument('--sub-shift', type=float, default=0.35, help='mid-clip prompts: largest shift (body widths)')
    ap.add_argument('--sub-ratio', type=float, default=1.3, help='mid-clip prompts: largest size ratio either way')
    ap.add_argument('--sub-min-px', type=int, default=1500, help='mid-clip prompts: fewest mask pixels')
    ap.add_argument('--min-kept', type=float, default=0.4,
                    help='drop a mask prompt that keeps less than this fraction of its detection after nearer people '
                         'are painted over it (a head or shoulder left over)')
    ap.add_argument('--frame-offset', type=int, default=0,
                    help='this camera\'s clip frame minus the fit\'s frame for the same moment (cam05: 7); prompt '
                         'times are moved by it, with --mvfit-pattern and --skip-frame0')
    ap.add_argument('--skip-frame0', action='store_true',
                    help='with --mvfit-pattern: keep the clip JSONs\' frame-0 prompts (manual boxes of the annotated '
                         'cameras); frame 0 is only matched for the report (who is in view), prompts are added at '
                         '--sub-frames')
    ap.add_argument('--floor-snap', type=float, default=None, metavar='CM',
                    help='bodies fitted from one camera: move each along that camera\'s viewing ray until its lowest '
                         'vertex is CM above the floor (one camera fixes the direction, not the depth; feet must be on '
                         'the floor). Off by default')
    ap.add_argument('--mask-geometry', action='store_true',
                    help='compare centres and sizes of the masks (centroid, sqrt area: robust to stray mask pixels) '
                         'instead of their bounding boxes; prompt boxes from the 1st-99th percentile of the mask')
    ap.add_argument('--w-overlap', type=float, default=0.0,
                    help='add w * (1 - IoU of the detection mask with the body\'s visible projected silhouette) to the '
                         'cost, so a detection overlapping the body wins over one beside or behind it (0 = off)')
    ap.add_argument('--mask-prompts', action='store_true',
                    help='prompt with the detection masks (label PNG <seq>/<key>_masks.png; overlaps go to the nearer '
                         'body) instead of their boxes; Stage 1 reads them from the JSON')
    ap.add_argument('--config', default=os.path.join(REPO_DIR, 'configs', 'body4d.yaml'))
    ap.add_argument('--mvfit-pattern', default=None,
                    help='one job for many prompt times: fit folder per batch frame, e.g. <mvfit>/s2b01_c135_f{f}, '
                         'or one continuous fit of the batch (no {f}); '
                         'with --sub-frames, every segment of --segments is matched at frame 0 and then at each T '
                         '(--mvfit is ignored)')
    ap.add_argument('--sub-frames', default='', help='with --mvfit-pattern: e.g. 120,240,360,480')
    args = ap.parse_args()
    args.m2_cams = [int(c) for c in args.m2_cams.split(',') if c]
    if args.mvfit_pattern:
        import copy
        subs = [0] + [int(t) for t in args.sub_frames.split(',') if t]
        N = args.frame_offset
        args.prompt_times = [0] + [t + N for t in subs[1:]]
        for s in parse_range(args.segments, cc.BATCH_FRAMES // SEG_FRAMES):
            for T in subs:
                fit = args.mvfit_pattern.format(f=(s - 1) * SEG_FRAMES + T)
                if not os.path.isdir(fit):
                    print(f'[WARN] no fit {fit}: segment {s} frame {T} skipped', flush=True)
                    continue
                if T == 0 and N and not args.skip_frame0:
                    raise SystemExit('[ERROR] --frame-offset needs --skip-frame0 (frame 0 has no fit)')
                a = copy.copy(args)
                a.mvfit, a.segments, a.sub_frame, a.is_frame0 = fit, str(s), T + N, T == 0
                run(a)
        return
    run(args)


_DET = {}
_FIT = {}
_HEAD = {}


def run(args) -> None:

    cfg = OmegaConf.load(args.config)
    if _FIT.get('path') != args.mvfit:   # a continuous fit (pattern without {f}) is loaded once for all prompt times
        _FIT.clear()
        _FIT.update(path=args.mvfit, fit=load_mvfit(args.mvfit))
    summary, paths = _FIT['fit']
    cam = cc.load_camera(args.cam, cc.parse_overrides(args.extrinsics).get(args.cam)).scaled(args.image_scale)
    Rt = camera_from_floor(cam, summary)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if 'head' not in _HEAD:
        _HEAD['head'] = load_mhr_head(cfg, device)
    head_pose, _ = _HEAD['head']
    bodies = [WorldBody(pid, p) for pid, p in paths.items()]
    multi = {int(k) for k, v in summary['people'].items()
             if isinstance(v, dict) and v.get('final', {}).get('_body', {}).get('multi_view_frames', 0) > 0}
    fit_cam = {}   # one-camera bodies: the camera they were fitted from
    for k, v in summary['people'].items():
        cams = [c for c in v.get('final', {}) if c.startswith('cam')] if isinstance(v, dict) else []
        if len(cams) == 1:
            fit_cam[int(k)] = int(cams[0][3:])
    Rf = np.asarray(summary['floor_frame']['R'])
    fo = np.asarray(summary['floor_frame']['origin_m'])
    cam_floor = {}

    def centre_floor(c):
        if c not in cam_floor:
            cam_floor[c] = 100.0 * Rf @ (cc.load_camera(c).centre - fo)
        return cam_floor[c]

    def error_dir(V, c):
        """Unit image direction of camera c's depth error for a body with floor-frame vertices V, or None."""
        X = V.mean(0)
        r = X - centre_floor(c)
        r /= np.linalg.norm(r)
        px, _ = project(cam, Rt, np.stack([X - 30 * r, X + 30 * r]))
        d = px[1] - px[0]
        n = np.hypot(*d)
        return d / n if n > 1.0 else None

    from models.sam3.sam3.model_builder import build_sam3_image_model
    from models.sam3.sam3.model.sam3_image_processor import Sam3Processor
    if 'processor' not in _DET:
        det_model = build_sam3_image_model(checkpoint_path=cfg.sam3['ckpt_path'], load_from_HF=False,
                                           device=str(device))
        _DET['processor'] = Sam3Processor(det_model, device=str(device), confidence_threshold=args.det_thresh)
    processor = _DET['processor']

    seq = f'cam{args.cam:02d}_batch{args.batch:02d}'
    adir = os.path.join(args.annot_root, seq)
    pdir = os.path.join(adir, 'projected')
    os.makedirs(pdir, exist_ok=True)
    rep_path = os.path.join(adir, 'match_report.json')
    report = json.load(open(rep_path)) if os.path.exists(rep_path) else {'segments': {}}
    report.update({'camera': cam.name, 'params': {k: v for k, v in vars(args).items() if k not in ('extrinsics',)}})
    W, H = cam.size
    for s in parse_range(args.segments, cc.BATCH_FRAMES // SEG_FRAMES):
        T = args.sub_frame
        f0 = (s - 1) * SEG_FRAMES + T
        snapped = {}
        key = f'cam{args.cam:02d}_seg{s:03d}'
        src = os.path.join(adir, f'{key}.json')
        prev_shapes = []
        zero = getattr(args, 'is_frame0', T == 0)
        # annotated cameras keep their manual frame-0 boxes; a clip the annotators left out gets a normal frame-0 match
        report_only = zero and getattr(args, 'skip_frame0', False) and os.path.exists(src)
        prompt_times = getattr(args, 'prompt_times', [0, T])
        if T or report_only:
            if not os.path.exists(src):
                raise SystemExit(f'[ERROR] {src}: --sub-frame needs the frame-0 match first')
            prev_shapes = json.load(open(src))['shapes']
        have = {int(sh['label']) for sh in prev_shapes if int(sh['label']) != -2}
        if os.path.exists(src) and not os.path.exists(os.path.join(pdir, f'{key}.json')):
            shutil.copy2(src, os.path.join(pdir, f'{key}.json'))
        people = []
        for b in bodies:
            r = b.rows([f0 - args.frame_offset])
            if r[0] < 0:
                continue
            V, _ = b.floor_points(head_pose, r, device)
            V = V[0].cpu().numpy().astype(np.float64)
            pid = int(b.pid)
            if args.floor_snap is not None and pid not in multi and pid in fit_cam:
                X = V.mean(0)
                ray = X - centre_floor(fit_cam[pid])
                ray /= np.linalg.norm(ray)
                if abs(ray[2]) > 0.2:   # the ray must have a usable vertical part (top cameras)
                    t = (args.floor_snap - V[:, 2].min()) / ray[2]
                    V = V + t * ray
                    snapped[pid] = round(float(t), 1)
            people.append((pid, V))
        m2_verts, m2_info = minus2_proxies(args, summary, f0) if not T else ([], [])
        for i, V in enumerate(m2_verts):
            people.append((M2_BASE - i, V))
        verts = dict(people)
        src_cam = dict(fit_cam)
        src_cam.update({M2_BASE - i: inf['cam_num'] for i, inf in enumerate(m2_info)})
        labels, sil, vis = visible_labels(cam, Rt, people)

        cap = cv2.VideoCapture(os.path.join(args.video_root, seq, f'{key}.mp4'))
        n_clip = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        if 0 < n_clip <= T:   # the session's last clip is short (make_raw_segments): no frame T in it
            cap.release()
            print(f'[WARN] {key}: frame {T} is past the end of the clip ({n_clip} frames), skipped', flush=True)
            continue
        for _ in range(T + 1):
            ok, fr = cap.read()
            if not ok:
                break
        cap.release()
        if not ok:
            raise RuntimeError(f'{key}: cannot read the clip')
        fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA) if fr.shape[:2] != (H, W) else fr
        dets = detect_people(processor, cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), args.det_thresh)

        cand, skipped = {}, {}
        for pid, m in sil.items():
            vm = labels == pid
            full = box_of(m)
            clipped = np.clip(full, 0, [W, H, W, H])
            inside = (np.prod(clipped[2:] - clipped[:2]) / max(np.prod(full[2:] - full[:2]), 1e-6))
            if vis[pid] < args.min_visible or inside < args.min_inside or vm.sum() < 50:
                skipped[pid] = {'reason': 'hidden or outside', 'visible': round(vis[pid], 3),
                                'inside': round(float(inside), 3)}
                continue
            cand[pid] = box_of(vm)
        pairs = []
        for pid, pb in cand.items():
            lim = args.tight if pid in multi else args.loose
            vsil = labels == pid
            u = None
            if args.aniso and pid not in multi and pid in src_cam:
                u = error_dir(verts[pid], src_cam[pid])
            pc, pd = (pb[:2] + pb[2:]) / 2, np.hypot(*(pb[2:] - pb[:2]))
            ps = np.sqrt(np.prod(pb[2:] - pb[:2]))
            if args.mask_geometry:
                vy, vx = np.nonzero(vsil)
                pc, ps = np.array([vx.mean(), vy.mean()]), np.sqrt(len(vx))
            for j, d in enumerate(dets):
                db = d['box']
                dc = d['centre'] if args.mask_geometry else (db[:2] + db[2:]) / 2
                off = (dc - pc) / pd
                if u is None:
                    dist = np.hypot(*off)
                    ok = dist <= lim
                    e = dist
                else:   # elliptic: --loose along the error direction, --tight across (e <= 1 inside)
                    a, q = off @ u, off[0] * u[1] - off[1] * u[0]
                    e = np.hypot(a / args.loose, q / args.tight) * args.tight
                    dist = np.hypot(*off)
                    ok = e <= args.tight
                ratio = (np.sqrt(d['area']) if args.mask_geometry else np.sqrt(np.prod(db[2:] - db[:2]))) / ps
                ov = 0.0
                if args.w_overlap > 0:
                    dm = d['mask']
                    ov = float((dm & vsil).sum() / max(1, (dm | vsil).sum()))
                if os.environ.get('MATCH_DEBUG') and str(pid) in os.environ['MATCH_DEBUG'].split(','):
                    print(f'[DEBUG] {pid} vis box {pb.astype(int).tolist()} full {box_of(sil[pid]).astype(int).tolist()} '
                          f'vis {vis[pid]:.2f} det {j} {db.astype(int).tolist()} e {e:.3f} ratio {ratio:.2f} iou {ov:.2f} ok {ok}')
                if ok and 1 / args.size_ratio <= ratio <= args.size_ratio:
                    pairs.append((e + abs(np.log(ratio)) + args.w_overlap * (1.0 - ov), pid, j, dist, ratio))
        # real people first; -2 proxies (occlusion only) only get detections nobody claims, and only close ones
        pairs.sort(key=lambda x: (x[1] <= M2_BASE, x[0]))
        used_p, used_d, matches = set(), set(), {}
        for cost, pid, j, dist, ratio in pairs:
            if pid in used_p or j in used_d:
                continue
            if pid <= M2_BASE and dist > args.tight:
                continue
            used_p.add(pid)
            used_d.add(j)
            matches[pid] = (j, cost, dist, ratio)
        shapes, seg_rep = [], {'frame': f0, 'detections': len(dets), 'minus2': m2_info, 'people': {},
                               'floor_snap_cm_along_ray': snapped}
        if args.mask_prompts:   # label image of the matched detections, far to near, so overlaps go to the nearer
            depth = {pid: float(np.median(project(cam, Rt, verts[pid])[1])) for pid in matches}
            order = sorted(matches, key=lambda p: -depth[p])
            mvalue = {pid: i + 1 for i, pid in enumerate(order)}
            mname = f'{key}_masks.png' if not T else f'{key}_f{T:03d}_masks.png'
            mlab = np.zeros((H, W), np.uint8)
            for pid in order:
                mlab[dets[matches[pid][0]]['mask']] = mvalue[pid]
        for pid in sorted(cand, key=lambda p: (p < 0, p)):
            name = '-2' if pid <= M2_BASE else str(pid)
            kind = 'minus2' if pid <= M2_BASE else ('two_cameras' if pid in multi else 'one_camera')
            if pid not in matches:
                skipped[pid] = {'reason': 'no detection near the projection', 'kind': kind}
                continue
            if T and (pid in have or pid <= M2_BASE):
                continue   # already prompted in this clip: it only claimed its detection
            j, cost, dist, ratio = matches[pid]
            if T and (dist > args.sub_shift or not 1 / args.sub_ratio <= ratio <= args.sub_ratio):
                skipped[pid] = {'reason': 'weak match for a mid-clip prompt', 'kind': kind, 'shift': round(dist, 3),
                                'size_ratio': round(ratio, 3)}
                continue
            stop = None
            if T:   # the backward fill of this prompt stops at the last earlier prompt time the body was out of view
                for T2 in [t for t in prompt_times if t < T][::-1]:
                    sk = report['segments'].get(key if T2 == 0 else f'{key}@{T2}', {}).get('skipped', {})
                    if sk.get(str(pid), {}).get('reason') == 'hidden or outside':
                        stop = T2
                        break
            db = dets[j]['robust_box'] if args.mask_geometry else dets[j]['box']
            pw, ph = (db[2] - db[0]) * args.pad, (db[3] - db[1]) * args.pad
            b = np.clip([db[0] - pw, db[1] - ph, db[2] + pw, db[3] + ph], 0, [W, H, W, H]) / args.image_scale
            shapes.append({'label': -2 if pid <= M2_BASE else int(pid),
                           'points': [[float(b[0]), float(b[1])], [float(b[2]), float(b[3])]],
                           'shape_type': 'rectangle', 'visible_fraction': round(vis[pid], 3),
                           **({'mask_png': mname, 'mask_value': mvalue[pid]} if args.mask_prompts else {}),
                           **({'frame': T} if T else {}),
                           **({'fill_stop': stop} if stop is not None else {}),
                           'match': {'kind': kind, 'cost': round(cost, 3), 'shift': round(dist, 3),
                                     'size_ratio': round(ratio, 3), 'det_score': round(dets[j]['score'], 3)}})
            seg_rep['people'][name if pid > M2_BASE else f'-2#{M2_BASE - pid}'] = shapes[-1]['match']
        seg_rep['skipped'] = {('-2#%d' % (M2_BASE - p) if p <= M2_BASE else str(p)): v for p, v in skipped.items()}
        seg_rep['unmatched_detections'] = len(dets) - len(used_d)
        if args.mask_prompts and not report_only:
            from PIL import Image
            Image.fromarray(mlab).save(os.path.join(adir, mname))
            det_px = {mvalue[p]: int(dets[matches[p][0]]['mask'].sum()) for p in matches}
            for sh in shapes:   # a body hidden behind a nearer one's detection keeps too little of its own mask
                left = int((mlab == sh['mask_value']).sum())
                sh['match']['mask_px'] = left
                sh['match']['mask_kept'] = round(left / max(1, det_px[sh['mask_value']]), 3)
            shapes = [sh for sh in shapes if sh['match']['mask_px'] >= (args.sub_min_px if T else 100)
                      and sh['match']['mask_kept'] >= args.min_kept]
        new_here = sorted(sh['label'] for sh in shapes) if not report_only else []
        shapes = prev_shapes + (shapes if not report_only else [])
        if not report_only:
            with open(src, 'w') as fh:
                json.dump({'shapes': shapes, 'imageWidth': round(W / args.image_scale),
                           'imageHeight': round(H / args.image_scale), 'batch_frame': f0 - T,
                           'source': f'scripts/match_prompts.py: {os.path.abspath(args.mvfit)} snapped to SAM-3 '
                                     f'"person" detections'}, fh, indent=1)
        seg_rep['new_prompts'] = new_here
        report['segments'][key if zero else f'{key}@{T}'] = seg_rep
        n_skip = {k: v['reason'] for k, v in seg_rep['skipped'].items()}
        print(f'[INFO] {key}' + (f' frame {T}' if T else '') + f': {len(dets)} detections, {len(new_here)} new prompts '
              f'{new_here}; left out {n_skip}', flush=True)
    with open(rep_path, 'w') as fh:
        json.dump(report, fh, indent=1)


if __name__ == '__main__':
    main()
