#!/usr/bin/env python3
"""Inputs of the full-session mask run for one annotated top camera and batch (cosilab).

Writes, with batch-local segment numbers (camXX_seg001..030 in camXX_batchBB/, the numbering of the projected cameras'
clips, dataset/make_raw_segments.py; the 4TU files number segments over the whole session):
  <annot-out>/camXX_batchBB/camXX_segNNN.json   the manual frame-0 boxes (4TU person_bbox_annotations, 1920x1080)
  <video-out>/camXX_batchBB/camXX_segNNN.mp4    960x540 clips: the 4TU video_segs_raw clips scaled (H.264, crf 18), or
                                                for cam05 the 59.94 fps clips of scripts/cam05_resegment.py, copied
  <images-out>/cam05_batchBB/images.zip         cam05 only: every frame as JPEG named by batch frame (00000000.jpg ...),
                                                for Stage 2 (the other cameras' frames are the 4TU images.zip)
Existing outputs are kept, so the script can be rerun after a failure.

python scripts/prepare_full_inputs.py --cam 1 --batch 2 --tu-root <4TU_upload>/processed --cam05-clips <dir> \
    --annot-out <dir> --video-out <dir> [--images-out <dir>]
"""
import argparse
import os
import shutil
import subprocess
import sys
import zipfile

import cv2

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
from utils import cosilab_camera as cc  # noqa: E402  (ffmpeg_exe: the container has no ffmpeg on PATH)

SEGS_PER_BATCH = 30
SEG_FRAMES = 600


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--cam', type=int, required=True)
    ap.add_argument('--batch', type=int, required=True)
    ap.add_argument('--tu-root', required=True, help='4TU_upload/processed')
    ap.add_argument('--cam05-clips', default=None, help='folder of cam05_segNNN.mp4 (session numbering, 59.94 fps)')
    ap.add_argument('--annot-out', required=True)
    ap.add_argument('--video-out', required=True)
    ap.add_argument('--images-out', default=None, help='cam05: where <seq>/images.zip goes')
    ap.add_argument('--jpeg-quality', type=int, default=95)
    args = ap.parse_args()

    cam = f'cam{args.cam:02d}'
    seq = f'{cam}_batch{args.batch:02d}'
    ann_src = os.path.join(args.tu_root, 'human_annotations', 'person_bbox_annotations', seq)
    ann_dir = os.path.join(args.annot_out, seq)
    vid_dir = os.path.join(args.video_out, seq)
    os.makedirs(ann_dir, exist_ok=True)
    os.makedirs(vid_dir, exist_ok=True)
    clips = []
    n_ann = 0
    for s in range(1, SEGS_PER_BATCH + 1):
        g = (args.batch - 1) * SEGS_PER_BATCH + s
        src = os.path.join(ann_src, f'{cam}_seg{g:03d}_frame0.json')
        dst = os.path.join(ann_dir, f'{cam}_seg{s:03d}.json')
        if os.path.exists(src):
            if not os.path.exists(dst):
                shutil.copyfile(src, dst)
            n_ann += 1
        out = os.path.join(vid_dir, f'{cam}_seg{s:03d}.mp4')
        clips.append(out)
        if os.path.exists(out):
            continue
        if args.cam == 5:
            src = os.path.join(args.cam05_clips or '', f'cam05_seg{g:03d}.mp4')
            if not os.path.exists(src):
                sys.exit(f'[ERROR] missing {src}')
            shutil.copyfile(src, out + '.part')
        else:
            src = os.path.join(args.tu_root, 'keypoints', 'video_segs_raw', cam, f'{cam}_seg{g:03d}.mp4')
            if not os.path.exists(src):
                sys.exit(f'[ERROR] missing {src}')
            r = subprocess.run([cc.ffmpeg_exe(), '-nostdin', '-v', 'error', '-y', '-i', src, '-vf', 'scale=960:540', '-c:v', 'libx264',
                                '-crf', '18', '-pix_fmt', 'yuv420p', '-an', '-f', 'mp4', out + '.part'])
            if r.returncode != 0:
                sys.exit(f'[ERROR] ffmpeg failed on {src}')
        n = int(cv2.VideoCapture(out + '.part').get(cv2.CAP_PROP_FRAME_COUNT))
        if n < SEG_FRAMES:
            sys.exit(f'[ERROR] {src}: {n} frames, expected {SEG_FRAMES}')
        os.replace(out + '.part', out)
    print(f'[INFO] {seq}: {n_ann} annotation JSONs, {len(clips)} clips in {vid_dir}')

    if args.cam == 5 and args.images_out:
        zdir = os.path.join(args.images_out, seq)
        zpath = os.path.join(zdir, 'images.zip')
        if os.path.exists(zpath):
            print(f'[INFO] {zpath} exists')
            return
        os.makedirs(zdir, exist_ok=True)
        with zipfile.ZipFile(zpath + '.part', 'w', compression=zipfile.ZIP_STORED) as z:
            for s, clip in enumerate(clips):
                cap = cv2.VideoCapture(clip)
                for i in range(SEG_FRAMES):
                    ok, fr = cap.read()
                    if not ok:
                        sys.exit(f'[ERROR] {clip}: frame {i} unreadable')
                    ok, buf = cv2.imencode('.jpg', fr, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
                    z.writestr(f'{s * SEG_FRAMES + i:08d}.jpg', buf.tobytes())
                cap.release()
        os.replace(zpath + '.part', zpath)
        print(f'[INFO] {zpath}: {len(clips) * SEG_FRAMES} frames')


if __name__ == '__main__':
    main()
