#!/usr/bin/env python3
"""Inputs of the full-session mask run for one annotated top camera and batch (cosilab).

Writes, with batch-local segment numbers (camXX_seg001..030 in camXX_batchBB/, the numbering of the projected cameras'
clips, dataset/make_raw_segments.py; the 4TU files number segments over the whole session):
  <annot-out>/camXX_batchBB/camXX_segNNN.json   the manual frame-0 boxes (4TU person_bbox_annotations, 1920x1080)
  <video-out>/camXX_batchBB/camXX_segNNN.mp4    960x540 clips: the 4TU video_segs_raw clips scaled (H.264, crf 18), or
                                                for cam05 the 59.94 fps clips of scripts/cam05_resegment.py, copied
  <images-out>/camXX_batchBB/images.zip         cam05, and cameras whose 4TU images.zip lacks frames (clips without
                                                masks were left out of it): every frame as JPEG named by batch frame
                                                (00000000.jpg ...), for Stage 2 (otherwise the 4TU images.zip)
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
    n_frames = []   # per clip: SEG_FRAMES, fewer only for the session's last clip (the recording ends in it)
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
        nxt = (os.path.join(args.cam05_clips or '', f'cam05_seg{g + 1:03d}.mp4') if args.cam == 5 else
               os.path.join(args.tu_root, 'keypoints', 'video_segs_raw', cam, f'{cam}_seg{g + 1:03d}.mp4'))
        last_of_session = not os.path.exists(nxt)
        if os.path.exists(out):
            clips.append(out)
            n_frames.append(min(int(cv2.VideoCapture(out).get(cv2.CAP_PROP_FRAME_COUNT)), SEG_FRAMES))
            if last_of_session:
                break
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
        if n < SEG_FRAMES and not (last_of_session and n > 0):
            sys.exit(f'[ERROR] {src}: {n} frames, expected {SEG_FRAMES}')
        os.replace(out + '.part', out)
        clips.append(out)
        n_frames.append(min(n, SEG_FRAMES))
        if last_of_session:
            print(f'[INFO] {out}: last clip of the session, {n} frames')
            break
    print(f'[INFO] {seq}: {n_ann} annotation JSONs, {len(clips)} clips in {vid_dir}')

    # Stage 2 frames: the 4TU images.zip, unless it lacks frames (it skips clips that had no masks, e.g. 3 clips of
    # cam06 batch 1) or is cam05's old 25 fps one: then every frame of the clips, as JPEG named by batch frame
    tu_zip = os.path.join(args.tu_root, 'keypoints', 'sam3_output', seq, 'images.zip')
    n_tu = len(zipfile.ZipFile(tu_zip).namelist()) if os.path.exists(tu_zip) else 0
    need_own = args.cam == 5 or n_tu < sum(n_frames)
    if not need_own:
        print(f'[INFO] Stage 2 frames: {tu_zip} ({n_tu} frames)')
    elif args.images_out:
        print(f'[INFO] Stage 2 frames: own archive ({"cam05" if args.cam == 5 else f"4TU has {n_tu} of {sum(n_frames)}"})')
        zdir = os.path.join(args.images_out, seq)
        zpath = os.path.join(zdir, 'images.zip')
        if os.path.exists(zpath):
            print(f'[INFO] {zpath} exists')
            return
        os.makedirs(zdir, exist_ok=True)
        with zipfile.ZipFile(zpath + '.part', 'w', compression=zipfile.ZIP_STORED) as z:
            for s, (clip, nf) in enumerate(zip(clips, n_frames)):
                cap = cv2.VideoCapture(clip)
                for i in range(nf):
                    ok, fr = cap.read()
                    if not ok:
                        sys.exit(f'[ERROR] {clip}: frame {i} unreadable')
                    ok, buf = cv2.imencode('.jpg', fr, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
                    z.writestr(f'{s * SEG_FRAMES + i:08d}.jpg', buf.tobytes())
                cap.release()
        os.replace(zpath + '.part', zpath)
        print(f'[INFO] {zpath}: {sum(n_frames)} frames')


if __name__ == '__main__':
    main()
