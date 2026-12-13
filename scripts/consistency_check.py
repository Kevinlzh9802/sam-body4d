"""Flag identity jumps in a Stage 1 / gap-filled mask folder (numbers only).

Rule of thumb from the dataset: people don't appear, vanish or teleport mid-view.
  boundary: person's mask on the last frame of clip k vs first frame of clip k+1
  jump:     centroid moves more than --jump x sqrt(area) between frames `step` apart
  takeover: a mask collapses (< --collapse of its running median) while it was touching another id
Writes <out>.json; prints a summary.
"""
import argparse, io, json, zipfile
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--seq-dir', required=True)
ap.add_argument('--frames', default=None, help='a-b session frames to check')
ap.add_argument('--step', type=int, default=6)
ap.add_argument('--jump', type=float, default=0.8)
ap.add_argument('--jump-in', type=float, default=2.0, help='within-clip jump, in mask widths')
ap.add_argument('--min-area', type=int, default=1500)
ap.add_argument('--edge', type=int, default=25)
ap.add_argument('--collapse', type=float, default=0.25)
ap.add_argument('--out', required=True)
a = ap.parse_args()

segs = sorted(json.load(open(a.seq_dir + '/id_mapping.json'))['segments'], key=lambda s: s['frame_start'])
z = zipfile.ZipFile(a.seq_dir + '/masks.zip')
names = set(z.namelist())
lo, hi = (map(int, a.frames.split('-')) if a.frames else (0, 10**9))

def stats(f, c2a):
    n = f'{f:08d}.png'
    if n not in names: return None
    m = np.array(Image.open(io.BytesIO(z.read(n))))
    out = {}
    for c, act in c2a.items():
        ys, xs = np.nonzero(m == c)
        if len(xs) == 0: continue
        out[act] = (xs.mean(), ys.mean(), len(xs), (xs.min(), ys.min(), xs.max(), ys.max()))
    return out

def far(p, q):
    d = np.hypot(p[0] - q[0], p[1] - q[1]); r = np.sqrt(min(p[2], q[2]))
    return d / max(r, 1.0)

rep = {'boundary': [], 'jump': [], 'takeover': []}
flagged = set()
H, W = 540, 960
def near_edge(p):
    b = p[3]; return b[0] < a.edge or b[1] < a.edge or b[2] > W - 1 - a.edge or b[3] > H - 1 - a.edge
prev_end = None
for s in segs:
    f0 = s['frame_start']; n = s.get('frame_count', 600)
    if f0 + n <= lo or f0 > hi: prev_end = None; continue
    c2a = {int(c): int(v) for c, v in s['consecutive_to_actual'].items()}
    key = s['segment_key']
    first = stats(f0, c2a)
    if prev_end is not None and first is not None:
        for act, p in first.items():
            if act in prev_end[1] and act != -2 and far(prev_end[1][act], p) > a.jump:
                rep['boundary'].append({'seg': key, 'id': act, 'prev_end': [round(prev_end[1][act][0]), round(prev_end[1][act][1])],
                                        'start': [round(p[0]), round(p[1])], 'dist_in_widths': round(far(prev_end[1][act], p), 2)})
    last, hist = first or {}, {}
    for f in range(f0 + a.step, f0 + n, a.step):
        cur = stats(f, c2a)
        if cur is None: break
        for act, p in cur.items():
            if act == -2: continue
            hist.setdefault(act, []).append(p[2])
            if act in last and min(p[2], last[act][2]) >= a.min_area and far(last[act], p) > a.jump_in and not near_edge(p) and not near_edge(last[act]):
                rep['jump'].append({'seg': key, 'frame': f, 'clip_s': round((f - f0) / 59.94, 1), 'id': act,
                                    'from': [round(last[act][0]), round(last[act][1])], 'to': [round(p[0]), round(p[1])],
                                    'dist_in_widths': round(far(last[act], p), 2)})
        for act, p in last.items():
            if act == -2: continue
            med = np.median(hist.get(act, [p[2]])[-30:])
            q = cur.get(act)
            bx = p[3]
            if (q is None or q[2] < a.collapse * med) and med > a.min_area and not near_edge(p) and (act, s['segment_key']) not in flagged:
                grew = [o for o, r in cur.items() if o != act and o in last and r[2] > 1.3 * last[o][2]
                        and bx[0] <= r[0] <= bx[2] + 40 and bx[1] - 40 <= r[1] <= bx[3] + 40]
                if not grew: continue
                flagged.add((act, s['segment_key']))
                rep['takeover'].append({'seg': key, 'frame': f, 'clip_s': round((f - f0) / 59.94, 1), 'id': act,
                                        'area_before': int(med), 'area_after': int(q[2]) if q else 0, 'neighbour_grew': grew})
        last = {**{k: v for k, v in last.items() if k not in cur}, **cur} if False else cur
    prev_end = (key, last)

json.dump(rep, open(a.out, 'w'), indent=1)
for k, v in rep.items():
    print(f'{k}: {len(v)}')
    for x in v[:25]: print('   ', x)
