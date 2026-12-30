#!/usr/bin/env python3
"""Render two MVFit outputs side by side (or one alone), with a shared 180-degree camera orbit.

The inputs are MVFit root directories, not the exported vertices directories.
If needed, first export vertices with scripts/export_mvfit_vertices.py, as for
scripts/view_stage3.py. This script reads meshes only, not videos or images.

Example:
  uv run --no-sync python scripts/render_mvfit_comparison.py <mvfit1> <mvfit2> \
      --frames 6000 6600 --stride 2 --output comparison.mp4

With one MVFit directory, the video is that run alone, over the full width.

Requires the viz dependency group and ffmpeg with libx264. The default output
is 2560x1440 at 30 fps, with meshes decimated to roughly 3000 vertices.
The saved viewer camera supplies the starting direction and elevation; its
distance is adjusted to tightly frame both runs throughout the orbit. The
camera orbits the centre of their combined bounds, so independently fitted
floor frames must already be aligned for the comparison to be meaningful.
The floor grid and camera frustums use each run's calibration; cameras may
leave the picture because the orbit is framed around the people.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from scripts.view_stage3 import (  # noqa: E402
    CAMERA_FILE, decimate, mesh_sources, person_color, read_npz_rows, read_run_options, world_cameras,
)


@dataclass
class Mesh:
    pid: int
    frames: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    rows: dict[int, int]


def load_meshes(roots: list[str], frame_range: Optional[list[int]], stride: int, target: int):
    groups = []
    bounds = {}
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for root in roots:
        world = os.path.join(root, "world")
        if not os.path.isdir(world):
            raise ValueError(f"{root} is not an MVFit output with a world/ directory")
        sources = mesh_sources(world, set(), None)
        if not sources:
            raise ValueError(f"No bodies found in {world}")
        group = []
        for pid, path in sources.items():
            with np.load(path) as data:
                frames = data["frame_names"].astype(np.int64)
                faces = data["faces"]
            keep = np.ones(len(frames), dtype=bool)
            if frame_range:
                keep &= (frames >= frame_range[0]) & (frames < frame_range[1])
            keep &= (frames - (frame_range[0] if frame_range else 0)) % stride == 0
            rows = np.flatnonzero(keep)
            if not len(rows):
                continue
            frames = frames[rows]
            if len(np.unique(frames)) != len(frames):
                raise ValueError(f"Duplicate frame numbers in {path}")
            vertices = read_npz_rows(path, "vertices", rows) / np.float32(100.0)
            if not np.isfinite(vertices).all():
                raise ValueError(f"Non-finite vertices in {path}")
            frame_lo, frame_hi = vertices.min(axis=1), vertices.max(axis=1)
            lo = np.minimum(lo, frame_lo.min(axis=0))
            hi = np.maximum(hi, frame_hi.max(axis=0))
            for frame, low, high in zip(frames, frame_lo, frame_hi):
                bounds.setdefault(int(frame), []).append((low, high))
            if target < vertices.shape[1]:
                vertices, faces = decimate(vertices, faces, target)
            group.append(Mesh(pid, frames, vertices, faces, {int(f): i for i, f in enumerate(frames)}))
            print(f"[INFO] {os.path.basename(root)}: loaded id {pid} ({vertices.shape[1]} vertices)", flush=True)
        if not group:
            raise ValueError(f"No meshes in the selected frame range for {root}")
        groups.append(group)
    timeline = np.unique(np.concatenate([mesh.frames for group in groups for mesh in group]))
    return groups, timeline, lo, hi, bounds


def load_cameras(root):
    directories = sorted(glob.glob(os.path.join(root, "cameras", "*", "extrinsics")))
    if not directories:
        raise ValueError(f"No camera extrinsics found in {root}")
    opts = read_run_options(os.path.dirname(directories[0]))
    cameras = world_cameras(None, directories[0], float(opts.get("world_scale", 100.0)))
    if not cameras:
        raise ValueError(f"No camera extrinsics with intrinsics found in {directories[0]}")
    print(f"[INFO] {os.path.basename(root)}: loaded {len(cameras)} cameras", flush=True)
    return cameras


def camera_parameters(lo, hi, saved, panel_width, view_height, timeline, bounds):
    centre = (lo + hi) / 2
    offset = np.asarray(saved["position"], dtype=float) - centre
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("Camera position must contain three finite numbers")
    fov = float(saved["fov"])
    if not 0 < fov < math.pi:
        raise ValueError("Camera field of view must be between 0 and pi")
    angle = math.atan2(offset[1], offset[0])
    elevation = float(offset[2])
    initial_radius = float(np.linalg.norm(offset[:2]))
    focal = view_height / (2 * math.tan(fov / 2))
    corner_mask = np.array([[x, y, z] for x in (False, True) for y in (False, True) for z in (False, True)])
    corners = []
    for frame in timeline:
        boxes = np.asarray(bounds[int(frame)])
        corners.append(np.where(corner_mask[None, :, :], boxes[:, None, 1, :], boxes[:, None, 0, :])
                       .reshape(-1, 3))

    def fits(radius):
        for index, points in enumerate(corners):
            theta = angle + math.pi * index / max(1, len(timeline) - 1)
            eye, right, up, forward = camera_axes(centre, theta, elevation, radius)
            if ((points - eye) @ forward <= 0).any():
                return False
            xy, _ = project(points, eye, right, up, forward, focal, 0, panel_width, 0, view_height)
            if ((xy[:, 0] < panel_width * 0.03).any() or (xy[:, 0] > panel_width * 0.97).any()
                    or (xy[:, 1] < view_height * 0.03).any()
                    or (xy[:, 1] > view_height * 0.97).any()):
                return False
        return True

    lower, upper = 1e-6, max(initial_radius, 1.0)
    while not fits(upper):
        upper *= 2
    for _ in range(32):
        middle = (lower + upper) / 2
        if fits(middle):
            upper = middle
        else:
            lower = middle
    radius = upper * (1 + 1e-6)
    print(f"[INFO] Orbit radius {radius:.2f}m (saved camera radius {initial_radius:.2f}m)", flush=True)
    return centre, angle, elevation, radius, focal


def camera_axes(centre, angle, elevation, radius):
    eye = centre + np.array([radius * math.cos(angle), radius * math.sin(angle), elevation])
    forward = centre - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    return eye, right, np.cross(right, forward), forward


def project(points, eye, right, up, forward, focal, panel_x, panel_width, top, view_height):
    relative = points - eye
    depth = relative @ forward
    xy = np.empty((len(points), 2), dtype=np.float64)
    xy[:, 0] = panel_x + panel_width / 2 + focal * (relative @ right) / depth
    xy[:, 1] = top + view_height / 2 - focal * (relative @ up) / depth
    return xy, depth


def draw_segment(draw, points, color, width, panel_x, panel_width, top, view_height, eye, right, up, forward, focal):
    points = np.asarray(points, dtype=float).copy()
    depth = (points - eye) @ forward
    near = 0.01
    if (depth < near).all():
        return
    if (depth < near).any():
        a = int(np.argmin(depth))
        b = 1 - a
        points[a] += (points[b] - points[a]) * (near - depth[a]) / (depth[b] - depth[a])
    xy, _ = project(points, eye, right, up, forward, focal, panel_x, panel_width, top, view_height)
    start, delta = xy[0], xy[1] - xy[0]
    low, high = 0.0, 1.0
    for p, q in ((-delta[0], start[0] - panel_x), (delta[0], panel_x + panel_width - start[0]),
                 (-delta[1], start[1] - top), (delta[1], top + view_height - start[1])):
        if p == 0:
            if q < 0:
                return
        elif p < 0:
            low = max(low, q / p)
        else:
            high = min(high, q / p)
    if low <= high:
        draw.line((tuple(start + low * delta), tuple(start + high * delta)), fill=color, width=width)


def floor_segments(lo, hi):
    size = math.ceil(max(hi[0] - lo[0], hi[1] - lo[1]) + 4)
    centre = (lo + hi) / 2
    x0, x1 = centre[0] - size / 2, centre[0] + size / 2
    y0, y1 = centre[1] - size / 2, centre[1] + size / 2
    segments = []
    for x in np.arange(math.ceil(x0 * 2) / 2, x1, 0.5):
        segments.append(((x, y0, 0), (x, y1, 0)))
    for y in np.arange(math.ceil(y0 * 2) / 2, y1, 0.5):
        segments.append(((x0, y, 0), (x1, y, 0)))
    return segments


def camera_frustum(camera):
    width, height = camera.size
    scale = 0.3
    x, y = scale * width / (2 * camera.f), scale * height / (2 * camera.f)
    local = np.array([[0, 0, 0], [-x, -y, scale], [x, -y, scale],
                      [x, y, scale], [-x, y, scale]])
    return (local - camera.t) @ camera.R


def draw_cameras(draw, cameras, font, panel_x, panel_width, top, view_height, eye, right, up, forward, focal):
    for camera in cameras:
        points = camera_frustum(camera)
        for a, b in ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)):
            draw_segment(draw, points[[a, b]], (255, 110, 40), 2, panel_x, panel_width, top, view_height,
                         eye, right, up, forward, focal)
        if (points[0] - eye) @ forward > 0:
            xy, _ = project(points[:1], eye, right, up, forward, focal, panel_x, panel_width, top, view_height)
            x, y = xy[0]
            if panel_x + 60 < x < panel_x + panel_width - 60 and top + 20 < y < top + view_height - 20:
                draw.text((x, y), camera.name, font=font, fill=(70, 50, 35), anchor="ms")


def render_group(draw, group, frame, panel_x, panel_width, top, view_height, eye, right, up, forward, focal):
    triangles, depths, colors = [], [], []
    light = np.array([0.3, -0.5, 0.81])
    light /= np.linalg.norm(light)
    for mesh in group:
        row = mesh.rows.get(frame)
        if row is None:
            continue
        vertices = mesh.vertices[row]
        xy, depth = project(vertices, eye, right, up, forward, focal, panel_x, panel_width, top, view_height)
        if ((depth <= 0).any() or (xy[:, 0] < panel_x).any() or (xy[:, 0] > panel_x + panel_width).any()
                or (xy[:, 1] < top).any() or (xy[:, 1] > top + view_height).any()):
            raise RuntimeError(f"Mesh {mesh.pid} is outside the view at frame {frame}")
        face_vertices = vertices[mesh.faces]
        normals = np.cross(face_vertices[:, 1] - face_vertices[:, 0], face_vertices[:, 2] - face_vertices[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
        brightness = 0.52 + 0.40 * np.abs(normals @ light)
        triangles.append(xy[mesh.faces])
        depths.append(depth[mesh.faces].mean(axis=1))
        colors.append(np.clip(np.asarray(person_color(mesh.pid))[None, :] * brightness[:, None], 0, 255).astype(np.uint8))
    if not triangles:
        return
    triangles, depths, colors = np.concatenate(triangles), np.concatenate(depths), np.concatenate(colors)
    for i in np.argsort(depths)[::-1]:
        draw.polygon([tuple(point) for point in triangles[i]], fill=tuple(int(c) for c in colors[i]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", metavar="MVFIT_DIR", help="one or two MVFit output directories")
    parser.add_argument("--output", required=True, help="output MP4 (must not already exist)")
    parser.add_argument("--frames", nargs=2, type=int, metavar=("START", "END"), help="frame range [START, END)")
    parser.add_argument("--stride", type=int, default=1, help="keep every n-th frame")
    parser.add_argument("--fps", type=int, default=30, help="output frames per second")
    parser.add_argument("--width", type=int, default=2560, help="total video width (multiple of 4)")
    parser.add_argument("--height", type=int, default=1440, help="video height (even)")
    parser.add_argument("--verts", type=int, default=3000, help="approximate vertices per mesh")
    parser.add_argument("--camera", default=CAMERA_FILE, help="saved viewer camera JSON")
    args = parser.parse_args()
    if len(args.inputs) > 2:
        parser.error("give one or two MVFit directories")
    if args.stride < 1 or args.fps < 1 or args.verts < 3:
        parser.error("--stride and --fps must be positive, and --verts must be at least 3")
    if args.width < 400 or args.width % 4 or args.height < 200 or args.height % 2:
        parser.error("--width must be a multiple of 4 and at least 400; --height must be even and at least 200")
    if args.frames and args.frames[0] >= args.frames[1]:
        parser.error("--frames END must be greater than START")
    output = Path(args.output).absolute()
    if output.exists():
        parser.error(f"output already exists: {output}")

    recordings = []
    for root in args.inputs:
        with open(os.path.join(root, "summary.json"), encoding="utf-8") as fh:
            summary = json.load(fh)
        recordings.append((summary["session"], summary["batch"]))
    if len(set(recordings)) > 1:
        raise ValueError(f"Inputs are from different recordings: {recordings}")
    groups, timeline, lo, hi, bounds = load_meshes(args.inputs, args.frames, args.stride, args.verts)
    cameras = [load_cameras(root) for root in args.inputs]
    grid = floor_segments(lo, hi)
    panel_width = args.width // len(args.inputs)
    top, bottom = round(args.height * 45 / 720), round(args.height * 28 / 720)
    view_height = args.height - top - bottom
    with open(args.camera, encoding="utf-8") as fh:
        saved = json.load(fh)
    centre, angle, elevation, radius, focal = camera_parameters(lo, hi, saved, panel_width, view_height,
                                                               timeline, bounds)
    font = ImageFont.load_default(size=max(12, round(args.height * 16 / 720)))
    title_font = ImageFont.load_default(size=max(12, round(args.height * 19 / 720)))
    titles = [os.path.basename(os.path.normpath(root)) for root in args.inputs]
    with tempfile.TemporaryDirectory(prefix=".mvfit-render-", dir=output.parent) as tmp:
        partial = os.path.join(tmp, "comparison.mp4")
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                   "-video_size", f"{args.width}x{args.height}", "-framerate", str(args.fps), "-i", "-", "-an",
                   "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", "-n", partial]
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
        try:
            for index, frame in enumerate(timeline):
                theta = angle + math.pi * index / max(1, len(timeline) - 1)
                eye, right, up, forward = camera_axes(centre, theta, elevation, radius)
                image = Image.new("RGB", (args.width, args.height), (239, 242, 245))
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, args.width, top - 1), fill=(24, 31, 42))
                draw.rectangle((0, args.height - bottom, args.width, args.height), fill=(24, 31, 42))
                if len(groups) > 1:
                    draw.line((panel_width, 0, panel_width, args.height), fill=(145, 153, 163), width=2)
                for panel_index, group in enumerate(groups):
                    panel_x = panel_index * panel_width
                    draw.text((panel_x + 12, top * 0.25), titles[panel_index], font=title_font, fill=(255, 255, 255))
                    for segment in grid:
                        draw_segment(draw, segment, (195, 201, 207), 1, panel_x, panel_width, top, view_height,
                                     eye, right, up, forward, focal)
                    render_group(draw, group, int(frame), panel_x, panel_width, top, view_height,
                                 eye, right, up, forward, focal)
                    draw_cameras(draw, cameras[panel_index], font, panel_x, panel_width, top, view_height,
                                 eye, right, up, forward, focal)
                draw.text((12, args.height - bottom + 3), f"Frame {frame}  |  180 degree orbit",
                          font=font, fill=(255, 255, 255))
                encoder.stdin.write(image.tobytes())
                if (index + 1) % 25 == 0:
                    print(f"[INFO] Rendered {index + 1}/{len(timeline)}", flush=True)
        finally:
            encoder.stdin.close()
            status = encoder.wait()
        if status:
            raise RuntimeError(f"ffmpeg failed with exit status {status}")
        os.link(partial, output)
    print(f"[INFO] Saved {output}", flush=True)


if __name__ == "__main__":
    main()
