#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path

import cv2
import h5py
import numpy as np


CAMERAS = ("front_camera", "head_camera", "left_camera", "right_camera")


def decode_rgb(raw):
    data = bytes(raw).rstrip(b"\0")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("failed to decode JPEG image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def make_intrinsic(width, height, fovy_deg):
    fy = height / (2.0 * math.tan(math.radians(fovy_deg) / 2.0))
    return np.array(
        [[fy, 0.0, width / 2.0], [0.0, fy, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def look_at_world_to_cv(position, target):
    position = np.asarray(position, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    z_axis = target - position
    z_axis /= np.linalg.norm(z_axis)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    x_axis = np.cross(z_axis, up)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    rotation = np.stack([x_axis, y_axis, z_axis], axis=0)
    translation = -rotation @ position
    return rotation.astype(np.float32), translation.astype(np.float32)


def parse_vec3(text):
    vals = [float(x) for x in text.split(",")]
    if len(vals) != 3:
        raise argparse.ArgumentTypeError("expected comma-separated x,y,z")
    return vals


def parse_frames(spec, total):
    if spec == "all":
        return list(range(total))
    if spec == "key":
        return sorted(set([0, total // 2, total - 1]))
    return [i for i in (int(x) for x in spec.split(",") if x.strip()) if 0 <= i < total]


class TSDFVolume:
    def __init__(self, bounds_min, bounds_max, voxel_size, trunc_margin):
        self.bounds_min = np.asarray(bounds_min, dtype=np.float32)
        self.bounds_max = np.asarray(bounds_max, dtype=np.float32)
        self.voxel_size = float(voxel_size)
        dims = np.ceil((self.bounds_max - self.bounds_min) / self.voxel_size).astype(np.int32)
        self.dims = dims
        xs = self.bounds_min[0] + (np.arange(dims[0], dtype=np.float32) + 0.5) * self.voxel_size
        ys = self.bounds_min[1] + (np.arange(dims[1], dtype=np.float32) + 0.5) * self.voxel_size
        zs = self.bounds_min[2] + (np.arange(dims[2], dtype=np.float32) + 0.5) * self.voxel_size
        grid = np.meshgrid(xs, ys, zs, indexing="ij")
        self.points = np.stack(grid, axis=-1).reshape(-1, 3).astype(np.float32)
        self.tsdf = np.ones(len(self.points), dtype=np.float32)
        self.weight = np.zeros(len(self.points), dtype=np.float32)
        self.color = np.zeros((len(self.points), 3), dtype=np.float32)
        self.trunc_margin = float(trunc_margin)

    def integrate(self, rgb, depth_m, intrinsic, extrinsic, obs_weight=1.0, batch_size=350000):
        h, w = depth_m.shape
        rotation = extrinsic[:, :3].astype(np.float32)
        translation = extrinsic[:, 3].astype(np.float32)
        fx, fy = intrinsic[0, 0], intrinsic[1, 1]
        cx, cy = intrinsic[0, 2], intrinsic[1, 2]

        for start in range(0, len(self.points), batch_size):
            end = min(start + batch_size, len(self.points))
            pw = self.points[start:end]
            pc = pw @ rotation.T + translation
            z = pc[:, 2]
            valid = z > 1e-4
            u = np.rint(fx * pc[:, 0] / np.maximum(z, 1e-6) + cx).astype(np.int32)
            v = np.rint(fy * pc[:, 1] / np.maximum(z, 1e-6) + cy).astype(np.int32)
            valid &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
            if not np.any(valid):
                continue

            idx_projected = np.nonzero(valid)[0]
            u_projected = u[idx_projected]
            v_projected = v[idx_projected]
            depth_val = depth_m[v_projected, u_projected]
            valid_depth = np.isfinite(depth_val) & (depth_val > 1e-4)
            if not np.any(valid_depth):
                continue

            idx_depth = idx_projected[valid_depth]
            u_depth = u_projected[valid_depth]
            v_depth = v_projected[valid_depth]
            depth_val = depth_val[valid_depth]
            sdf = depth_val - z[idx_depth]
            keep = sdf >= -self.trunc_margin
            if not np.any(keep):
                continue

            idx_local = idx_depth[keep]
            u_keep = u_depth[keep]
            v_keep = v_depth[keep]
            sdf = sdf[keep]
            dist = np.clip(sdf / self.trunc_margin, -1.0, 1.0).astype(np.float32)
            idx_global = start + idx_local
            old_w = self.weight[idx_global]
            new_w = old_w + obs_weight
            self.tsdf[idx_global] = (self.tsdf[idx_global] * old_w + obs_weight * dist) / new_w

            color_keep = rgb[v_keep, u_keep].astype(np.float32)
            self.color[idx_global] = (self.color[idx_global] * old_w[:, None] + obs_weight * color_keep) / new_w[:, None]
            self.weight[idx_global] = new_w

    def _sample_flat(self, points_world):
        coords = (points_world - self.bounds_min) / self.voxel_size - 0.5
        idx = np.rint(coords).astype(np.int32)
        inside = (
            (idx[:, 0] >= 0)
            & (idx[:, 0] < self.dims[0])
            & (idx[:, 1] >= 0)
            & (idx[:, 1] < self.dims[1])
            & (idx[:, 2] >= 0)
            & (idx[:, 2] < self.dims[2])
        )
        flat = idx[:, 0] * (self.dims[1] * self.dims[2]) + idx[:, 1] * self.dims[2] + idx[:, 2]
        flat[~inside] = -1
        return flat, inside

    def raycast(self, cam_position, cam_rotation, cam_translation, intrinsic, width, height, near=0.2, far=3.5):
        fx, fy = intrinsic[0, 0], intrinsic[1, 1]
        cx, cy = intrinsic[0, 2], intrinsic[1, 2]
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        dirs_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1).astype(np.float32)
        dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
        dirs_world = dirs_cam.reshape(-1, 3) @ cam_rotation
        origin = np.asarray(cam_position, dtype=np.float32)

        steps = np.arange(near, far, self.voxel_size * 0.55, dtype=np.float32)
        n_rays = dirs_world.shape[0]
        prev_tsdf = np.ones(n_rays, dtype=np.float32)
        prev_t = np.full(n_rays, near, dtype=np.float32)
        active = np.ones(n_rays, dtype=bool)
        hit = np.zeros(n_rays, dtype=bool)
        hit_t = np.zeros(n_rays, dtype=np.float32)
        hit_color = np.zeros((n_rays, 3), dtype=np.float32)

        for t in steps:
            if not np.any(active):
                break
            active_idx = np.nonzero(active)[0]
            pts = origin[None, :] + dirs_world[active_idx] * t
            flat, inside = self._sample_flat(pts)
            vals = np.ones(len(active_idx), dtype=np.float32)
            weights = np.zeros(len(active_idx), dtype=np.float32)
            valid = inside & (flat >= 0)
            vals[valid] = self.tsdf[flat[valid]]
            weights[valid] = self.weight[flat[valid]]

            prev_vals = prev_tsdf[active_idx]
            crossed = valid & (weights > 0) & (prev_vals > 0) & (vals <= 0)
            if np.any(crossed):
                ids = active_idx[crossed]
                denom = prev_vals[crossed] - vals[crossed]
                alpha = np.where(np.abs(denom) > 1e-6, prev_vals[crossed] / denom, 0.0)
                t_hit = prev_t[ids] + alpha * (t - prev_t[ids])
                hit[ids] = True
                hit_t[ids] = t_hit
                color_ids = flat[crossed]
                hit_color[ids] = self.color[color_ids]
                active[ids] = False

            update = valid & (weights > 0)
            prev_tsdf[active_idx[update]] = vals[update]
            prev_t[active_idx[update]] = t

        rgb = hit_color.reshape(height, width, 3).clip(0, 255).astype(np.uint8)
        depth = hit_t.reshape(height, width).astype(np.float32)
        mask = hit.reshape(height, width).astype(np.uint8)
        if np.any(mask == 0):
            rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            rgb_bgr = cv2.inpaint(rgb_bgr, 255 * (1 - mask), 3, cv2.INPAINT_TELEA)
            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        return rgb, depth, mask

    def surface_splat(self, cam_rotation, cam_translation, intrinsic, width, height, tsdf_band=0.18, radius=2):
        surface = (self.weight > 0) & (np.abs(self.tsdf) <= tsdf_band)
        points = self.points[surface]
        colors = self.color[surface]
        if len(points) == 0:
            return (
                np.zeros((height, width, 3), dtype=np.uint8),
                np.zeros((height, width), dtype=np.float32),
                np.zeros((height, width), dtype=np.uint8),
            )

        pc = points @ cam_rotation.T + cam_translation
        z = pc[:, 2]
        valid = z > 1e-4
        pc = pc[valid]
        z = z[valid]
        colors = colors[valid]
        u = intrinsic[0, 0] * pc[:, 0] / z + intrinsic[0, 2]
        v = intrinsic[1, 1] * pc[:, 1] / z + intrinsic[1, 2]
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(v).astype(np.int32)
        in_img = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
        ui, vi, z, colors = ui[in_img], vi[in_img], z[in_img], colors[in_img]

        order = np.argsort(z)[::-1]
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        depth = np.zeros((height, width), dtype=np.float32)
        mask = np.zeros((height, width), dtype=np.uint8)
        zbuf = np.full((height, width), np.inf, dtype=np.float32)
        for idx in order:
            x0, y0, z0 = ui[idx], vi[idx], z[idx]
            color = colors[idx].clip(0, 255).astype(np.uint8)
            for dy in range(-radius, radius + 1):
                yy = y0 + dy
                if yy < 0 or yy >= height:
                    continue
                for dx in range(-radius, radius + 1):
                    xx = x0 + dx
                    if xx < 0 or xx >= width:
                        continue
                    if z0 < zbuf[yy, xx]:
                        zbuf[yy, xx] = z0
                        depth[yy, xx] = z0
                        rgb[yy, xx] = color
                        mask[yy, xx] = 1

        if np.any(mask == 0):
            rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            rgb_bgr = cv2.inpaint(rgb_bgr, 255 * (1 - mask), 3, cv2.INPAINT_TELEA)
            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        return rgb, depth, mask


def render_frame(h5, frame_idx, args):
    volume = TSDFVolume(args.bounds_min, args.bounds_max, args.voxel_size, args.trunc_margin)
    for camera in CAMERAS:
        group = h5[f"observation/{camera}"]
        rgb = decode_rgb(group["rgb"][frame_idx])
        depth_m = np.asarray(group["depth"][frame_idx], dtype=np.float32) / 1000.0
        intrinsic = np.asarray(group["intrinsic_cv"][frame_idx], dtype=np.float32)
        extrinsic = np.asarray(group["extrinsic_cv"][frame_idx], dtype=np.float32)
        volume.integrate(rgb, depth_m, intrinsic, extrinsic)

    target_k = make_intrinsic(args.width, args.height, args.fovy)
    target_r, target_t = look_at_world_to_cv(args.camera_position, args.look_at)
    if args.render_mode == "raycast":
        rgb, depth, mask = volume.raycast(
            np.asarray(args.camera_position, dtype=np.float32),
            target_r,
            target_t,
            target_k,
            args.width,
            args.height,
            near=args.near,
            far=args.far,
        )
    else:
        rgb, depth, mask = volume.surface_splat(
            target_r,
            target_t,
            target_k,
            args.width,
            args.height,
            tsdf_band=args.surface_band,
            radius=args.splat_radius,
        )
    return rgb, depth, mask, target_k, target_r, target_t, volume


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="/meta_eon_cfs/home/lqc/dataset/robotwin_adjust_bottle/demo_clean")
    parser.add_argument("--output", default="/meta_eon_cfs/home/lqc/dataset/robotwin_adjust_bottle/tsdf_robot_base_view_front")
    parser.add_argument("--episodes", default="0")
    parser.add_argument("--frames", default="key")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--fovy", type=float, default=37.0)
    parser.add_argument("--camera-position", type=parse_vec3, default=[0.0, 0.65, 1.35])
    parser.add_argument("--look-at", type=parse_vec3, default=[0.0, -0.15, 0.82])
    parser.add_argument("--bounds-min", type=parse_vec3, default=[-0.7, -0.75, 0.68])
    parser.add_argument("--bounds-max", type=parse_vec3, default=[0.7, 0.35, 1.45])
    parser.add_argument("--voxel-size", type=float, default=0.01)
    parser.add_argument("--trunc-margin", type=float, default=0.04)
    parser.add_argument("--near", type=float, default=0.2)
    parser.add_argument("--far", type=float, default=3.5)
    parser.add_argument("--render-mode", choices=["surface", "raycast"], default="surface")
    parser.add_argument("--surface-band", type=float, default=0.16)
    parser.add_argument("--splat-radius", type=int, default=2)
    args = parser.parse_args()

    dataset = Path(args.dataset)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    if args.episodes == "all":
        episode_ids = sorted(int(p.stem.replace("episode", "")) for p in (dataset / "data").glob("episode*.hdf5"))
    else:
        episode_ids = [int(x) for x in args.episodes.split(",") if x.strip()]

    metadata = vars(args).copy()
    metadata["dataset"] = str(dataset)
    metadata["source_cameras"] = list(CAMERAS)
    metadata["depth_unit"] = "meters for generated depth .npy"
    with open(output / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    for episode_id in episode_ids:
        h5_path = dataset / "data" / f"episode{episode_id}.hdf5"
        ep_out = output / f"episode{episode_id}"
        rgb_out = ep_out / "rgb"
        depth_out = ep_out / "depth"
        mask_out = ep_out / "mask"
        for d in (rgb_out, depth_out, mask_out):
            d.mkdir(parents=True, exist_ok=True)

        with h5py.File(h5_path, "r") as h5:
            total = h5["observation/head_camera/depth"].shape[0]
            frame_ids = parse_frames(args.frames, total)
            for frame_idx in frame_ids:
                rgb, depth, mask, target_k, target_r, target_t, volume = render_frame(h5, frame_idx, args)
                cv2.imwrite(str(rgb_out / f"frame{frame_idx:04d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                np.save(depth_out / f"frame{frame_idx:04d}.npy", depth)
                cv2.imwrite(str(mask_out / f"frame{frame_idx:04d}.png"), mask * 255)
                print(
                    f"episode {episode_id} frame {frame_idx}: "
                    f"voxels={volume.dims.tolist()} integrated={int(np.count_nonzero(volume.weight))} "
                    f"mask={float(mask.mean()):.3f}"
                )


if __name__ == "__main__":
    main()
