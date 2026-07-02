from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from policy.DreamTriple.deploy_policy import (
    _extract_geometry_from_observation,
    _save_geometry_rollout_npz,
)


def _camera_payload(offset: int) -> dict[str, np.ndarray]:
    rgb = np.full((4, 5, 3), offset, dtype=np.uint8)
    depth = np.full((4, 5), 1000 + offset, dtype=np.float64)
    intrinsic = np.eye(3, dtype=np.float32) * (1 + offset)
    extrinsic = np.ones((3, 4), dtype=np.float32) * offset
    cam2world = np.eye(4, dtype=np.float32) * (1 + offset)
    return {
        "rgb": rgb,
        "depth": depth,
        "intrinsic_cv": intrinsic,
        "extrinsic_cv": extrinsic,
        "cam2world_gl": cam2world,
    }


class GeometryRolloutTest(unittest.TestCase):
    def test_extract_geometry_from_observation_keeps_raw_camera_tensors(self) -> None:
        cameras = {
            "head_camera": _camera_payload(1),
            "left_camera": _camera_payload(2),
            "right_camera": _camera_payload(3),
        }

        geometry = _extract_geometry_from_observation(cameras)

        self.assertEqual(set(geometry), {"head_camera", "left_camera", "right_camera"})
        self.assertEqual(geometry["head_camera"]["rgb"].shape, (4, 5, 3))
        self.assertEqual(geometry["left_camera"]["depth"].dtype, np.float32)
        self.assertEqual(geometry["right_camera"]["intrinsic_cv"].shape, (3, 3))
        self.assertEqual(geometry["right_camera"]["extrinsic_cv"].shape, (3, 4))

    def test_save_geometry_rollout_npz_writes_metadata_and_selected_frames(self) -> None:
        geometry0 = {
            "head_camera": _camera_payload(1),
            "left_camera": _camera_payload(2),
            "right_camera": _camera_payload(3),
        }
        geometry1 = {
            "head_camera": _camera_payload(4),
            "left_camera": _camera_payload(5),
            "right_camera": _camera_payload(6),
        }
        frames = [
            {
                "step_index": 0,
                "geometry": geometry0,
                "input_head": np.zeros((2, 3, 3), dtype=np.uint8),
                "input_left": np.ones((2, 3, 3), dtype=np.uint8),
                "input_right": np.full((2, 3, 3), 2, dtype=np.uint8),
                "state": np.zeros(14, dtype=np.float32),
            },
            {
                "step_index": 24,
                "geometry": geometry1,
                "input_head": np.full((2, 3, 3), 3, dtype=np.uint8),
                "input_left": np.full((2, 3, 3), 4, dtype=np.uint8),
                "input_right": np.full((2, 3, 3), 5, dtype=np.uint8),
                "state": np.ones(14, dtype=np.float32),
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rollout.npz"
            _save_geometry_rollout_npz(
                path=path,
                frames=frames,
                frame_steps=[0, 24],
                metadata={"raw_seed": 0, "task_name": "adjust_bottle"},
                episode_index=0,
                call_index=1,
                block_start=0,
                block_idx=1,
                prompt="adjust the bottle",
            )
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(data["frame_steps"].tolist(), [0, 24])
                self.assertEqual(data["rgb_head"].shape, (2, 4, 5, 3))
                self.assertEqual(data["model_rgb_left"].shape, (2, 2, 3, 3))
                self.assertEqual(data["depth_right"].dtype, np.float32)
                metadata = json.loads(str(data["metadata_json"]))
                self.assertEqual(metadata["raw_seed"], 0)
                self.assertEqual(metadata["episode_index"], 0)
                self.assertEqual(metadata["call_index"], 1)


if __name__ == "__main__":
    unittest.main()
