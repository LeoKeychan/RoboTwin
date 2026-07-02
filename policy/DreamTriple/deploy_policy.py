from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
import torch
import torch.distributed as dist
from tianshou.data import Batch

DEFAULT_DREAMTRIPLE_ROOT = "/meta_eon_cfs/home/lqc/dreamtriple"
DEFAULT_MODEL_PATH = "/meta_eon_cfs/home/lqc/dreamtriple/checkpoints/robotwin_triple_target/checkpoint-4000"
DEFAULT_TOKENIZER_PATH = "/meta_eon_cfs/home/lqc/dreamtriple/checkpoints/umt5-xxl"
GEOMETRY_CAMERAS = ("head_camera", "left_camera", "right_camera")
GEOMETRY_CAMERA_ALIASES = {
    "head_camera": "head",
    "left_camera": "left",
    "right_camera": "right",
}


def _add_dreamtriple_to_path(dreamtriple_root: str) -> None:
    root = Path(dreamtriple_root).expanduser().resolve()
    if not (root / "groot").is_dir():
        raise FileNotFoundError(f"DreamTriple/DreamZero root has no groot/: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _init_dist(device: str) -> None:
    if device.startswith("cuda:"):
        torch.cuda.set_device(int(device.split(":", 1)[1]))
    if dist.is_initialized():
        return
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29541")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)


def _as_rgb_uint8(frame: Any, name: str) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"{name} must be RGB [H,W,3], got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _resize_rgb(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def _action_chunk_to_numpy(value: Any, dim: int = 14) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value, dtype=np.float32)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        arr = arr.reshape(arr.shape[0], -1)
    if arr.shape[1] < dim:
        arr = np.pad(arr, ((0, 0), (0, dim - arr.shape[1])))
    return np.array(arr[:, :dim], dtype=np.float32, copy=True)


def _normalize_server_model_path(model_path: Any, dreamtriple_root: str) -> Path | None:
    if model_path is None or str(model_path).strip() == "":
        return None
    path = Path(str(model_path)).expanduser()
    if not path.is_absolute():
        path = Path(dreamtriple_root).expanduser() / path
    return path.resolve()


def _server_model_path_from_metadata(metadata: dict[str, Any], dreamtriple_root: str) -> Path:
    server_model_path = _normalize_server_model_path(metadata.get("model_path"), dreamtriple_root)
    if server_model_path is None:
        raise ValueError(
            "DreamTriple server metadata does not include model_path; cannot report checkpoint. "
            f"server metadata: {metadata}"
        )
    return server_model_path


def _checkpoint_dir_name(checkpoint_num: Any) -> str | None:
    if checkpoint_num is None or str(checkpoint_num).strip() in {"", "None", "none", "null"}:
        return None
    checkpoint = str(checkpoint_num).strip()
    if checkpoint.startswith("checkpoint-"):
        return checkpoint
    return f"checkpoint-{checkpoint}"


def _model_path_from_ckpt_args(usr_args: dict[str, Any], dreamtriple_root: str) -> Path | None:
    ckpt_setting = str(usr_args.get("ckpt_setting") or "").strip()
    checkpoint_dir = _checkpoint_dir_name(usr_args.get("checkpoint_num"))
    if not ckpt_setting or ckpt_setting == "server" or checkpoint_dir is None:
        return None
    return (Path(dreamtriple_root).expanduser() / "checkpoints" / ckpt_setting / checkpoint_dir).resolve()


def _validate_server_checkpoint(server_model_path: Path, expected_model_path: Path | None) -> None:
    if expected_model_path is None:
        return
    expected_checkpoint_dir = expected_model_path.name
    if server_model_path.name != expected_checkpoint_dir:
        raise ValueError(
            "DreamTriple server checkpoint number mismatch. "
            f"Eval expects {expected_checkpoint_dir}, but server is serving {server_model_path.name} "
            f"from {server_model_path}. Restart serve_dreamtriple_policy.py with the matching "
            "--model-path, or fix eval.sh checkpoint_num."
        )


def _extract_geometry_from_observation(
    cameras: dict[str, Any],
    camera_names: tuple[str, ...] = GEOMETRY_CAMERAS,
) -> dict[str, dict[str, np.ndarray]]:
    geometry: dict[str, dict[str, np.ndarray]] = {}
    for camera_name in camera_names:
        if camera_name not in cameras:
            raise KeyError(f"Missing camera for geometry rollout: {camera_name}")
        camera = cameras[camera_name]
        missing = [
            key
            for key in ("rgb", "depth", "intrinsic_cv", "extrinsic_cv", "cam2world_gl")
            if key not in camera
        ]
        if missing:
            raise KeyError(
                f"Missing geometry keys for {camera_name}: {missing}. "
                "Set save_geometry_rollout_dir through eval.sh so eval_policy enables data_type.depth."
            )
        geometry[camera_name] = {
            "rgb": _as_rgb_uint8(camera["rgb"], f"{camera_name}.rgb"),
            "depth": np.asarray(camera["depth"], dtype=np.float32),
            "intrinsic_cv": np.asarray(camera["intrinsic_cv"], dtype=np.float32),
            "extrinsic_cv": np.asarray(camera["extrinsic_cv"], dtype=np.float32),
            "cam2world_gl": np.asarray(camera["cam2world_gl"], dtype=np.float32),
        }
    return geometry


def _save_geometry_rollout_npz(
    *,
    path: Path,
    frames: list[dict[str, Any]],
    frame_steps: list[int],
    metadata: dict[str, Any],
    episode_index: int,
    call_index: int,
    block_start: int,
    block_idx: int,
    prompt: str,
) -> None:
    if len(frames) != len(frame_steps):
        raise ValueError(f"frames/frame_steps length mismatch: {len(frames)} vs {len(frame_steps)}")

    merged_metadata = dict(metadata)
    merged_metadata.update(
        {
            "episode_index": int(episode_index),
            "call_index": int(call_index),
            "block_start": int(block_start),
            "block_idx": int(block_idx),
            "frame_steps": [int(step) for step in frame_steps],
            "prompt": str(prompt),
            "depth_unit": "millimeters",
            "source_cameras": list(GEOMETRY_CAMERAS),
        }
    )

    arrays: dict[str, np.ndarray] = {
        "frame_steps": np.asarray(frame_steps, dtype=np.int32),
        "state": np.stack([np.asarray(frame["state"], dtype=np.float32) for frame in frames], axis=0),
        "metadata_json": np.asarray(json.dumps(merged_metadata, sort_keys=True)),
    }
    model_key_by_camera = {
        "head_camera": "input_head",
        "left_camera": "input_left",
        "right_camera": "input_right",
    }
    for camera_name in GEOMETRY_CAMERAS:
        alias = GEOMETRY_CAMERA_ALIASES[camera_name]
        arrays[f"rgb_{alias}"] = np.stack(
            [frame["geometry"][camera_name]["rgb"] for frame in frames],
            axis=0,
        )
        arrays[f"depth_{alias}"] = np.stack(
            [frame["geometry"][camera_name]["depth"] for frame in frames],
            axis=0,
        ).astype(np.float32)
        arrays[f"intrinsic_{alias}"] = np.stack(
            [frame["geometry"][camera_name]["intrinsic_cv"] for frame in frames],
            axis=0,
        ).astype(np.float32)
        arrays[f"extrinsic_{alias}"] = np.stack(
            [frame["geometry"][camera_name]["extrinsic_cv"] for frame in frames],
            axis=0,
        ).astype(np.float32)
        arrays[f"cam2world_gl_{alias}"] = np.stack(
            [frame["geometry"][camera_name]["cam2world_gl"] for frame in frames],
            axis=0,
        ).astype(np.float32)
        arrays[f"model_rgb_{alias}"] = np.stack(
            [frame[model_key_by_camera[camera_name]] for frame in frames],
            axis=0,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


class DreamTripleRoboTwinPolicy:
    """RoboTwin policy for the DreamTriple triple-view target experiment.

    The observed source is [head, right; left, black]. The checkpoint transform
    also receives a black target_front placeholder so training/eval use the same
    source/target keys, but inference action generation only consumes images.
    """

    def __init__(self, usr_args: dict[str, Any]):
        dreamtriple_root = usr_args.get("dreamtriple_root", DEFAULT_DREAMTRIPLE_ROOT)
        _add_dreamtriple_to_path(dreamtriple_root)

        self.device = str(usr_args.get("device", "cuda:0"))
        self.server_host = str(
            usr_args.get("dreamtriple_server_host", "")
            or usr_args.get("server_host", "")
        )
        self.server_port = int(
            usr_args.get(
                "dreamtriple_server_port",
                usr_args.get("server_port", 8000),
            )
        )
        self.use_server = bool(self.server_host)
        explicit_model_path = _normalize_server_model_path(usr_args.get("model_path"), dreamtriple_root)
        expected_model_path = explicit_model_path or _model_path_from_ckpt_args(usr_args, dreamtriple_root)
        self.model_path = expected_model_path or Path(DEFAULT_MODEL_PATH).expanduser().resolve()

        if self.use_server:
            from eval_utils.dreamtriple_server_client import DreamTriplePolicyClient

            self.policy = None
            self.client = DreamTriplePolicyClient(self.server_host, self.server_port)
            self.client.reset({})
            metadata = self.client.metadata
            if metadata.get("embodiment_tag") != "robotwin_crossview_joint":
                raise ValueError(f"DreamTriple server is not serving robotwin_crossview_joint: {metadata}")
            if metadata.get("baseline") != "triple_view_target_dreamzero":
                raise ValueError(f"DreamTriple server is not the triple-view target server: {metadata}")
            self.model_path = _server_model_path_from_metadata(metadata, dreamtriple_root)
            _validate_server_checkpoint(self.model_path, expected_model_path)
            print(f"[DreamTripleRoboTwinPolicy] server checkpoint: {self.model_path}")
            self.action_horizon = int(usr_args.get("action_horizon", metadata.get("num_action_per_block", 24)))
            self.action_block_size = int(metadata.get("num_action_per_block", self.action_horizon))
            self.num_frame_per_block = int(metadata.get("num_frame_per_block", 2))
            local_attn_size = int(metadata.get("local_attn_size", -1))
        else:
            from groot.vla.data.schema import EmbodimentTag
            from groot.vla.model.n1_5.sim_policy import GrootSimPolicy

            _init_dist(self.device)
            self.client = None
            if not self.model_path.exists():
                raise FileNotFoundError(f"DreamTriple checkpoint not found: {self.model_path}")
            if not Path(DEFAULT_TOKENIZER_PATH).exists():
                raise FileNotFoundError(f"DreamTriple tokenizer not found: {DEFAULT_TOKENIZER_PATH}")
            self.policy = GrootSimPolicy(
                embodiment_tag=EmbodimentTag.ROBOTWIN_CROSSVIEW_JOINT,
                model_path=str(self.model_path),
                device=self.device,
                tokenizer_path_override=DEFAULT_TOKENIZER_PATH,
            )
            self.policy.eval()
            action_head = self.policy.trained_model.action_head
            self.action_horizon = int(usr_args.get("action_horizon", getattr(action_head.model, "num_action_per_block", 24)))
            self.action_block_size = int(getattr(action_head.model, "num_action_per_block", self.action_horizon))
            self.num_frame_per_block = int(getattr(action_head, "num_frame_per_block", 2))
            local_attn_size = int(getattr(action_head.model, "local_attn_size", -1))

        if local_attn_size > 0:
            self.max_rollout_blocks = max(1, (local_attn_size - 1) // self.num_frame_per_block)
        else:
            self.max_rollout_blocks = int(usr_args.get("max_rollout_blocks", 4))
        self.action_steps = int(usr_args.get("action_steps", self.action_block_size))
        if self.action_steps != self.action_block_size:
            raise ValueError(
                "DreamTriple RoboTwin eval expects executing a full action block. "
                f"Set action_steps={self.action_block_size}; got {self.action_steps}."
            )
        self.action_type = str(usr_args.get("action_type", "qpos"))
        self.source_width = int(usr_args.get("source_width", 320))
        self.source_height = int(usr_args.get("source_height", 176))
        default_source_stride = max(1, self.action_block_size // (self.num_frame_per_block * 4))
        self.source_frame_stride = int(usr_args.get("source_frame_stride", 0)) or default_source_stride
        geometry_rollout_dir = str(usr_args.get("save_geometry_rollout_dir", "") or "")
        self.geometry_rollout_dir = (
            Path(geometry_rollout_dir).expanduser().resolve()
            if geometry_rollout_dir
            else None
        )
        if self.geometry_rollout_dir is not None:
            self.geometry_rollout_dir.mkdir(parents=True, exist_ok=True)
        self.prompt = ""
        self.obs_buffer: list[dict[str, np.ndarray]] = []
        self.is_first_call = True
        self.geometry_episode_index = -1
        self.geometry_call_index = 0
        self.eval_episode_metadata: dict[str, Any] = {}
        print(
            "[DreamTripleRoboTwinPolicy] "
            f"mode={'server' if self.use_server else 'local'}, "
            f"action_block_size={self.action_block_size}, action_steps={self.action_steps}, "
            f"num_frame_per_block={self.num_frame_per_block}, "
            f"max_rollout_blocks={self.max_rollout_blocks} via server cache, "
            f"source_frame_stride={self.source_frame_stride}, "
            f"source={self.source_width}x{self.source_height}, "
            f"geometry_rollout_dir={self.geometry_rollout_dir or 'disabled'}"
        )

    def set_language(self, instruction: str) -> None:
        self.prompt = str(instruction)

    def set_eval_episode_metadata(self, metadata: dict[str, Any]) -> None:
        self.eval_episode_metadata = dict(metadata)

    def reset(self) -> None:
        self.obs_buffer.clear()
        self.is_first_call = True
        self.prompt = ""
        if self.geometry_rollout_dir is not None:
            self.geometry_episode_index += 1
            self.geometry_call_index = 0
        if self.use_server:
            assert self.client is not None
            self.client.reset({})
        else:
            assert self.policy is not None
            action_head = self.policy.trained_model.action_head
            for name in ("current_start_frame", "skip_countdown"):
                if hasattr(action_head, name):
                    setattr(action_head, name, 0)
            for name in ("language", "clip_feas", "ys", "kv_cache1", "kv_cache_neg", "crossattn_cache", "crossattn_cache_neg"):
                if hasattr(action_head, name):
                    setattr(action_head, name, None)

    def update_obs(self, observation: dict[str, Any], step_index: int | None = None) -> None:
        cameras = observation.get("observation", {})
        missing = [
            key
            for key in ("head_camera", "left_camera", "right_camera")
            if key not in cameras or "rgb" not in cameras[key]
        ]
        if missing:
            raise KeyError(
                "DreamTriple RoboTwin policy requires three RGB views: "
                "head_camera, left_camera, right_camera. "
                f"Missing: {missing}."
            )
        state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        if state.shape != (14,):
            raise ValueError(f"Expected RoboTwin qpos state shape (14,), got {state.shape}")
        if step_index is None:
            step_index = int(self.obs_buffer[-1]["step_index"]) + 1 if self.obs_buffer else 0
        frame = {
            "step_index": int(step_index),
            "input_head": _resize_rgb(
                _as_rgb_uint8(cameras["head_camera"]["rgb"], "head_camera"),
                self.source_width,
                self.source_height,
            ),
            "input_left": _resize_rgb(
                _as_rgb_uint8(cameras["left_camera"]["rgb"], "left_camera"),
                self.source_width,
                self.source_height,
            ),
            "input_right": _resize_rgb(
                _as_rgb_uint8(cameras["right_camera"]["rgb"], "right_camera"),
                self.source_width,
                self.source_height,
            ),
            "state": state,
        }
        if self.geometry_rollout_dir is not None:
            frame["geometry"] = _extract_geometry_from_observation(cameras)
        if self.obs_buffer and int(self.obs_buffer[-1]["step_index"]) == int(step_index):
            self.obs_buffer[-1] = frame
        else:
            self.obs_buffer.append(frame)
        self._prune_obs_buffer()

    def _prune_obs_buffer(self) -> None:
        if not self.obs_buffer:
            return
        current_step = int(self.obs_buffer[-1]["step_index"])
        keep_after = current_step - self.action_block_size - self.source_frame_stride
        if keep_after <= 0:
            return
        self.obs_buffer = [
            frame for frame in self.obs_buffer
            if int(frame["step_index"]) >= keep_after
        ]

    def _frame_at_or_before(self, step_index: int) -> dict[str, np.ndarray]:
        for frame in reversed(self.obs_buffer):
            if int(frame["step_index"]) <= step_index:
                return frame
        return self.obs_buffer[0]

    def _source_frames(self) -> tuple[list[dict[str, np.ndarray]], list[int]]:
        if not self.obs_buffer:
            raise RuntimeError("DreamTriple obs_buffer is empty; call update_obs first.")
        current_step = int(self.obs_buffer[-1]["step_index"])
        if self.is_first_call or current_step < self.action_block_size:
            return [self.obs_buffer[-1]], [current_step], current_step, 0

        block_start = current_step - self.action_block_size
        block_idx = current_step // self.action_block_size
        frame_steps = list(range(block_start, current_step + 1, self.source_frame_stride))
        if frame_steps[-1] != current_step:
            frame_steps.append(current_step)
        return [self._frame_at_or_before(step) for step in frame_steps], frame_steps, block_start, block_idx

    def _record_geometry_rollout(
        self,
        frames: list[dict[str, Any]],
        frame_steps: list[int],
        block_start: int,
        block_idx: int,
    ) -> None:
        if self.geometry_rollout_dir is None:
            return
        path = (
            self.geometry_rollout_dir
            / f"episode_{self.geometry_episode_index:04d}_call_{self.geometry_call_index:06d}_geometry.npz"
        )
        _save_geometry_rollout_npz(
            path=path,
            frames=frames,
            frame_steps=frame_steps,
            metadata=self.eval_episode_metadata,
            episode_index=self.geometry_episode_index,
            call_index=self.geometry_call_index,
            block_start=block_start,
            block_idx=block_idx,
            prompt=self.prompt,
        )
        self.geometry_call_index += 1

    def _build_batch_obs(self) -> dict[str, Any]:
        frames, frame_steps, block_start, block_idx = self._source_frames()
        if self.is_first_call or len(frame_steps) > 1:
            print(
                "[DreamTripleRoboTwinPolicy] "
                f"step={frame_steps[-1]}, source_block=[{block_start},{frame_steps[-1]}], "
                f"block={block_idx}, source_frames={frame_steps}"
            )
        self._record_geometry_rollout(frames, frame_steps, block_start, block_idx)
        source = {
            key: np.stack([frame[key] for frame in frames], axis=0)
            for key in ("input_head", "input_left", "input_right")
        }
        target_front = np.zeros_like(source["input_head"])
        state = frames[-1]["state"]
        return {
            "video.input_head": source["input_head"],
            "video.input_left": source["input_left"],
            "video.input_right": source["input_right"],
            "video.target_front": target_front,
            "state.joint_action": state[np.newaxis].astype(np.float32),
            "annotation.task": self.prompt,
        }

    @torch.no_grad()
    def get_action(self) -> np.ndarray:
        obs = self._build_batch_obs()
        if self.use_server:
            assert self.client is not None
            response = self.client.infer(obs)
            act_dict = response["act"]
        else:
            assert self.policy is not None
            result_batch, _video_pred = self.policy.lazy_joint_forward_causal(Batch(obs=obs))
            act_dict = result_batch.act
        self.is_first_call = False
        if "action.joint_action" not in act_dict:
            raise KeyError(f"Missing action.joint_action in DreamTriple output: {act_dict.keys()}")
        actions = _action_chunk_to_numpy(act_dict["action.joint_action"], dim=14)
        actions = actions[: self.action_steps]
        actions[:, 6] = np.clip(actions[:, 6], 0.0, 1.0)
        actions[:, 13] = np.clip(actions[:, 13], 0.0, 1.0)
        return actions


def get_model(usr_args):
    return DreamTripleRoboTwinPolicy(usr_args)


def eval(TASK_ENV, model, observation):
    if not model.prompt:
        model.set_language(TASK_ENV.get_instruction())

    model.update_obs(observation, step_index=TASK_ENV.take_action_cnt)
    actions = model.get_action()

    for action in actions:
        if TASK_ENV.take_action_cnt >= TASK_ENV.step_lim or TASK_ENV.eval_success:
            break
        TASK_ENV.take_action(action, action_type=model.action_type)
        observation = TASK_ENV.get_obs()
        model.update_obs(observation, step_index=TASK_ENV.take_action_cnt)


def reset_model(model):
    model.reset()
