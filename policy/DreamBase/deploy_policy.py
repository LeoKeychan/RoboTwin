from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
import torch
import torch.distributed as dist
from tianshou.data import Batch

DEFAULT_DREAMBASE_ROOT = "/meta_eon_cfs/home/lqc/dreambase"
DEFAULT_MODEL_PATH = "/meta_eon_cfs/home/lqc/dreambase/checkpoints/robotwin_threeview_baseline_16train_full/checkpoint-4000"
DEFAULT_TOKENIZER_PATH = "/meta_eon_cfs/home/lqc/dreambase/checkpoints/umt5-xxl"


def _add_dreambase_to_path(dreambase_root: str) -> None:
    root = Path(dreambase_root).expanduser().resolve()
    if not (root / "groot").is_dir():
        raise FileNotFoundError(f"DreamBase/DreamZero root has no groot/: {root}")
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


def _bool_arg(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        value = value.strip().lower()
        if value in {"1", "true", "yes", "on"}:
            return True
        if value in {"0", "false", "no", "off", ""}:
            return False
    return bool(value)


def _normalize_server_model_path(model_path: Any, dreambase_root: str) -> Path | None:
    if model_path is None or str(model_path).strip() == "":
        return None
    path = Path(str(model_path)).expanduser()
    if not path.is_absolute():
        path = Path(dreambase_root).expanduser() / path
    return path.resolve()


def _server_model_path_from_metadata(metadata: dict[str, Any], dreambase_root: str) -> Path:
    server_model_path = _normalize_server_model_path(metadata.get("model_path"), dreambase_root)
    if server_model_path is None:
        raise ValueError(
            "DreamBase server metadata does not include model_path; cannot report checkpoint. "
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


def _model_path_from_ckpt_args(usr_args: dict[str, Any], dreambase_root: str) -> Path | None:
    ckpt_setting = str(usr_args.get("ckpt_setting") or "").strip()
    checkpoint_dir = _checkpoint_dir_name(usr_args.get("checkpoint_num"))
    if not ckpt_setting or ckpt_setting == "server" or checkpoint_dir is None:
        return None
    return (Path(dreambase_root).expanduser() / "checkpoints" / ckpt_setting / checkpoint_dir).resolve()


def _validate_server_checkpoint(server_model_path: Path, expected_model_path: Path | None) -> None:
    if expected_model_path is None:
        return
    expected_checkpoint_dir = expected_model_path.name
    if server_model_path.name != expected_checkpoint_dir:
        raise ValueError(
            "DreamBase server checkpoint number mismatch. "
            f"Eval expects {expected_checkpoint_dir}, but server is serving {server_model_path.name} "
            f"from {server_model_path}. Restart serve_dreambase_policy.py with the matching "
            "--model-path, or fix eval.sh checkpoint_num."
        )


def _set_action_head_persistent_source_cache(action_head: Any, enabled: bool) -> None:
    enabled = bool(enabled)
    if hasattr(action_head, "persistent_source_cache"):
        action_head.persistent_source_cache = enabled
    if hasattr(action_head, "config"):
        setattr(action_head.config, "persistent_source_cache", enabled)


class DreamBaseRoboTwinPolicy:
    """RoboTwin policy for the DreamBase three-view baseline.

    Unlike DreamView, this baseline follows the original DreamZero inference
    path: observed head/left/right views are concatenated by the checkpoint transform, and
    no separate target-view placeholder/source-prefix conditioning is used.
    """

    def __init__(self, usr_args: dict[str, Any]):
        dreambase_root = usr_args.get("dreambase_root", DEFAULT_DREAMBASE_ROOT)
        _add_dreambase_to_path(dreambase_root)

        self.device = str(usr_args.get("device", "cuda:0"))
        self.server_host = str(usr_args.get("dreambase_server_host", "") or usr_args.get("server_host", ""))
        self.server_port = int(usr_args.get("dreambase_server_port", usr_args.get("server_port", 8000)))
        self.use_server = bool(self.server_host)
        explicit_model_path = _normalize_server_model_path(usr_args.get("model_path"), dreambase_root)
        expected_model_path = explicit_model_path or _model_path_from_ckpt_args(usr_args, dreambase_root)
        self.model_path = expected_model_path or Path(DEFAULT_MODEL_PATH).expanduser().resolve()
        requested_persistent_source_cache = _bool_arg(
            usr_args.get(
                "dreambase_persistent_source_cache",
                usr_args.get("persistent_source_cache", False),
            )
        )

        if self.use_server:
            from eval_utils.dreambase_server_client import DreamBasePolicyClient

            self.policy = None
            self.client = DreamBasePolicyClient(self.server_host, self.server_port)
            self.client.reset({})
            metadata = self.client.metadata
            if metadata.get("embodiment_tag") != "robotwin_crossview_joint":
                raise ValueError(f"DreamBase server is not serving robotwin_crossview_joint: {metadata}")
            if metadata.get("baseline") != "threeview_original_dreamzero":
                raise ValueError(f"DreamBase server is not the three-view baseline server: {metadata}")
            self.model_path = _server_model_path_from_metadata(metadata, dreambase_root)
            _validate_server_checkpoint(self.model_path, expected_model_path)
            print(f"[DreamBaseRoboTwinPolicy] server checkpoint: {self.model_path}")
            self.action_horizon = int(usr_args.get("action_horizon", metadata.get("num_action_per_block", 24)))
            self.action_block_size = int(metadata.get("num_action_per_block", self.action_horizon))
            self.num_frame_per_block = int(metadata.get("num_frame_per_block", 2))
            local_attn_size = int(metadata.get("local_attn_size", -1))
            self.persistent_source_cache = bool(metadata.get("persistent_source_cache", False))
            if requested_persistent_source_cache and not self.persistent_source_cache:
                raise ValueError(
                    "DreamBase persistent_source_cache was requested, but the server metadata "
                    "does not enable it. Restart serve_dreambase_policy.py with --persistent-source-cache."
                )
        else:
            from groot.vla.data.schema import EmbodimentTag
            from groot.vla.model.n1_5.sim_policy import GrootSimPolicy

            _init_dist(self.device)
            self.client = None
            if not self.model_path.exists():
                raise FileNotFoundError(f"DreamBase checkpoint not found: {self.model_path}")
            if not Path(DEFAULT_TOKENIZER_PATH).exists():
                raise FileNotFoundError(f"DreamBase tokenizer not found: {DEFAULT_TOKENIZER_PATH}")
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
            self.persistent_source_cache = requested_persistent_source_cache
            _set_action_head_persistent_source_cache(action_head, self.persistent_source_cache)

        if local_attn_size > 0:
            self.max_rollout_blocks = max(1, (local_attn_size - 1) // self.num_frame_per_block)
        else:
            self.max_rollout_blocks = int(usr_args.get("max_rollout_blocks", 4))
        self.action_steps = int(usr_args.get("action_steps", self.action_block_size))
        if self.action_steps != self.action_block_size:
            raise ValueError(
                "DreamBase RoboTwin baseline eval expects executing a full action block. "
                f"Set action_steps={self.action_block_size}; got {self.action_steps}."
            )
        self.action_type = str(usr_args.get("action_type", "qpos"))
        self.source_width = int(usr_args.get("source_width", 320))
        self.source_height = int(usr_args.get("source_height", 176))
        default_source_stride = max(1, self.action_block_size // (self.num_frame_per_block * 4))
        self.source_frame_stride = int(usr_args.get("source_frame_stride", 0)) or default_source_stride
        self.prompt = ""
        self.obs_buffer: list[dict[str, np.ndarray]] = []
        self.is_first_call = True
        print(
            "[DreamBaseRoboTwinPolicy] "
            f"mode={'server' if self.use_server else 'local'}, "
            f"action_block_size={self.action_block_size}, action_steps={self.action_steps}, "
            f"num_frame_per_block={self.num_frame_per_block}, "
            f"max_rollout_blocks={self.max_rollout_blocks} via server cache, "
            f"persistent_source_cache={self.persistent_source_cache}, "
            f"source_frame_stride={self.source_frame_stride}, "
            f"source={self.source_width}x{self.source_height}"
        )

    def set_language(self, instruction: str) -> None:
        self.prompt = str(instruction)

    def reset(self) -> None:
        self.obs_buffer.clear()
        self.is_first_call = True
        self.prompt = ""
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
                "DreamBase RoboTwin policy requires three RGB views: "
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
            raise RuntimeError("DreamBase obs_buffer is empty; call update_obs first.")
        current_step = int(self.obs_buffer[-1]["step_index"])
        if self.is_first_call or current_step < self.action_block_size:
            return [self.obs_buffer[-1]], [current_step], current_step, 0

        block_start = current_step - self.action_block_size
        block_idx = current_step // self.action_block_size
        frame_steps = list(range(block_start, current_step + 1, self.source_frame_stride))
        if frame_steps[-1] != current_step:
            frame_steps.append(current_step)
        return [self._frame_at_or_before(step) for step in frame_steps], frame_steps, block_start, block_idx

    def _build_batch_obs(self) -> dict[str, Any]:
        frames, frame_steps, block_start, block_idx = self._source_frames()
        if self.is_first_call or len(frame_steps) > 1:
            print(
                "[DreamBaseRoboTwinPolicy] "
                f"step={frame_steps[-1]}, source_block=[{block_start},{frame_steps[-1]}], "
                f"block={block_idx}, source_frames={frame_steps}"
            )
        source = {
            key: np.stack([frame[key] for frame in frames], axis=0)
            for key in ("input_head", "input_left", "input_right")
        }
        state = frames[-1]["state"]
        return {
            "video.input_head": source["input_head"],
            "video.input_left": source["input_left"],
            "video.input_right": source["input_right"],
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
            raise KeyError(f"Missing action.joint_action in DreamBase output: {act_dict.keys()}")
        actions = _action_chunk_to_numpy(act_dict["action.joint_action"], dim=14)
        actions = actions[: self.action_steps]
        actions[:, 6] = np.clip(actions[:, 6], 0.0, 1.0)
        actions[:, 13] = np.clip(actions[:, 13], 0.0, 1.0)
        return actions


def get_model(usr_args):
    return DreamBaseRoboTwinPolicy(usr_args)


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
