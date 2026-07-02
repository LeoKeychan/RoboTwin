from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import cv2
import torch
import torch.distributed as dist
from tianshou.data import Batch

DEFAULT_DREAMVIEW_ROOT = "/meta_eon_cfs/home/lqc/dreamview"
DEFAULT_MODEL_PATH = "/meta_eon_cfs/home/lqc/dreamview/checkpoints/robotwin_crossview_merged/checkpoint-5000"
DEFAULT_TOKENIZER_PATH = "/meta_eon_cfs/home/lqc/dreamview/checkpoints/umt5-xxl"


def _add_dreamview_to_path(dreamview_root: str) -> None:
    root = Path(dreamview_root).expanduser().resolve()
    if not (root / "groot").is_dir():
        raise FileNotFoundError(f"DreamView/DreamZero root has no groot/: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _init_dist(device: str) -> None:
    if device.startswith("cuda:"):
        torch.cuda.set_device(int(device.split(":", 1)[1]))
    if dist.is_initialized():
        return
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29521")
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


def _normalize_server_model_path(model_path: Any, dreamview_root: str) -> Path | None:
    if model_path is None or str(model_path).strip() == "":
        return None
    path = Path(str(model_path)).expanduser()
    if not path.is_absolute():
        path = Path(dreamview_root).expanduser() / path
    return path.resolve()


def _server_model_path_from_metadata(metadata: dict[str, Any], dreamview_root: str) -> Path:
    server_model_path = _normalize_server_model_path(metadata.get("model_path"), dreamview_root)
    if server_model_path is None:
        raise ValueError(
            "DreamView server metadata does not include model_path; cannot report checkpoint. "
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


def _model_path_from_ckpt_args(usr_args: dict[str, Any], dreamview_root: str) -> Path | None:
    ckpt_setting = str(usr_args.get("ckpt_setting") or "").strip()
    checkpoint_dir = _checkpoint_dir_name(usr_args.get("checkpoint_num"))
    if not ckpt_setting or ckpt_setting == "server" or checkpoint_dir is None:
        return None
    return (Path(dreamview_root).expanduser() / "checkpoints" / ckpt_setting / checkpoint_dir).resolve()


def _validate_server_checkpoint(server_model_path: Path, expected_model_path: Path | None) -> None:
    if expected_model_path is None:
        return
    expected_checkpoint_dir = expected_model_path.name
    if server_model_path.name != expected_checkpoint_dir:
        raise ValueError(
            "DreamView server checkpoint number mismatch. "
            f"Eval expects {expected_checkpoint_dir}, but server is serving {server_model_path.name} "
            f"from {server_model_path}. Restart serve_dreamview_policy.py with the matching "
            "--model-path, or fix eval.sh checkpoint_num."
        )


class DreamZeroRoboTwinPolicy:
    def __init__(self, usr_args: dict[str, Any]):
        dreamview_root = usr_args.get("dreamview_root", DEFAULT_DREAMVIEW_ROOT)
        _add_dreamview_to_path(dreamview_root)

        self.device = str(usr_args.get("device", "cuda:0"))
        self.server_host = str(usr_args.get("dreamview_server_host", "") or usr_args.get("server_host", ""))
        self.server_port = int(usr_args.get("dreamview_server_port", usr_args.get("server_port", 8000)))
        self.use_server = bool(self.server_host)

        explicit_model_path = _normalize_server_model_path(usr_args.get("model_path"), dreamview_root)
        expected_model_path = explicit_model_path or _model_path_from_ckpt_args(usr_args, dreamview_root)
        self.model_path = expected_model_path or Path(DEFAULT_MODEL_PATH).expanduser().resolve()

        if self.use_server:
            from eval_utils.dreamview_server_client import DreamViewPolicyClient

            self.policy = None
            self.client = DreamViewPolicyClient(self.server_host, self.server_port)
            self.client.reset({})
            metadata = self.client.metadata
            if metadata.get("embodiment_tag") != "robotwin_crossview_joint":
                raise ValueError(
                    "DreamView server is not serving robotwin_crossview_joint: "
                    f"{metadata}"
                )
            self.model_path = _server_model_path_from_metadata(metadata, dreamview_root)
            _validate_server_checkpoint(self.model_path, expected_model_path)
            print(f"[DreamZeroRoboTwinPolicy] server checkpoint: {self.model_path}")
            self.action_horizon = int(usr_args.get("action_horizon", metadata.get("num_action_per_block", 24)))
            self.num_frame_per_block = int(metadata.get("num_frame_per_block", 1))
            self.action_block_size = int(metadata.get("num_action_per_block", self.action_horizon))
            local_attn_size = int(metadata.get("local_attn_size", -1))
        else:
            from groot.vla.data.schema import EmbodimentTag
            from groot.vla.model.n1_5.sim_policy import GrootSimPolicy

            _init_dist(self.device)
            self.client = None
            if not self.model_path.exists():
                raise FileNotFoundError(f"DreamZero checkpoint not found: {self.model_path}")
            if not Path(DEFAULT_TOKENIZER_PATH).exists():
                raise FileNotFoundError(f"DreamZero tokenizer not found: {DEFAULT_TOKENIZER_PATH}")
            self.policy = GrootSimPolicy(
                embodiment_tag=EmbodimentTag.ROBOTWIN_CROSSVIEW_JOINT,
                model_path=str(self.model_path),
                device=self.device,
                tokenizer_path_override=DEFAULT_TOKENIZER_PATH,
            )
            self.policy.eval()
            action_head = self.policy.trained_model.action_head
            self.action_horizon = int(usr_args.get("action_horizon", getattr(action_head, "action_horizon", 24)))
            model = action_head.model
            self.num_frame_per_block = int(getattr(action_head, "num_frame_per_block", 1))
            self.action_block_size = int(getattr(model, "num_action_per_block", self.action_horizon))
            local_attn_size = int(getattr(model, "local_attn_size", -1))

        if local_attn_size > 0:
            self.max_rollout_blocks = max(1, (local_attn_size - 1) // self.num_frame_per_block)
        else:
            self.max_rollout_blocks = int(usr_args.get("max_rollout_blocks", 4))
        default_source_stride = max(1, self.action_block_size // (self.num_frame_per_block * 4))
        self.source_frame_stride = int(usr_args.get("source_frame_stride", 0)) or default_source_stride
        self.action_steps = int(usr_args.get("action_steps", self.action_block_size))
        if self.action_steps != self.action_block_size:
            raise ValueError(
                "DreamZero chunk-causal RoboTwin eval expects executing a full causal action block. "
                f"Set action_steps={self.action_block_size}; got {self.action_steps}."
            )
        self.chunk_frames_override = int(usr_args.get("chunk_frames", 0))
        self.action_type = str(usr_args.get("action_type", "qpos"))
        self.source_width = int(usr_args.get("source_width", 320))
        self.source_height = int(usr_args.get("source_height", 176))
        self.target_width = int(usr_args.get("target_width", 640))
        self.target_height = int(usr_args.get("target_height", 352))
        self.source_incremental = bool(usr_args.get("source_incremental", True))
        if self.use_server and self.source_incremental and not bool(metadata.get("source_incremental_kv_cache", False)):
            raise ValueError(
                "Connected DreamView server does not advertise source_incremental_kv_cache. "
                "Restart the server from the updated dreamview code, or pass source_incremental=False "
                "to use the legacy full-source-window inference path."
            )
        if self.use_server and self.source_incremental and not bool(metadata.get("source_rgb_window_conditioning", False)):
            raise ValueError(
                "Connected DreamView server does not advertise source_rgb_window_conditioning. "
                "Restart the server from the updated dreamview code so sliding source latents and "
                "Wan image conditioning use the same local window."
            )
        self.prompt = ""
        self.obs_buffer: list[dict[str, np.ndarray]] = []
        self.is_first_call = True
        self.last_source_step_sent: int | None = None
        print(
            "[DreamZeroRoboTwinPolicy] "
            f"mode={'server' if self.use_server else 'local'}, "
            f"action_block_size={self.action_block_size}, action_steps={self.action_steps}, "
            f"num_frame_per_block={self.num_frame_per_block}, "
            f"max_rollout_blocks={self.max_rollout_blocks}, "
            f"source_frame_stride={self.source_frame_stride}, "
            f"source_incremental={self.source_incremental}"
        )

    @property
    def chunk_frames(self) -> int:
        if self.chunk_frames_override > 0:
            return self.chunk_frames_override
        return 1 + (self.max_rollout_blocks - 1) * self.num_frame_per_block * 4

    def set_language(self, instruction: str) -> None:
        self.prompt = str(instruction)

    def reset(self) -> None:
        self.obs_buffer.clear()
        self.is_first_call = True
        self.last_source_step_sent = None
        self.prompt = ""
        if self.use_server:
            assert self.client is not None
            self.client.reset({})
        else:
            assert self.policy is not None
            action_head = self.policy.trained_model.action_head
            if hasattr(action_head, "reset_source_conditioned_cache"):
                action_head.reset_source_conditioned_cache()
                return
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
            for key in ("head_camera", "front_camera", "left_camera", "right_camera")
            if key not in cameras or "rgb" not in cameras[key]
        ]
        if missing:
            raise KeyError(
                "DreamZero RoboTwin policy requires four RGB views: "
                "head_camera, front_camera, left_camera, right_camera. "
                f"Missing: {missing}. Check embodiment static_camera_list and task data_type.rgb."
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
            "input_front": _resize_rgb(
                _as_rgb_uint8(cameras["front_camera"]["rgb"], "front_camera"),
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
        keep_after = current_step - self.action_block_size * self.max_rollout_blocks - self.source_frame_stride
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

    def _source_window(self) -> tuple[dict[str, np.ndarray], np.ndarray, list[int], int, int, bool]:
        if not self.obs_buffer:
            raise RuntimeError("DreamZero obs_buffer is empty; call update_obs first.")
        current_step = int(self.obs_buffer[-1]["step_index"])
        source_reset = False
        if self.source_incremental:
            source_reset = self.last_source_step_sent is None
            if source_reset:
                frame_steps = [current_step]
                window_start = current_step
                block_idx = 0
            else:
                start_step = int(self.last_source_step_sent) + self.source_frame_stride
                frame_steps = list(range(start_step, current_step + 1, self.source_frame_stride))
                if not frame_steps or frame_steps[-1] != current_step:
                    frame_steps.append(current_step)
                window_start = frame_steps[0]
                block_idx = max(1, (current_step - int(self.last_source_step_sent)) // self.action_block_size)
            self.last_source_step_sent = frame_steps[-1]
        else:
            window_start = max(0, current_step - self.action_block_size * (self.max_rollout_blocks - 1))
            block_idx = (current_step - window_start) // self.action_block_size
            if block_idx >= self.max_rollout_blocks:
                raise RuntimeError(
                    f"Internal source window error: block_idx={block_idx}, "
                    f"max_rollout_blocks={self.max_rollout_blocks}, current_step={current_step}, "
                    f"window_start={window_start}."
                )
            frame_steps = list(range(window_start, current_step + 1, self.source_frame_stride))
            if frame_steps[-1] != current_step:
                frame_steps.append(current_step)
        frames = [self._frame_at_or_before(step) for step in frame_steps]
        source = {
            key: np.stack([frame[key] for frame in frames], axis=0)
            for key in ("input_head", "input_front", "input_left", "input_right")
        }
        return source, frames[-1]["state"], frame_steps, window_start, block_idx, source_reset

    def _build_batch_obs(self) -> dict[str, Any]:
        source, state, frame_steps, window_start, block_idx, source_reset = self._source_window()
        print(
            "[DreamZeroRoboTwinPolicy] "
            f"step={frame_steps[-1]}, source_window=[{frame_steps[0]},{frame_steps[-1]}], "
            f"block={block_idx}, source_frames={frame_steps}, "
            f"source_reset={source_reset}"
        )
        obs = {
            "video.input_head": source["input_head"],
            "video.input_front": source["input_front"],
            "video.input_left": source["input_left"],
            "video.input_right": source["input_right"],
            "video.target_front": np.zeros(
                (source["input_head"].shape[0], self.target_height, self.target_width, 3),
                dtype=np.uint8,
            ),
            "state.joint_action": state[np.newaxis].astype(np.float32),
            "action.joint_action": np.zeros((self.action_horizon, 14), dtype=np.float32),
            "annotation.task": self.prompt,
        }
        if self.source_incremental:
            obs["_source_incremental"] = True
            obs["_source_reset"] = bool(source_reset)
        return obs

    @torch.no_grad()
    def get_action(self) -> np.ndarray:
        obs = self._build_batch_obs()
        if self.use_server:
            assert self.client is not None
            response = self.client.infer(obs)
            act_dict = response["act"]
        else:
            assert self.policy is not None
            batch = Batch(obs=obs)
            result_batch, _video_pred = self.policy.lazy_joint_forward_causal(batch, video_only=False)
            act_dict = result_batch.act
        self.is_first_call = False
        if "action.joint_action" not in act_dict:
            raise KeyError(f"Missing action.joint_action in DreamZero output: {act_dict.keys()}")
        actions = _action_chunk_to_numpy(act_dict["action.joint_action"], dim=14)
        actions = actions[: self.action_steps]
        actions[:, 6] = np.clip(actions[:, 6], 0.0, 1.0)
        actions[:, 13] = np.clip(actions[:, 13], 0.0, 1.0)
        return actions


def get_model(usr_args):
    return DreamZeroRoboTwinPolicy(usr_args)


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
