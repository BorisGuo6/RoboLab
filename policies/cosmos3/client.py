# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import time

import numpy as np
import torch
import torch.nn.functional as F
import websockets.sync.client

from openpi_client import image_tools, msgpack_numpy

from robolab.eval.base_client import InferenceClient

logger = logging.getLogger(__name__)

CONNECT_TIMEOUT_SECS = 300
RECV_TIMEOUT_SECS = 600
MAX_CONNECT_RETRIES = 6
MAX_INFER_RETRIES = 5
RETRY_BACKOFF_BASE_SECS = 2


class _RobustOpenPIWebsocketClient:
    """OpenPI websocket client with longer timeouts for remote Cosmos3 inference."""

    def __init__(self, host: str, port: int | None = None, api_key: str | None = None) -> None:
        if host.startswith("ws"):
            self._uri = host
        else:
            self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"

        self._packer = msgpack_numpy.Packer()
        self._api_key = api_key
        self._ws = None
        self._server_metadata = {}
        self._connect_with_retries()

    def get_server_metadata(self) -> dict:
        return self._server_metadata

    def reset(self) -> None:
        return None

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None

    def _connect_once(self):
        headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
        kwargs = {
            "compression": None,
            "max_size": None,
            "additional_headers": headers,
            "open_timeout": CONNECT_TIMEOUT_SECS,
            "ping_interval": None,
            "ping_timeout": None,
        }
        try:
            return websockets.sync.client.connect(self._uri, **kwargs)
        except TypeError:
            # Older websocket builds bundled with some Isaac stacks may not
            # support keepalive kwargs on the sync client.
            kwargs.pop("ping_interval", None)
            kwargs.pop("ping_timeout", None)
            return websockets.sync.client.connect(self._uri, **kwargs)

    def _recv(self, *, timeout: float = RECV_TIMEOUT_SECS):
        try:
            return self._ws.recv(timeout=timeout)
        except TypeError:
            return self._ws.recv()

    def _connect_with_retries(self) -> None:
        last_exc = None
        for attempt in range(1, MAX_CONNECT_RETRIES + 1):
            try:
                self.close()
                self._ws = self._connect_once()
                metadata = self._recv(timeout=CONNECT_TIMEOUT_SECS)
                self._server_metadata = msgpack_numpy.unpackb(metadata)
                return
            except Exception as exc:
                last_exc = exc
                self.close()
                if attempt == MAX_CONNECT_RETRIES:
                    break
                wait = min(30, RETRY_BACKOFF_BASE_SECS * attempt)
                logger.warning(
                    "Cosmos3 websocket connect attempt %d/%d failed (%s); retrying in %.1fs",
                    attempt,
                    MAX_CONNECT_RETRIES,
                    exc,
                    wait,
                )
                time.sleep(wait)
        raise ConnectionError(
            f"Failed to connect to Cosmos3 websocket server at {self._uri} "
            f"after {MAX_CONNECT_RETRIES} attempts. Last error: {last_exc}"
        ) from last_exc

    def infer(self, obs: dict) -> dict:
        data = self._packer.pack(obs)
        last_exc = None
        for attempt in range(1, MAX_INFER_RETRIES + 1):
            try:
                if self._ws is None:
                    self._connect_with_retries()
                self._ws.send(data)
                response = self._recv()
                if isinstance(response, str):
                    raise RuntimeError(f"Error in Cosmos3 inference server:\n{response}")
                return msgpack_numpy.unpackb(response)
            except Exception as exc:
                last_exc = exc
                self.close()
                if attempt == MAX_INFER_RETRIES:
                    break
                wait = min(30, RETRY_BACKOFF_BASE_SECS * attempt)
                logger.warning(
                    "Cosmos3 websocket infer attempt %d/%d failed (%s); reconnecting in %.1fs",
                    attempt,
                    MAX_INFER_RETRIES,
                    exc,
                    wait,
                )
                time.sleep(wait)
                self._connect_with_retries()
        raise ConnectionError(
            f"Cosmos3 websocket infer failed after {MAX_INFER_RETRIES} attempts. "
            f"Last error: {last_exc}"
        ) from last_exc


class Cosmos3Client(InferenceClient):
    """ """

    IMAGE_W = 640
    IMAGE_H = 360
    OPEN_LOOP_HORIZON = 32

    def __init__(self, remote_host: str = "localhost", remote_port: int = 8000):
        """ """
        super().__init__()
        self._remote_host = remote_host
        self._remote_port = remote_port

        self._image_w = self.IMAGE_W
        self._image_h = self.IMAGE_H

        self.open_loop_horizon = self.OPEN_LOOP_HORIZON

        display = f"{self._remote_host}:{self._remote_port}"
        print(f"[{self.__class__.__name__}] Awaiting for server on {display} to be ready...")
        self.client = self._connect()
        print(f"[{self.__class__.__name__}] Connected to {display}.")

    def _connect(self) -> _RobustOpenPIWebsocketClient:
        """ """
        return _RobustOpenPIWebsocketClient(self._remote_host, self._remote_port)

    def _infer_with_retry(self, request: dict, max_retries: int = 3) -> dict:
        """ """
        import websockets.exceptions

        for attempt in range(max_retries):
            try:
                return self.client.infer(request)
            except (
                websockets.exceptions.ConnectionClosedError,
                websockets.exceptions.ConnectionClosedOK,
                OSError,
            ) as e:
                if attempt + 1 >= max_retries:
                    raise
                logger.warning(
                    "[%s] Connection lost (%s), reconnecting (attempt %d/%d)...",
                    self.__class__.__name__,
                    e,
                    attempt + 1,
                    max_retries,
                )
                self.client = self._connect()
                # Flush chunk cache so all envs re-request on next step.
                self._chunks.clear()
                self._counters.clear()

    def _extract_observation(self, raw_obs: dict, *, env_id: int = 0) -> dict:
        """ """
        left_image = raw_obs["image_obs"]["over_shoulder_left_camera"][env_id].cpu().numpy()
        left_image = image_tools.resize_with_pad(left_image, self._image_h, self._image_w)
        right_image = raw_obs["image_obs"]["over_shoulder_right_camera"][env_id].cpu().numpy()
        right_image = image_tools.resize_with_pad(right_image, self._image_h, self._image_w)
        wrist_image = raw_obs["image_obs"]["wrist_cam"][env_id].cpu().numpy()
        wrist_image = image_tools.resize_with_pad(wrist_image, self._image_h, self._image_w)

        joint_position = raw_obs["proprio_obs"]["arm_joint_pos"][env_id].cpu().numpy()
        gripper_position = raw_obs["proprio_obs"]["gripper_pos"][env_id].cpu().numpy()

        return {
            "left_image": left_image,
            "right_image": right_image,
            "wrist_image": wrist_image,
            "joint_position": joint_position,
            "gripper_position": gripper_position,
        }

    def _pack_request(self, extracted_obs: dict, instruction: str) -> dict:
        """ """
        # Compose wrist, left, and right views into a single frame.
        wrist = extracted_obs["wrist_image"]
        size = (self._image_h // 2, self._image_w // 2)
        left = torch.from_numpy(extracted_obs["left_image"]).permute(2, 0, 1).unsqueeze(0).float()
        left = F.interpolate(left, size=size, mode="bilinear")
        left = left.squeeze(0).permute(1, 2, 0).numpy().astype(wrist.dtype)
        right = torch.from_numpy(extracted_obs["right_image"]).permute(2, 0, 1).unsqueeze(0).float()
        right = F.interpolate(right, size=size, mode="bilinear")
        right = right.squeeze(0).permute(1, 2, 0).numpy().astype(wrist.dtype)
        image = np.concatenate((wrist, np.concatenate((left, right), axis=1)))

        return {
            "observation/image": image,
            "observation/joint_position": extracted_obs["joint_position"],
            "observation/gripper_position": extracted_obs["gripper_position"],
            "prompt": instruction,
        }

    def _query_server(self, request: dict) -> dict:
        """ """
        return self._infer_with_retry(request)

    def _unpack_response(self, response: dict) -> np.ndarray:
        """ """
        return np.asarray(response["action"])

    def _postprocess_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """ """
        chunk = chunk.copy()
        chunk[..., -1] = (chunk[..., -1] > 0.5).astype(chunk.dtype)
        return chunk

    def _build_visualization(self, extracted_obs: dict) -> np.ndarray:
        """ """
        left = extracted_obs["left_image"]
        wrist = extracted_obs["wrist_image"]
        right = extracted_obs["right_image"]
        return np.concatenate((left, wrist, right), axis=1)
