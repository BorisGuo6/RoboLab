#!/usr/bin/env python3
"""Run a simple pose oracle inside RoboLab/Isaac.

This is not a learned policy. It creates the real RoboLab task environment,
lets physics run for a few steps, writes target object poses into the target
container, then continues stepping until the task's native termination manager
records success or timeout.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import traceback
from pathlib import Path

import cv2  # noqa: F401 -- keep before isaaclab imports
import torch
from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Evaluate RoboLab tasks with a pose oracle.")
parser.add_argument("--task", nargs="+", required=True)
parser.add_argument("--output-folder-name", default=None)
parser.add_argument("--num-envs", type=int, default=1)
parser.add_argument("--warmup-steps", type=int, default=5)
parser.add_argument("--settle-steps", type=int, default=120)
parser.add_argument("--between-sequential-steps", type=int, default=8)
parser.add_argument("--max-fail-steps", type=int, default=None)
parser.add_argument("--instruction-type", default="default")
parser.add_argument("--enable-subtask", action="store_true")
parser.add_argument("--debug-oracle", action="store_true")
parser.add_argument("--video-mode", choices=["all", "viewport", "sensor", "none"], default="none")
AppLauncher.add_app_launcher_args(parser)

args_cli, _ = parser.parse_known_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab.utils.math import quat_apply  # noqa: E402


def _zero_action(env) -> torch.Tensor:
    action_dim = getattr(getattr(env, "action_manager", None), "total_action_dim", None) or env.action_space.shape[-1]
    return torch.zeros(env.num_envs, action_dim, device=env.device)


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _selected_objects(params: dict, key: str = "object") -> list[str]:
    objects = _as_list(params.get(key))
    logical = params.get("logical", "all")
    if logical == "any":
        return objects[:1]
    if logical == "choose":
        return objects[: int(params.get("K", 1))]
    return objects


def _bbox_bounds(env, body_name: str, env_id: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from robolab.core.world.world_state import get_world

    corners, centroid = get_world(env).get_bbox(body_name, env_id=env_id)
    corners_t = torch.tensor([[float(c[0]), float(c[1]), float(c[2])] for c in corners], device=env.device)
    centroid_t = torch.tensor([float(centroid[0]), float(centroid[1]), float(centroid[2])], device=env.device)
    return corners_t.min(dim=0).values, corners_t.max(dim=0).values, centroid_t


def _object_half_height(env, obj_name: str, env_id: int = 0) -> torch.Tensor:
    min_v, max_v, _ = _bbox_bounds(env, obj_name, env_id=env_id)
    return (max_v[2] - min_v[2]) * 0.5


def _object_half_height_for_quat(env, obj_name: str, quat_w: torch.Tensor, env_id: int = 0) -> torch.Tensor:
    from robolab.core.world.world_state import get_world

    world = get_world(env)
    local = world._get_local_geometry(obj_name)
    corners = local["corners"].to(device=env.device, dtype=torch.float32)
    rotated = quat_apply(quat_w.unsqueeze(0).expand(corners.shape[0], -1), corners)
    return (rotated[:, 2].max() - rotated[:, 2].min()) * 0.5


def _root_pose_for_desired_centroid(
    env,
    obj_name: str,
    desired_centroid_rel: torch.Tensor,
    env_id: int = 0,
    quat_w: torch.Tensor | None = None,
) -> torch.Tensor:
    from robolab.core.world.world_state import get_world

    world = get_world(env)
    obj = env.scene[obj_name]
    quat = quat_w.clone() if quat_w is not None else obj.data.root_quat_w[env_id].clone()
    local_centroid = world._get_local_geometry(obj_name)["centroid"]
    desired_centroid_abs = desired_centroid_rel + env.scene.env_origins[env_id]
    centroid_offset = quat_apply(quat.unsqueeze(0), local_centroid.unsqueeze(0)).squeeze(0)
    new_pos = desired_centroid_abs - centroid_offset
    return torch.cat([new_pos, quat], dim=0).unsqueeze(0)


def _write_object_pose(
    env,
    obj_name: str,
    desired_centroid_rel: torch.Tensor,
    env_id: int = 0,
    quat_w: torch.Tensor | None = None,
) -> None:
    obj = env.scene[obj_name]
    pose = _root_pose_for_desired_centroid(env, obj_name, desired_centroid_rel, env_id=env_id, quat_w=quat_w)
    velocity = torch.zeros((1, 6), device=env.device)
    env_ids = torch.tensor([env_id], device=env.device, dtype=torch.long)
    obj.write_root_pose_to_sim(pose, env_ids=env_ids)
    obj.write_root_velocity_to_sim(velocity, env_ids=env_ids)


def _write_object_centroid(env, obj_name: str, desired_centroid_w: torch.Tensor, env_id: int = 0) -> None:
    _write_object_pose(env, obj_name, desired_centroid_w, env_id=env_id)


def _grid_offsets(count: int, spacing: float, device) -> list[torch.Tensor]:
    if count <= 1:
        return [torch.zeros(3, device=device)]
    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    offsets = []
    for i in range(count):
        r, c = divmod(i, cols)
        x = (c - (cols - 1) / 2.0) * spacing
        y = (r - (rows - 1) / 2.0) * spacing
        offsets.append(torch.tensor([x, y, 0.0], device=device))
    return offsets


def _placement_spacing(env, reference: str, count: int, default: float = 0.09, env_id: int = 0) -> float:
    min_v, max_v, _ = _bbox_bounds(env, reference, env_id=env_id)
    extent_x = max(float(max_v[0] - min_v[0]), 0.03)
    extent_y = max(float(max_v[1] - min_v[1]), 0.03)
    cols = max(1, math.ceil(math.sqrt(max(count, 1))))
    rows = max(1, math.ceil(max(count, 1) / cols))
    fit = 0.80 * min(extent_x / cols, extent_y / rows)
    return max(0.024, min(default, fit))


def _sync_sim(env) -> None:
    env.scene.write_data_to_sim()
    env.sim.forward()


def _step(env, action: torch.Tensor, steps: int, stop_on_terminated: bool = True) -> None:
    for _ in range(max(0, steps)):
        env.step(action)
        if stop_on_terminated and env.all_terminated:
            break


def _container_centroid_targets(env, objects: list[str], container: str, env_id: int = 0) -> list[torch.Tensor]:
    if not objects:
        raise RuntimeError("object_in_container params missing object")

    min_v, max_v, center = _bbox_bounds(env, container, env_id=env_id)
    offsets = _grid_offsets(len(objects), _placement_spacing(env, container, len(objects), env_id=env_id), env.device)
    targets = []

    for obj_name, offset in zip(objects, offsets):
        half_height = _object_half_height(env, obj_name, env_id=env_id)
        desired = center.clone()
        desired[0] += offset[0]
        desired[1] += offset[1]
        desired[2] = min_v[2] + half_height + 0.006
        if desired[2] > max_v[2] - 0.005:
            desired[2] = center[2]
        targets.append(desired)
    return targets


def _place_in_container(
    env,
    objects: list[str],
    container: str,
    env_id: int = 0,
    action: torch.Tensor | None = None,
    require_contact_with=False,
    require_gripper_detached: bool = False,
) -> None:
    for obj_name, desired in zip(objects, _container_centroid_targets(env, objects, container, env_id=env_id)):
        _write_object_centroid(env, obj_name, desired, env_id=env_id)

    _sync_sim(env)

    for obj_name in objects:
        if not require_contact_with and _is_in_open_container(env, obj_name, container, env_id=env_id):
            continue
        _search_container_placement(
            env,
            obj_name,
            container,
            env_id=env_id,
            action=action,
            require_contact_with=require_contact_with,
            require_gripper_detached=require_gripper_detached,
        )
        if env.all_terminated:
            return
    _sync_sim(env)


def _is_in_open_container(env, obj_name: str, container: str, env_id: int = 0) -> bool:
    from robolab.core.task.predicate_logic import centroid_in_footprint, in_opentop_container
    from robolab.core.world.world_state import get_world

    try:
        return bool(in_opentop_container(get_world(env), obj_name, container, env_id=env_id))
    except Exception:
        return False


def _container_condition(
    env,
    obj_name: str,
    container: str,
    env_id: int = 0,
    require_contact_with=False,
    require_gripper_detached: bool = False,
) -> bool:
    from robolab.core.task.conditionals import object_in_container

    try:
        return bool(
            object_in_container(
                env,
                object=obj_name,
                container=container,
                require_contact_with=require_contact_with,
                require_gripper_detached=require_gripper_detached,
                env_id=env_id,
            )
        )
    except Exception:
        return False


def _search_container_placement(
    env,
    obj_name: str,
    container: str,
    env_id: int = 0,
    action: torch.Tensor | None = None,
    require_contact_with=False,
    require_gripper_detached: bool = False,
) -> bool:
    """Find a placement that satisfies RoboLab's own open-container predicate."""
    min_v, max_v, center = _bbox_bounds(env, container, env_id=env_id)
    half_height = _object_half_height(env, obj_name, env_id=env_id)
    extent = torch.clamp(max_v - min_v, min=1e-4)

    x_fracs = (0.50, 0.35, 0.65, 0.20, 0.80)
    y_fracs = (0.50, 0.35, 0.65, 0.20, 0.80)
    z_candidates = (
        float(center[2]),
        float(max_v[2] - 0.006),
        float(max_v[2] + 0.020),
        float(min_v[2] + half_height + 0.040),
        float(min_v[2] + half_height + 0.006),
    )

    for z in z_candidates:
        for xf in x_fracs:
            for yf in y_fracs:
                desired = torch.tensor(
                    [
                        float(min_v[0] + extent[0] * xf),
                        float(min_v[1] + extent[1] * yf),
                        z,
                    ],
                    device=env.device,
                )
                _write_object_centroid(env, obj_name, desired, env_id=env_id)
                _sync_sim(env)
                if not require_contact_with and _is_in_open_container(env, obj_name, container, env_id=env_id):
                    return True
                if action is None:
                    continue
                for _ in range(4):
                    env.step(action)
                    if _container_condition(
                        env,
                        obj_name,
                        container,
                        env_id=env_id,
                        require_contact_with=require_contact_with,
                        require_gripper_detached=require_gripper_detached,
                    ):
                        return True
                    if env.all_terminated:
                        return True

    return False


def _surface_point(
    env,
    obj_name: str,
    surface: str,
    xy: torch.Tensor,
    env_id: int = 0,
    lift: float = -0.002,
) -> torch.Tensor:
    _, surface_max, _ = _bbox_bounds(env, surface, env_id=env_id)
    half_height = _object_half_height(env, obj_name, env_id=env_id)
    return torch.tensor(
        [float(xy[0]), float(xy[1]), float(surface_max[2] + half_height + lift)],
        device=env.device,
    )


def _place_on_surface(env, objects: list[str], surface: str, env_id: int = 0) -> None:
    if not objects:
        raise RuntimeError("object_on_top params missing object")

    min_v, max_v, center = _bbox_bounds(env, surface, env_id=env_id)
    offsets = _grid_offsets(len(objects), _placement_spacing(env, surface, len(objects), env_id=env_id), env.device)

    for obj_name, offset in zip(objects, offsets):
        xy = torch.stack(
            [
                torch.clamp(center[0] + offset[0], min_v[0] + 0.015, max_v[0] - 0.015),
                torch.clamp(center[1] + offset[1], min_v[1] + 0.015, max_v[1] - 0.015),
            ]
        )
        _write_object_centroid(env, obj_name, _surface_point(env, obj_name, surface, xy, env_id=env_id), env_id=env_id)

    _sync_sim(env)


def _surface_name(env, preferred: str | None = None) -> str | None:
    if preferred and preferred in env.scene.rigid_objects:
        return preferred
    if preferred and preferred in env.scene.extras:
        return preferred
    if "table" in env.scene.rigid_objects or "table" in env.scene.extras:
        return "table"
    return None


def _outside_xy(env, container: str, surface: str | None, slot: int, env_id: int = 0) -> torch.Tensor:
    cmin, cmax, cc = _bbox_bounds(env, container, env_id=env_id)
    margin = 0.22 + 0.06 * slot
    candidates = [
        torch.tensor([float(cmax[0] + margin), float(cc[1])], device=env.device),
        torch.tensor([float(cmin[0] - margin), float(cc[1])], device=env.device),
        torch.tensor([float(cc[0]), float(cmax[1] + margin)], device=env.device),
        torch.tensor([float(cc[0]), float(cmin[1] - margin)], device=env.device),
    ]
    if surface is None:
        return candidates[slot % len(candidates)]

    smin, smax, _ = _bbox_bounds(env, surface, env_id=env_id)
    for cand in candidates:
        if (smin[0] + 0.04) <= cand[0] <= (smax[0] - 0.04) and (smin[1] + 0.04) <= cand[1] <= (smax[1] - 0.04):
            return cand
    return torch.tensor(
        [
            float(torch.clamp(candidates[0][0], smin[0] + 0.04, smax[0] - 0.04)),
            float(torch.clamp(candidates[0][1], smin[1] + 0.04, smax[1] - 0.04)),
        ],
        device=env.device,
    )


def _outside_surface_xy(env, container: str, surface: str, slot: int, count: int, env_id: int = 0) -> torch.Tensor:
    cmin, cmax, cc = _bbox_bounds(env, container, env_id=env_id)
    smin, smax, _ = _bbox_bounds(env, surface, env_id=env_id)
    inset = 0.06
    container_margin = 0.08
    min_sep = 0.18
    fracs = (0.12, 0.28, 0.44, 0.60, 0.76, 0.90)
    candidates = []

    for xf in fracs:
        for yf in fracs:
            xy = torch.tensor(
                [
                    float(smin[0] + (smax[0] - smin[0]) * xf),
                    float(smin[1] + (smax[1] - smin[1]) * yf),
                ],
                device=env.device,
            )
            if not ((smin[0] + inset) <= xy[0] <= (smax[0] - inset) and (smin[1] + inset) <= xy[1] <= (smax[1] - inset)):
                continue
            near_container = (
                (cmin[0] - container_margin) <= xy[0] <= (cmax[0] + container_margin)
                and (cmin[1] - container_margin) <= xy[1] <= (cmax[1] + container_margin)
            )
            if near_container:
                continue
            candidates.append(xy)

    if not candidates:
        return _outside_xy(env, container, surface, slot, env_id=env_id)

    candidates.sort(key=lambda xy: float(torch.norm(xy - cc[:2])), reverse=True)
    chosen: list[torch.Tensor] = []
    for candidate in candidates:
        if all(float(torch.norm(candidate - existing)) >= min_sep for existing in chosen):
            chosen.append(candidate)
            if len(chosen) >= max(count, slot + 1):
                break
    if len(chosen) <= slot:
        chosen = candidates
    return chosen[slot % len(chosen)]


def _place_outside(
    env,
    objects: list[str],
    container: str,
    surface: str | None = None,
    env_id: int = 0,
    surface_lift: float = 0.004,
) -> None:
    surface = _surface_name(env, surface)
    for idx, obj_name in enumerate(objects):
        xy = (
            _outside_surface_xy(env, container, surface, idx, len(objects), env_id=env_id)
            if surface is not None
            else _outside_xy(env, container, surface, idx, env_id=env_id)
        )
        if surface is not None:
            desired = _surface_point(env, obj_name, surface, xy, env_id=env_id, lift=surface_lift)
        else:
            _, _, centroid = _bbox_bounds(env, obj_name, env_id=env_id)
            desired = torch.tensor([float(xy[0]), float(xy[1]), float(centroid[2])], device=env.device)
        _write_object_centroid(env, obj_name, desired, env_id=env_id)
    _sync_sim(env)


def _place_directional(env, objects: list[str], reference: str, relation: str, params: dict, env_id: int = 0) -> None:
    from robolab.core.world.world_state import get_world

    world = get_world(env)
    ref_pos, _ = world.get_pose(reference, env_id=env_id)
    frame_name = params.get("frame_of_reference", "robot")
    mirrored = bool(params.get("mirrored", False))

    if frame_name in world.entities:
        _, frame_quat = world.get_pose(frame_name, env_id=env_id)
    else:
        frame_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)

    x_axis = quat_apply(frame_quat.unsqueeze(0), torch.tensor([[1.0, 0.0, 0.0]], device=env.device)).squeeze(0)
    y_axis = quat_apply(frame_quat.unsqueeze(0), torch.tensor([[0.0, 1.0, 0.0]], device=env.device)).squeeze(0)
    axis_map = {
        "object_left_of": y_axis,
        "object_right_of": -y_axis,
        "object_behind": x_axis,
        "object_in_front_of": -x_axis,
    }
    direction = axis_map[relation]
    if mirrored:
        direction = -direction
    direction[2] = 0.0
    direction = direction / torch.norm(direction).clamp(min=1e-6)

    surface = _surface_name(env, params.get("require_contact_with") if isinstance(params.get("require_contact_with"), str) else None)
    for idx, obj_name in enumerate(objects):
        xy = ref_pos[:2] + direction[:2] * (0.18 + 0.05 * idx)
        desired = _surface_point(env, obj_name, surface, xy, env_id=env_id) if surface else torch.cat([xy, ref_pos[2:3]])
        _write_object_centroid(env, obj_name, desired, env_id=env_id)
    _sync_sim(env)


def _place_centered(env, objects: list[str], reference: str, env_id: int = 0) -> None:
    _, _, center = _bbox_bounds(env, reference, env_id=env_id)
    for obj_name in objects:
        xy = center[:2]
        desired = _surface_point(env, obj_name, reference, xy, env_id=env_id)
        _write_object_centroid(env, obj_name, desired, env_id=env_id)
    _sync_sim(env)


def _make_upright(env, objects: list[str], up_axis: str = "z", env_id: int = 0) -> None:
    # All current benchmark reorientation tasks use up_axis="z". Identity puts
    # local z along world z for the predicate's quaternion-based check.
    if up_axis.lower() != "z":
        raise NotImplementedError(f"upright oracle only supports up_axis='z', got {up_axis}")
    quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)
    surface = _surface_name(env)
    for obj_name in objects:
        _, _, centroid = _bbox_bounds(env, obj_name, env_id=env_id)
        desired = centroid
        if surface is not None:
            _, surface_max, _ = _bbox_bounds(env, surface, env_id=env_id)
            upright_half_height = _object_half_height_for_quat(env, obj_name, quat, env_id=env_id)
            desired = torch.tensor(
                [
                    float(centroid[0]),
                    float(centroid[1]),
                    float(surface_max[2] + upright_half_height + 0.004),
                ],
                device=env.device,
            )
        _write_object_pose(env, obj_name, desired, env_id=env_id, quat_w=quat)
    _sync_sim(env)


def _stack_objects(env, objects: list[str], order: str | None, env_id: int = 0) -> None:
    if order == "None":
        order = None
    ordered = list(objects)
    if order == "top_to_bottom":
        ordered = list(reversed(ordered))

    surface = _surface_name(env)
    if surface is not None:
        _, _, center = _bbox_bounds(env, surface, env_id=env_id)
        base_xy = center[:2]
        current_top = _bbox_bounds(env, surface, env_id=env_id)[1][2]
    else:
        _, _, center = _bbox_bounds(env, ordered[0], env_id=env_id)
        base_xy = center[:2]
        current_top = center[2]

    for obj_name in ordered:
        half_height = _object_half_height(env, obj_name, env_id=env_id)
        desired = torch.tensor(
            [float(base_xy[0]), float(base_xy[1]), float(current_top + half_height + 0.003)],
            device=env.device,
        )
        _write_object_centroid(env, obj_name, desired, env_id=env_id)
        _sync_sim(env)
        current_top = _bbox_bounds(env, obj_name, env_id=env_id)[1][2]


def _place_for_pickup(env, obj_name: str, surface: str, distance: float, env_id: int = 0, debug: bool = False) -> None:
    from robolab.core.world.world_state import get_world

    world = get_world(env)
    target = None
    gripper_cfg = getattr(env.cfg, "contact_gripper", {}) or {}
    gripper_path = gripper_cfg.get("gripper")
    if gripper_path:
        try:
            from pxr import Usd, UsdGeom
            import omni.usd

            env_ns = f"/World/envs/env_{env_id}"
            prim_path = gripper_path.replace("{ENV_REGEX_NS}", env_ns)
            prim_path = prim_path.replace("/World/envs/env_.*/", f"{env_ns}/")
            stage = omni.usd.get_context().get_stage()
            prim = stage.GetPrimAtPath(prim_path)
            if not prim.IsValid():
                raise RuntimeError(f"gripper prim not found: {prim_path}")
            bbox_prim_path = prim_path
            for child_name in (
                "Defeatured_2F_85_PAD_OPEN_fingertipsstep_01",
                "Defeatured_2F_85_PAD_OPEN_finger4step_01",
            ):
                child_path = f"{prim_path}/{child_name}"
                child = stage.GetPrimAtPath(child_path)
                if child.IsValid():
                    prim = child
                    bbox_prim_path = child_path
                    break
            bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
            aligned = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
            min_pt = aligned.GetMin()
            max_pt = aligned.GetMax()
            center = torch.tensor(
                [
                    0.5 * (float(min_pt[0]) + float(max_pt[0])),
                    0.5 * (float(min_pt[1]) + float(max_pt[1])),
                    0.5 * (float(min_pt[2]) + float(max_pt[2])),
                ],
                device=env.device,
            )
            target = center - env.scene.env_origins[env_id]
            if debug:
                print(
                    "[pose_oracle][debug] pickup gripper bbox "
                    f"path={bbox_prim_path} min=({float(min_pt[0]):.4f},{float(min_pt[1]):.4f},{float(min_pt[2]):.4f}) "
                    f"max=({float(max_pt[0]):.4f},{float(max_pt[1]):.4f},{float(max_pt[2]):.4f}) "
                    f"center_rel=({float(target[0]):.4f},{float(target[1]):.4f},{float(target[2]):.4f})"
                )
        except Exception as exc:
            if debug:
                print(f"[pose_oracle][debug] pickup gripper bbox unavailable: {exc}")
            target = None

    if target is None:
        robot = world.get_body("robot")
        link_names = getattr(robot.data, "body_names", [])
        link_candidates = [
            "left_inner_finger",
            "right_inner_finger",
            "gripper_base",
            "panda_hand",
            "base_link",
        ]
        link_name = next((name for name in link_candidates if name in link_names), None)
        if link_name is None:
            link_name = link_names[-1]
        link_pose = world.get_articulation_link_pose("robot", link_name, env_id=env_id)
        target = link_pose[:3] - env.scene.env_origins[env_id]
        if debug:
            print(
                "[pose_oracle][debug] pickup fallback link "
                f"{link_name} target_rel=({float(target[0]):.4f},{float(target[1]):.4f},{float(target[2]):.4f})"
            )

    if surface:
        surface_min, surface_max, _ = _bbox_bounds(env, surface, env_id=env_id)
        min_z = surface_max[2] + distance + _object_half_height(env, obj_name, env_id=env_id)
        if debug:
            print(
                "[pose_oracle][debug] pickup height guard "
                f"surface_xy=({float(surface_min[0]):.4f},{float(surface_max[0]):.4f})x"
                f"({float(surface_min[1]):.4f},{float(surface_max[1]):.4f}) "
                f"surface_max_z={float(surface_max[2]):.4f} min_centroid_z={float(min_z):.4f} "
                f"target_before_z={float(target[2]):.4f}"
            )
        target[2] = torch.maximum(target[2], min_z)
    _write_object_centroid(env, obj_name, target, env_id=env_id)
    _sync_sim(env)
    if debug:
        min_v, max_v, center = _bbox_bounds(env, obj_name, env_id=env_id)
        print(
            "[pose_oracle][debug] pickup object bbox after write "
            f"min=({float(min_v[0]):.4f},{float(min_v[1]):.4f},{float(min_v[2]):.4f}) "
            f"max=({float(max_v[0]):.4f},{float(max_v[1]):.4f},{float(max_v[2]):.4f}) "
            f"center=({float(center[0]):.4f},{float(center[1]):.4f},{float(center[2]):.4f})"
        )


def _contact_abs_max(env, obj_name: str, env_id: int = 0) -> float:
    from robolab.core.sensors.contact_sensor_utils import get_contact_sensor

    sensor = get_contact_sensor(env.scene, obj_name, "gripper")
    return float(sensor.data.force_matrix_w[env_id].abs().max())


def _try_pickup_candidates(
    env,
    obj_name: str,
    surface: str,
    distance: float,
    action: torch.Tensor,
    args,
    env_id: int = 0,
) -> tuple[bool, str]:
    from robolab.core.task.conditionals import object_above, object_grabbed

    close_action = action.clone()
    close_action[:, -1] = 1.0
    _step(env, close_action, args.between_sequential_steps, stop_on_terminated=False)
    _place_for_pickup(env, obj_name, surface, distance, env_id=env_id, debug=args.debug_oracle)
    _, _, base_center = _bbox_bounds(env, obj_name, env_id=env_id)
    if surface:
        _, surface_max, _ = _bbox_bounds(env, surface, env_id=env_id)
        min_z = surface_max[2] + distance + _object_half_height(env, obj_name, env_id=env_id) + 0.01
    else:
        min_z = base_center[2]

    xy_offsets = [
        (0.0, 0.0),
        (-0.04, 0.0),
        (0.04, 0.0),
        (0.0, -0.04),
        (0.0, 0.04),
        (-0.08, 0.0),
        (0.08, 0.0),
        (0.0, -0.08),
        (0.0, 0.08),
        (-0.08, -0.04),
        (-0.08, 0.04),
        (0.08, -0.04),
        (0.08, 0.04),
        (-0.12, 0.0),
        (0.12, 0.0),
        (0.0, -0.12),
        (0.0, 0.12),
    ]
    z_offsets = [0.0, 0.03, -0.03, 0.06]
    best_force = -1.0
    best_desc = ""

    for z_offset in z_offsets:
        for dx, dy in xy_offsets:
            target = base_center + torch.tensor([dx, dy, z_offset], device=env.device)
            target[2] = torch.maximum(target[2], min_z)
            for _ in range(2):
                _write_object_centroid(env, obj_name, target, env_id=env_id)
                _sync_sim(env)
                env.step(close_action)
                force = _contact_abs_max(env, obj_name, env_id=env_id)
                if force > best_force:
                    best_force = force
                    best_desc = f"offset=({dx:.3f},{dy:.3f},{z_offset:.3f}) force={force:.6f}"
                grabbed = object_grabbed(env, object=obj_name, env_id=env_id)
                above = object_above(env, object=obj_name, reference_object=surface, z_margin=distance, env_id=env_id)
                if args.debug_oracle and (force > 0.01 or (grabbed and above)):
                    print(
                        "[pose_oracle][debug] pickup candidate "
                        f"offset=({dx:.3f},{dy:.3f},{z_offset:.3f}) force={force:.6f} "
                        f"grabbed={grabbed} above={above}"
                    )
                if grabbed and above:
                    return True, f"candidate offset=({dx:.3f},{dy:.3f},{z_offset:.3f}) force={force:.6f}"
                if env.all_terminated:
                    return True, f"terminated at candidate offset=({dx:.3f},{dy:.3f},{z_offset:.3f}) force={force:.6f}"

    if args.debug_oracle:
        print(f"[pose_oracle][debug] pickup best candidate {best_desc}")
    return False, best_desc


def _termination_success_cfgs(env_cfg) -> list[tuple[str, object, dict]]:
    terms = []
    term_cfg = env_cfg.terminations
    for name in dir(term_cfg):
        if name.startswith("_"):
            continue
        term = getattr(term_cfg, name)
        func = getattr(term, "func", None)
        if func is None or bool(getattr(term, "time_out", False)):
            continue
        terms.append((name, func, dict(getattr(term, "params", None) or {})))
    if not terms:
        raise RuntimeError("Task has no non-timeout success termination")
    return sorted(terms, key=lambda item: (not item[0].startswith("success"), item[0]))


def _apply_term(env, name: str, func, params: dict, action: torch.Tensor, args) -> str:
    func_name = getattr(func, "__name__", str(func))
    if func_name in {"object_in_container", "object_inside"}:
        objects = _selected_objects(params)
        container = params.get("container")
        if not container:
            raise RuntimeError(f"{func_name} params missing container: {params}")
        _place_in_container(
            env,
            objects,
            container,
            env_id=0,
            action=action,
            require_contact_with=params.get("require_contact_with", False),
            require_gripper_detached=bool(params.get("require_gripper_detached", False)),
        )
        return f"{name}: placed {objects} in {container}"

    if func_name == "object_groups_in_containers":
        actions = []
        for group in params.get("groups", []):
            objects = _selected_objects(group)
            container = group.get("container")
            _place_in_container(
                env,
                objects,
                container,
                env_id=0,
                action=action,
                require_contact_with=group.get("require_contact_with", False),
                require_gripper_detached=bool(group.get("require_gripper_detached", False)),
            )
            actions.append(f"{objects}->{container}")
        return f"{name}: grouped placements {actions}"

    if func_name == "objects_placed_in_container_in_order":
        objects = _as_list(params.get("objects"))
        container = params.get("container")
        targets = _container_centroid_targets(env, objects, container, env_id=0)
        for obj_name, desired in zip(objects, targets):
            _write_object_centroid(env, obj_name, desired, env_id=0)
            _sync_sim(env)
            _step(env, action, args.between_sequential_steps, stop_on_terminated=False)
        return f"{name}: placed {objects} in {container} in order"

    if func_name == "object_on_top":
        objects = _selected_objects(params)
        surface = params.get("reference_object")
        _place_on_surface(env, objects, surface, env_id=0)
        return f"{name}: placed {objects} on {surface}"

    if func_name == "object_on_center":
        objects = _selected_objects(params)
        reference = params.get("reference_object")
        _place_centered(env, objects, reference, env_id=0)
        return f"{name}: centered {objects} on {reference}"

    if func_name == "object_outside_of":
        objects = _selected_objects(params)
        container = params.get("container")
        _place_outside(env, objects, container, None, env_id=0)
        return f"{name}: placed {objects} outside {container}"

    if func_name == "object_outside_of_and_on_surface":
        objects = _selected_objects(params)
        container = params.get("container")
        surface = params.get("surface")
        if params.get("require_gripper_detached", False):
            close_action = action.clone()
            close_action[:, -1] = 1.0
            for obj_name in objects:
                _place_for_pickup(env, obj_name, None, 0.0, env_id=0, debug=args.debug_oracle)
                _step(env, close_action, max(1, args.between_sequential_steps), stop_on_terminated=False)
        _place_outside(env, objects, container, surface, env_id=0, surface_lift=0.004)
        return f"{name}: placed {objects} outside {container} on {surface}"

    if func_name in {"object_left_of", "object_right_of", "object_in_front_of", "object_behind"}:
        objects = _selected_objects(params)
        reference = params.get("reference_object")
        _place_directional(env, objects, reference, func_name, params, env_id=0)
        return f"{name}: placed {objects} for {func_name} {reference}"

    if func_name == "object_upright":
        objects = _selected_objects(params)
        _make_upright(env, objects, params.get("up_axis", "z"), env_id=0)
        return f"{name}: made {objects} upright"

    if func_name == "stacked":
        objects = _as_list(params.get("objects"))
        _stack_objects(env, objects, params.get("order"), env_id=0)
        return f"{name}: stacked {objects}"

    if func_name == "object_picked_up":
        obj_name = params.get("object")
        success, detail = _try_pickup_candidates(
            env,
            obj_name,
            params.get("surface"),
            float(params.get("distance", 0.05)),
            action,
            args,
            env_id=0,
        )
        status = "satisfied" if success else "placed"
        return f"{name}: {status} {obj_name} at gripper above {params.get('surface')} ({detail})"

    raise NotImplementedError(f"pose oracle does not support {func_name}")


def _apply_oracle(env, env_cfg, action: torch.Tensor, args) -> str:
    errors = []
    for name, func, params in _termination_success_cfgs(env_cfg):
        try:
            return _apply_term(env, name, func, params, action, args)
        except NotImplementedError as exc:
            errors.append(str(exc))
            continue
    raise NotImplementedError("; ".join(errors))


def _debug_success_terms(env, env_cfg, label: str) -> None:
    from robolab.core.task.conditionals import object_above, object_grabbed
    from robolab.core.sensors.contact_sensor_utils import get_contact_sensor
    from robolab.core.task.predicate_logic import centroid_in_footprint, in_opentop_container
    from robolab.core.world.world_state import get_world

    world = get_world(env)
    print(f"[pose_oracle][debug] {label}", flush=True)
    for name, func, params in _termination_success_cfgs(env_cfg):
        func_name = getattr(func, "__name__", str(func))
        try:
            value = func(env, env_id=0, **params)
        except Exception as exc:
            value = f"ERROR: {exc}"
        print(f"[pose_oracle][debug] term {name}/{func_name}: {value}", flush=True)
        try:
            vector_value = func(env, env_id=None, **params)
        except Exception as exc:
            vector_value = f"ERROR: {exc}"
        print(f"[pose_oracle][debug] term {name}/{func_name} vectorized: {vector_value}", flush=True)

        if func_name == "object_outside_of_and_on_surface":
            for obj_name in _selected_objects(params):
                container = params.get("container")
                surface = params.get("surface")
                try:
                    inside = in_opentop_container(world, obj_name, container, params.get("tolerance", 0.01), env_id=0)
                    supported = world.is_supported_on_surface(obj_name, surface, env_id=0)
                    obj_min, obj_max, obj_ctr = _bbox_bounds(env, obj_name, env_id=0)
                    con_min, con_max, _ = _bbox_bounds(env, container, env_id=0)
                    print(
                        "[pose_oracle][debug] "
                        f"{obj_name}: outside={not inside} supported={supported} "
                        f"obj_ctr={obj_ctr.tolist()} obj_z=({float(obj_min[2]):.4f},{float(obj_max[2]):.4f}) "
                        f"{container}_x=({float(con_min[0]):.4f},{float(con_max[0]):.4f}) "
                        f"{container}_y=({float(con_min[1]):.4f},{float(con_max[1]):.4f})"
                    )
                except Exception as exc:
                    print(f"[pose_oracle][debug] outside/surface detail error for {obj_name}: {exc}")

        if func_name in {"object_in_container", "object_inside"}:
            container = params.get("container")
            for obj_name in _selected_objects(params):
                try:
                    inside = in_opentop_container(world, obj_name, container, params.get("tolerance", 0.01), env_id=0)
                    contact_target = container if params.get("require_contact_with") is True else params.get("require_contact_with")
                    contact = None
                    if contact_target:
                        contact = world.in_contact(obj_name, contact_target, env_id=0)
                    grabbed = object_grabbed(env, object=obj_name, env_id=0)
                    obj_min, obj_max, obj_ctr = _bbox_bounds(env, obj_name, env_id=0)
                    con_min, con_max, con_ctr = _bbox_bounds(env, container, env_id=0)
                    print(
                        "[pose_oracle][debug] "
                        f"{obj_name}->{container}: inside={inside} contact={contact} grabbed={grabbed} "
                        f"obj_ctr={obj_ctr.tolist()} obj_z=({float(obj_min[2]):.4f},{float(obj_max[2]):.4f}) "
                        f"container_ctr={con_ctr.tolist()} "
                        f"container_x=({float(con_min[0]):.4f},{float(con_max[0]):.4f}) "
                        f"container_y=({float(con_min[1]):.4f},{float(con_max[1]):.4f}) "
                        f"container_z=({float(con_min[2]):.4f},{float(con_max[2]):.4f})",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[pose_oracle][debug] container detail error for {obj_name}: {exc}", flush=True)

        if func_name == "object_on_top":
            surface = params.get("reference_object")
            for obj_name in _selected_objects(params):
                try:
                    supported = world.is_supported_on_surface(obj_name, surface, env_id=0)
                    footprint = centroid_in_footprint(world, obj_name, surface, params.get("tolerance", 0.01), env_id=0)
                    grabbed = object_grabbed(env, object=obj_name, env_id=0)
                    contact = world.in_contact(obj_name, surface, env_id=0)
                    obj_min, obj_max, obj_ctr = _bbox_bounds(env, obj_name, env_id=0)
                    surf_min, surf_max, surf_ctr = _bbox_bounds(env, surface, env_id=0)
                    print(
                        "[pose_oracle][debug] "
                        f"{obj_name} on {surface}: supported={supported} footprint={footprint} "
                        f"contact={contact} grabbed={grabbed} "
                        f"obj_ctr={obj_ctr.tolist()} obj_z=({float(obj_min[2]):.4f},{float(obj_max[2]):.4f}) "
                        f"surface_ctr={surf_ctr.tolist()} "
                        f"surface_x=({float(surf_min[0]):.4f},{float(surf_max[0]):.4f}) "
                        f"surface_y=({float(surf_min[1]):.4f},{float(surf_max[1]):.4f}) "
                        f"surface_z=({float(surf_min[2]):.4f},{float(surf_max[2]):.4f})",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[pose_oracle][debug] on_top detail error for {obj_name}: {exc}", flush=True)

        if func_name == "objects_placed_in_container_in_order":
            container = params.get("container")
            for obj_name in _as_list(params.get("objects")):
                try:
                    inside = in_opentop_container(world, obj_name, container, params.get("tolerance", 0.01), env_id=0)
                    contact = world.in_contact(obj_name, container, env_id=0)
                    print(f"[pose_oracle][debug] {obj_name}: in_{container}={inside} contact_{container}={contact}")
                except Exception as exc:
                    print(f"[pose_oracle][debug] order detail error for {obj_name}: {exc}")

        if func_name == "object_picked_up":
            obj_name = params.get("object")
            surface = params.get("surface")
            try:
                grabbed = object_grabbed(env, object=obj_name, env_id=0)
                above = object_above(env, object=obj_name, reference_object=surface, z_margin=params.get("distance", 0.05), env_id=0)
                link_names = world.get_articulation_link_names("robot")
                print(f"[pose_oracle][debug] {obj_name}: grabbed={grabbed} above={above}")
                obj_min, obj_max, obj_ctr = _bbox_bounds(env, obj_name, env_id=0)
                print(
                    "[pose_oracle][debug] picked object bbox "
                    f"min=({float(obj_min[0]):.4f},{float(obj_min[1]):.4f},{float(obj_min[2]):.4f}) "
                    f"max=({float(obj_max[0]):.4f},{float(obj_max[1]):.4f},{float(obj_max[2]):.4f}) "
                    f"center=({float(obj_ctr[0]):.4f},{float(obj_ctr[1]):.4f},{float(obj_ctr[2]):.4f})"
                )
                sensor = get_contact_sensor(env.scene, obj_name, "gripper")
                force_matrix = sensor.data.force_matrix_w[0]
                print(
                    "[pose_oracle][debug] contact force "
                    f"shape={tuple(force_matrix.shape)} abs_max={float(force_matrix.abs().max()):.6f}"
                )
                print(
                    "[pose_oracle][debug] contact sensor cfg "
                    f"prim_path={sensor.cfg.prim_path} filters={sensor.cfg.filter_prim_paths_expr}"
                )
                print(f"[pose_oracle][debug] robot links: {link_names}")
            except Exception as exc:
                print(f"[pose_oracle][debug] picked_up detail error for {obj_name}: {exc}")


def _run_one_task(task_env: str, args) -> int:
    import robolab.constants
    from robolab.constants import PACKAGE_DIR, get_timestamp, set_output_dir
    from robolab.core.environments.runtime import create_env
    from robolab.core.logging.results import init_experiment, summarize_experiment_results
    from robolab.core.observations.observation_utils import unpack_image_obs, unpack_viewport_cams
    from robolab.core.utils.video_utils import VideoWriter
    from robolab.eval.summarize import summarize_run

    output_folder_name = args.output_folder_name or f"{get_timestamp()}_pose_oracle"
    output_dir = os.path.join(PACKAGE_DIR, "output", output_folder_name)
    scene_output_dir = os.path.join(output_dir, task_env)
    os.makedirs(scene_output_dir, exist_ok=True)
    set_output_dir(scene_output_dir)
    robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = args.enable_subtask

    episode_results_file, episode_results = init_experiment(output_dir)
    env, env_cfg = create_env(
        task_env,
        device=args.device,
        num_envs=args.num_envs,
        instruction_type=args.instruction_type,
        policy="pose_oracle",
    )

    if env.num_envs != 1:
        raise NotImplementedError("pose oracle currently supports --num-envs 1")

    run_idx = 0
    run_name = f"{task_env}_{run_idx}"
    if env.recorder_manager is not None and hasattr(env.recorder_manager, "set_hdf5_file"):
        env.recorder_manager.set_hdf5_file(f"run_{run_idx}.hdf5")
        env.recorder_manager.set_episode_index(0, env_ids=[0])

    save_sensor = args.video_mode in ("all", "sensor")
    save_viewport = args.video_mode in ("all", "viewport")
    video_fps = max(1, int(round(1 / (env_cfg.sim.render_interval * env_cfg.sim.dt))))
    sensor_writer = (
        VideoWriter(os.path.join(scene_output_dir, f"video_{run_idx}_env0.mp4"), video_fps)
        if save_sensor
        else None
    )
    viewport_writer = (
        VideoWriter(os.path.join(scene_output_dir, f"video_{run_idx}_env0_viewport.mp4"), video_fps)
        if save_viewport
        else None
    )
    video_disabled = {"sensor": False, "viewport": False}

    def _record_video_frames(obs_dict) -> None:
        if sensor_writer is not None and not video_disabled["sensor"]:
            try:
                frame = unpack_image_obs(obs_dict, scale=0.5, env_id=0).get("combined_image")
                sensor_writer.write(frame)
            except Exception as exc:
                video_disabled["sensor"] = True
                print(f"[pose_oracle] disabled sensor video for {task_env}: {exc}", flush=True)
        if viewport_writer is not None and not video_disabled["viewport"]:
            try:
                frame = unpack_viewport_cams(obs_dict, env_id=0).get("combined_image")
                viewport_writer.write(frame)
            except Exception as exc:
                video_disabled["viewport"] = True
                print(f"[pose_oracle] disabled viewport video for {task_env}: {exc}", flush=True)

    original_step = env.step

    def _step_and_record(step_action):
        step_obs, reward, term, trunc, info = original_step(step_action)
        _record_video_frames(step_obs)
        return step_obs, reward, term, trunc, info

    env.step = _step_and_record

    obs, _ = env.reset()
    obs, _ = env.reset()
    action = _zero_action(env)
    start = time.perf_counter()

    try:
        for _ in range(args.warmup_steps):
            env.step(action)

        msg = _apply_oracle(env, env_cfg, action, args)
        if args.debug_oracle:
            print("[pose_oracle][debug] debug flag active", flush=True)
            _debug_success_terms(env, env_cfg, "after oracle write")

        for _ in range(args.settle_steps):
            env.step(action)
            if env.all_terminated:
                break

        if args.debug_oracle:
            _debug_success_terms(env, env_cfg, "after settle")

        wall = time.perf_counter() - start
        env_results = env.get_env_results()
        if not env.all_terminated:
            # Continue to timeout if the oracle placement did not satisfy the task.
            fail_steps = env.max_episode_length if args.max_fail_steps is None else max(0, args.max_fail_steps)
            for _ in range(fail_steps):
                env.step(action)
                if env.all_terminated:
                    break
            env_results = env.get_env_results()
    finally:
        env.step = original_step
        for writer in (sensor_writer, viewport_writer):
            if writer is not None:
                writer.release()

    timing = {"wall_total_s": round(wall, 3)}
    episode_results = summarize_run(
        env_results=env_results,
        msgs=[None],
        env=env,
        env_cfg=env_cfg,
        num_envs=1,
        run_idx=run_idx,
        run_name=run_name,
        task_env=task_env,
        scene_output_dir=scene_output_dir,
        policy="pose_oracle",
        episode_results=episode_results,
        episode_results_file=episode_results_file,
        enable_subtask_progress=robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING,
        timing=timing,
        instruction_type=args.instruction_type,
        extra_fields={"oracle_action": msg},
    )

    env.close()
    summarize_experiment_results(episode_results, show_timing=True)
    return 0 if all(r.get("success") is True for r in env_results) else 2


def main() -> int:
    from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs

    auto_register_droid_envs(task=args_cli.task)
    status = 0
    for task_env in args_cli.task:
        status = max(status, _run_one_task(task_env, args_cli))
    return status


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\033[96m[RoboLab] Pose oracle terminated with error: {exc}\033[0m")
        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
    finally:
        simulation_app.close()
