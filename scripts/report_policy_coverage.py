#!/usr/bin/env python3
"""Summarize RoboLab policy success and media coverage across output folders."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def media_flags(run_dir: Path) -> tuple[bool, bool]:
    mp4s = [p for p in run_dir.rglob("*.mp4") if p.is_file() and p.stat().st_size > 100_000]
    has_viewport = any(p.name.endswith("_viewport.mp4") for p in mp4s)
    has_sensor = any(not p.name.endswith("_viewport.mp4") for p in mp4s)
    return has_viewport, has_sensor


def media_ok(run_dir: Path, mode: str) -> bool:
    if mode == "none":
        return True
    has_viewport, has_sensor = media_flags(run_dir)
    if mode == "viewport":
        return has_viewport
    if mode == "sensor":
        return has_sensor
    if mode == "all":
        return has_viewport and has_sensor
    raise ValueError(f"unsupported media mode: {mode}")


def iter_rows(roots: list[Path]):
    for root in roots:
        if not root.exists():
            continue
        for result in root.rglob("episode_results.jsonl"):
            run_dir = result.parent
            try:
                lines = result.read_text(errors="ignore").splitlines()
            except OSError:
                continue
            for line in lines:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                yield row, run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--media-mode", choices=["viewport", "sensor", "all", "none"], default="viewport")
    parser.add_argument("--policies", nargs="*", default=None)
    parser.add_argument("--roots", nargs="*", default=["output", "output_failed_archive"])
    parser.add_argument("--task-metadata", default="robolab/tasks/_metadata/task_metadata.json")
    parser.add_argument("--missing-out", default=None)
    args = parser.parse_args()

    tasks = [
        row["task_name"]
        for row in json.loads(Path(args.task_metadata).read_text())
        if row.get("task_name")
    ]
    task_set = set(tasks)
    target_policies = set(args.policies) if args.policies else None
    roots = [Path(p) for p in args.roots]

    attempts = 0
    successes_by_task: dict[str, tuple[str, Path, int | str]] = {}
    policy_counts = Counter()
    success_policy_counts = Counter()
    media_success_policy_counts = Counter()
    task_attempts = defaultdict(int)

    for row, run_dir in iter_rows(roots):
        task = row.get("env_name") or row.get("task_name")
        policy = row.get("policy") or "unknown"
        if task not in task_set:
            continue
        if target_policies is not None and policy not in target_policies:
            continue
        attempts += 1
        task_attempts[task] += 1
        policy_counts[policy] += 1
        if row.get("success") is True:
            success_policy_counts[policy] += 1
            if media_ok(run_dir, args.media_mode):
                media_success_policy_counts[policy] += 1
                existing = successes_by_task.get(task)
                step = row.get("episode_step", "")
                if existing is None:
                    successes_by_task[task] = (policy, run_dir, step)

    missing = [task for task in sorted(task_set) if task not in successes_by_task]

    print(f"tasks_total\t{len(task_set)}")
    print(f"attempt_rows\t{attempts}")
    print(f"tasks_with_attempts\t{sum(1 for task in task_set if task_attempts[task])}")
    print(f"tasks_success_with_{args.media_mode}_media\t{len(successes_by_task)}")
    print(f"tasks_missing_success_with_{args.media_mode}_media\t{len(missing)}")
    print("policy_attempt_rows\t" + json.dumps(dict(sorted(policy_counts.items())), sort_keys=True))
    print("policy_success_rows\t" + json.dumps(dict(sorted(success_policy_counts.items())), sort_keys=True))
    print(
        f"policy_success_rows_with_{args.media_mode}_media\t"
        + json.dumps(dict(sorted(media_success_policy_counts.items())), sort_keys=True)
    )
    if missing:
        print("missing_first_20\t" + " ".join(missing[:20]))

    if args.missing_out:
        Path(args.missing_out).write_text("\n".join(missing) + ("\n" if missing else ""))


if __name__ == "__main__":
    main()
