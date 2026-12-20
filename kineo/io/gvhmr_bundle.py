"""
Split a multi-person GVHMR bundle into GVHMR's per-person result files.

A bundle (e.g. ``gvhmr_results.pkl``, format ``gvhmr-harmony4d-v1``) holds the
GVHMR results of every tracked person of one camera as numpy arrays::

    {"format": "gvhmr-...",
     "people": {"p0": {"smpl_params_global": {...}, "smpl_params_incam": {...},
                       "K_fullimg": ..., "net_outputs": {...}, "person_id": "p0",
                       "tracker_id": 1, "frame_ids": ..., "observed_mask": ...,
                       "source_path": ..., "run_signature": ...},
                "p1": {...}},
     "K_fullimg": ..., "camera_angvel": ...}

Each person entry is written unchanged, with its arrays turned into torch
tensors, to ``hmr4d_results_<person>.pt``: the layout of GVHMR's own per-person
output that the GVHMR stages of Kineo (and track-assoc) read. The camera-level
entries (``K_fullimg``, ``camera_angvel``) are not part of those files; each
person already carries its own ``K_fullimg``.

The bundle holds GVHMR's SMPL results only: the 2D keypoints
(``keypoints_2d_<person>.npz``) still come separately.

The GVHMR keypoints load stage splits the bundle of every camera folder by
itself at the start of a run; this command does the same on its own.

The pickle is read without running code from it: only numpy arrays can be
rebuilt (track-assoc's numpy-only unpickler), or torch.load(weights_only=True)
when the bundle is a torch zip file.

usage: kineo-gvhmr-split <bundle.pkl | folder holding gvhmr_results.pkl> ... [-o OUT_DIR] [--overwrite]
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import numpy as np
import torch

BUNDLE_NAME = "gvhmr_results.pkl"
PERSON_FILE_TEMPLATE = "hmr4d_results_{person}.pt"
_SAFE_PERSON_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


def load_gvhmr_bundle(path: str | Path) -> dict[str, dict]:
    """Returns {person_id: person entry} of a GVHMR bundle, read with numpy arrays only."""
    from track_assoc.gvhmr import load_pickle_safe

    path = Path(path)
    raw = load_pickle_safe(path)
    if not isinstance(raw, dict) or "people" not in raw:
        raise ValueError(f"{path} is not a GVHMR bundle: expected a dict with a 'people' entry.")
    fmt = raw.get("format")
    if fmt is not None and not str(fmt).startswith("gvhmr"):
        raise ValueError(f"{path}: unsupported bundle format {fmt!r} (expected 'gvhmr-...').")

    people = raw["people"]
    if isinstance(people, list):
        people = {
            str(entry.get("person_id", entry.get("track_id", f"p{i}"))): entry
            for i, entry in enumerate(people)
        }
    if not isinstance(people, dict) or not people:
        raise ValueError(f"{path}: the bundle has no people.")

    out = {}
    for person_id, entry in people.items():
        person_id = str(person_id)
        if not _SAFE_PERSON_ID.match(person_id):
            raise ValueError(f"{path}: person id {person_id!r} cannot be used in a file name.")
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: entry of person {person_id!r} is not a dict.")
        out[person_id] = entry
    return out


def to_torch(value):
    """Same structure, with every numpy array (or numpy scalar) turned into a torch tensor."""
    if isinstance(value, dict):
        return {key: to_torch(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_torch(item) for item in value]
    if isinstance(value, tuple):
        return tuple(to_torch(item) for item in value)
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            raise ValueError("object arrays cannot be stored as tensors")
        return torch.from_numpy(np.ascontiguousarray(value).copy())
    if isinstance(value, np.generic):
        return value.item()
    return value


def find_bundle(folder: str | Path) -> Path | None:
    """The GVHMR bundle of a camera folder (<folder>/gvhmr_results.pkl), or None."""
    path = Path(folder) / BUNDLE_NAME
    return path if path.is_file() else None


def split_gvhmr_bundle(
    bundle_path: str | Path,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
    keep_matching: bool = False,
) -> list[Path]:
    """Writes one hmr4d_results_<person>.pt per person of the bundle; returns the paths written.

    A file that is already there is replaced with overwrite=True. Otherwise it raises
    FileExistsError, unless keep_matching=True and it already holds the same content as
    the bundle: it is then kept (and not returned).
    """
    bundle_path = Path(bundle_path)
    output_dir = Path(output_dir) if output_dir is not None else bundle_path.parent
    people = {pid: to_torch(entry) for pid, entry in load_gvhmr_bundle(bundle_path).items()}

    targets = {pid: output_dir / PERSON_FILE_TEMPLATE.format(person=pid) for pid in people}
    todo = dict(targets)
    if not overwrite:
        existing = [pid for pid, target in targets.items() if target.exists()]
        if keep_matching:
            differ = [str(targets[p]) for p in existing if not _same_content(_load_pt(targets[p]), people[p])]
            if differ:
                raise FileExistsError(f"Already there with other content than {bundle_path}: {differ}")
        elif existing:
            raise FileExistsError(f"Already there (pass --overwrite to replace): {[str(targets[p]) for p in existing]}")
        for pid in existing:
            del todo[pid]

    output_dir.mkdir(parents=True, exist_ok=True)
    for person_id, target in todo.items():
        _save_atomic(people[person_id], target)
    return list(todo.values())


def _save_atomic(obj, target: Path):
    # Written next to the target first, so that an interrupted run never leaves a truncated .pt behind.
    tmp = target.with_name(target.name + ".tmp")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _load_pt(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # unreadable, or not a plain tensor file: counts as other content
        return None


def _same_content(a, b) -> bool:
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same_content(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(map(_same_content, a, b))
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.dtype != b.dtype or a.shape != b.shape:
            return False
        if a.is_floating_point():
            return torch.allclose(a, b, rtol=0.0, atol=0.0, equal_nan=True)
        return torch.equal(a, b)
    return type(a) is type(b) and a == b


def _resolve_bundle(path: str) -> Path:
    p = Path(path)
    if p.is_dir():
        p = p / BUNDLE_NAME
    if not p.is_file():
        raise FileNotFoundError(f"No GVHMR bundle at {p}")
    return p


def cli():
    parser = argparse.ArgumentParser(
        description="Split GVHMR multi-person bundles (gvhmr_results.pkl) into hmr4d_results_<person>.pt files."
    )
    parser.add_argument(
        "bundles",
        nargs="+",
        help=f"Bundle files, or folders holding a {BUNDLE_NAME} (e.g. one folder per camera).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="Where to write the .pt files (one bundle only). Default: next to each bundle.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing hmr4d_results_*.pt files.")
    args = parser.parse_args()

    try:
        bundles = [_resolve_bundle(b) for b in args.bundles]
        if args.output_dir is not None and len(bundles) > 1:
            parser.error("--output-dir works with one bundle only; without it, files go next to each bundle.")

        for bundle in bundles:
            written = split_gvhmr_bundle(bundle, args.output_dir, overwrite=args.overwrite)
            print(f"{bundle}: " + ", ".join(str(p) for p in written))
    except (FileNotFoundError, FileExistsError, ValueError) as e:
        parser.exit(1, f"error: {e}\n")


if __name__ == "__main__":
    cli()
