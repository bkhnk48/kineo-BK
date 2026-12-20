"""
Estimate the metric scale of the reconstruction from reference 3D keypoints
of the same people (e.g. dataset ground truth in meters), by comparing bone lengths.

Calibration from 2D keypoints only recovers the scene up to scale. Bone lengths
do not depend on time or on the coordinate frame, so comparing the median length
of each limb in the triangulated keypoints with the same limb in the reference
gives the scale without synchronizing frames or aligning coordinate systems.
This replaces SMPL global scale estimation, which needs the SMPL body model.

Reference format: a folder with one ``*.npy`` file per frame, each holding a
dict ``{subject_id: (17, 3 or 4) array}`` (x, y, z[, confidence]) in meters,
as in the EgoHumans ``processed_data/poses3d`` layout.

Produces the "global_scale" annotation consumed by GlobalScaleApplicationStage.
"""

from __future__ import annotations

import importlib
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from kineo.annotations import Annotations, COCO_17_KEYPOINTS_FORMAT, Keypoints3DAnnotations
from kineo.annotations.global_scale import (
    GlobalScaleAnnotation,
    GlobalScaleAnnotations,
    GlobalScaleAnnotationsMetadata,
)
from kineo.datasets.keypoints_sequence_dataset import ViewInput
from kineo.pipeline.pipeline import Pipeline, PipelineStage

# COCO-17 limbs whose length is stable over time (face points are left out).
COCO_17_BONES: list[tuple[int, int]] = [
    (5, 7),  # left upper arm
    (7, 9),  # left forearm
    (6, 8),  # right upper arm
    (8, 10),  # right forearm
    (11, 13),  # left thigh
    (13, 15),  # left shin
    (12, 14),  # right thigh
    (14, 16),  # right shin
    (5, 6),  # shoulders
    (11, 12),  # hips
    (5, 11),  # left torso side
    (6, 12),  # right torso side
]


@dataclass
class ReferenceKeypointsScaleEstimationRuntimeConfig:
    pose3d_dir: str | None = None
    # Minimum triangulation score of both joints for a bone sample to be used.
    min_score: float = 0.3
    # Minimum number of frames measuring a bone for its median to be trusted.
    min_samples_per_bone: int = 10
    # Optional pairing {reconstructed subject id: reference subject id}. Without
    # it, bone lengths are averaged over all people on both sides, which is
    # correct as long as the same people appear in both.
    subject_id_map: dict[str, str] | None = None


class ReferenceKeypointsScaleEstimationStage(
    PipelineStage[ReferenceKeypointsScaleEstimationRuntimeConfig]
):
    def __init__(
        self,
        name: str,
        order: int,
        runtime_cfg: ReferenceKeypointsScaleEstimationRuntimeConfig,
        dynamic_runtime_cfg: (
            dict[str, ReferenceKeypointsScaleEstimationRuntimeConfig] | None
        ) = None,
    ):
        super().__init__(
            name=name,
            order=order,
            runtime_cfg=runtime_cfg,
            dynamic_runtime_cfg=dynamic_runtime_cfg,
        )

    def forward(
        self,
        sequence_name: str,
        pipeline: Pipeline,
        views: list[ViewInput],
        annotations: dict[str, Annotations],
        gt_annotations: dict[str, Annotations],
        runtime_cfg: ReferenceKeypointsScaleEstimationRuntimeConfig,
    ):
        if not runtime_cfg.pose3d_dir:
            raise ValueError(
                "pose3d_dir is not set: give the folder of reference 3D keypoints "
                "(--reference-pose3d-dir)."
            )

        keypoints_3d: Keypoints3DAnnotations = annotations["keypoints_3d"]
        kps_format = keypoints_3d.first_or_default().format
        if kps_format != COCO_17_KEYPOINTS_FORMAT.name:
            raise ValueError(
                f"Reference scale estimation needs COCO-17 keypoints, got '{kps_format}'."
            )

        reference = load_reference_pose3d(Path(runtime_cfg.pose3d_dir))
        ref_lengths = {
            subject: median_bone_lengths(xyz, valid, runtime_cfg.min_samples_per_bone)
            for subject, (xyz, valid) in reference.items()
        }

        pred_lengths = {}
        for subject in keypoints_3d.subjects_ids:
            subject_annotations = keypoints_3d.filter_by_subject_id(subject).annotations
            xyz = torch.stack([a.xyz for a in subject_annotations]).cpu().double().numpy()
            scores = torch.stack([a.scores for a in subject_annotations]).cpu().double().numpy()
            valid = (scores >= runtime_cfg.min_score) & np.isfinite(xyz).all(axis=-1)
            pred_lengths[subject] = median_bone_lengths(
                xyz, valid, runtime_cfg.min_samples_per_bone
            )

        subject_id_map = runtime_cfg.subject_id_map
        if isinstance(subject_id_map, DictConfig):
            subject_id_map = OmegaConf.to_container(subject_id_map, resolve=True)

        ratios = bone_length_ratios(ref_lengths, pred_lengths, subject_id_map)
        if ratios.size == 0:
            raise ValueError(
                "No bone could be measured in both the reconstruction and the reference: "
                "check the subjects and lower min_score / min_samples_per_bone."
            )

        scale = float(np.median(ratios))
        q1, q3 = np.percentile(ratios, [25, 75])
        spread = float((q3 - q1) / scale)

        print(
            f"[Reference scale] scale = {scale:.4f} from {ratios.size} bone ratios "
            f"(interquartile spread {spread * 100:.1f}%); "
            f"reference subjects {sorted(reference)}, reconstructed subjects {sorted(pred_lengths)}"
        )
        for subject, lengths in pred_lengths.items():
            print(
                f"[Reference scale]   {subject}: mean limb length after scaling "
                f"{np.nanmean(lengths) * scale:.3f} m"
            )
        for subject, lengths in ref_lengths.items():
            print(f"[Reference scale]   reference {subject}: mean limb length {np.nanmean(lengths):.3f} m")
        if spread > 0.15:
            print(
                "[Reference scale] Warning: bone ratios disagree by more than 15%, the "
                "calibration or the subject pairing may be wrong."
            )

        annotations["global_scale"] = GlobalScaleAnnotations(
            metadata=GlobalScaleAnnotationsMetadata(),
            annotations=[GlobalScaleAnnotation(frame_idx=0, scale=scale)],
        )


def median_bone_lengths(
    xyz: np.ndarray, valid: np.ndarray, min_samples: int
) -> np.ndarray:
    """Median length of each COCO-17 bone over frames. xyz (F, 17, 3), valid (F, 17)."""
    lengths = np.full(len(COCO_17_BONES), np.nan)
    for b, (i, j) in enumerate(COCO_17_BONES):
        mask = valid[:, i] & valid[:, j]
        if mask.sum() < min_samples:
            continue
        d = np.linalg.norm(xyz[mask, i] - xyz[mask, j], axis=-1)
        d = d[d > 1e-9]
        if d.size >= min_samples:
            lengths[b] = np.median(d)
    return lengths


def bone_length_ratios(
    ref_lengths: dict[str, np.ndarray],
    pred_lengths: dict[str, np.ndarray],
    subject_id_map: dict[str, str] | None,
) -> np.ndarray:
    """Per-bone reference / reconstruction length ratios."""
    if subject_id_map:
        ratios = []
        for pred_subject, ref_subject in subject_id_map.items():
            if pred_subject not in pred_lengths or ref_subject not in ref_lengths:
                raise ValueError(
                    f"subject_id_map pairs '{pred_subject}' -> '{ref_subject}' but available "
                    f"subjects are {sorted(pred_lengths)} -> {sorted(ref_lengths)}."
                )
            ratios.append(ref_lengths[ref_subject] / pred_lengths[pred_subject])
        ratios = np.concatenate(ratios)
    else:
        if len(ref_lengths) != len(pred_lengths):
            print(
                f"[Reference scale] Warning: {len(pred_lengths)} reconstructed vs "
                f"{len(ref_lengths)} reference subjects; averaging bone lengths anyway."
            )
        with np.errstate(invalid="ignore"):
            ref_mean = np.nanmean(np.stack(list(ref_lengths.values())), axis=0)
            pred_mean = np.nanmean(np.stack(list(pred_lengths.values())), axis=0)
        ratios = ref_mean / pred_mean
    return ratios[np.isfinite(ratios) & (ratios > 0)]


def load_reference_pose3d(pose3d_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load per-frame ``{subject: (17, 3|4)}`` files into ``{subject: (xyz (F,17,3), valid (F,17))}``."""
    files = sorted(pose3d_dir.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files in reference pose3d folder {pose3d_dir}")

    per_subject: dict[str, list[np.ndarray]] = {}
    for frame_idx, path in enumerate(files):
        frame = _load_npy_dict(path)
        for subject, kps in frame.items():
            kps = np.asarray(kps, dtype=np.float64)
            if kps.shape[0] != 17 or kps.shape[-1] not in (3, 4):
                raise ValueError(f"{path}: expected (17, 3|4) keypoints for '{subject}', got {kps.shape}")
            rows = per_subject.setdefault(str(subject), [None] * len(files))
            rows[frame_idx] = kps

    reference = {}
    for subject, rows in per_subject.items():
        xyz = np.full((len(files), 17, 3), np.nan)
        valid = np.zeros((len(files), 17), dtype=bool)
        for f, kps in enumerate(rows):
            if kps is None:
                continue
            xyz[f] = kps[:, :3]
            conf_ok = kps[:, 3] > 0 if kps.shape[-1] == 4 else np.ones(17, dtype=bool)
            valid[f] = conf_ok & np.isfinite(kps[:, :3]).all(axis=-1)
        reference[subject] = (xyz, valid)
    return reference


_NUMPY_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """Unpickler that only rebuilds numpy arrays, so a data file cannot run code."""

    def find_class(self, module, name):
        if (module, name) not in _NUMPY_GLOBALS:
            raise pickle.UnpicklingError(f"Refusing to load '{module}.{name}' from a pose3d file")
        try:
            return getattr(importlib.import_module(module.replace("numpy.core", "numpy._core")), name)
        except ImportError:
            return getattr(importlib.import_module(module), name)


def _load_npy_dict(path: Path) -> dict:
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            _, _, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            _, _, dtype = np.lib.format.read_array_header_2_0(f)
        if not dtype.hasobject:
            raise ValueError(f"{path}: expected a pickled dict of keypoints per subject")
        obj = _NumpyOnlyUnpickler(f).load()
    if isinstance(obj, np.ndarray) and obj.dtype == object and obj.shape == ():
        obj = obj.item()
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: expected a dict {{subject: keypoints}}, got {type(obj).__name__}")
    return obj
