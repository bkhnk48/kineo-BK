"""
Initialize the camera extrinsics from GVHMR's own 3D results, without ground truth.

GVHMR estimates, for every tracked person and frame, the body orientation and
position in the frame of the camera that filmed it
(``smpl_params_incam``: ``global_orient``, ``transl``). When the same person is
seen by two cameras at the same time, the two estimates differ only by the
relative pose of the cameras::

    R_v(t) = R_rel @ R_ref(t)          X_v(t) = R_rel @ X_ref(t) + t_rel

so every matched person and frame votes for (R_rel, t_rel). This stage takes
the chordal mean of the per-frame rotations (frames far from the first mean are
dropped once) and the median of the translations, for every view against the
reference view, which becomes the world frame.

This replaces the epipolar (essential matrix) initialization of
sfm_camera_extrinsics_initialization, which, with two views and noisy 2D
keypoints, can start bundle adjustment far from the right cameras. Needs the
GVHMR keypoints load stage (folders, cross-view ids) and the
hmr4d_results_<person>.pt files of every view (split from gvhmr_results.pkl by
that stage). The translation is in GVHMR's depth units, consistent with the
GVHMR default focal length used as initial intrinsics; the global scale is set
later anyway.

The body root is taken as ``transl + R(t) @ root_offset``, ``root_offset``
being the rest position of the SMPL-X pelvis (approximate, the shape is ignored).

``kineo-offline --gvhmr-camera-init`` puts this stage in place of the SfM
initialization and makes bundle adjustment keep the camera rotations and leave
out lens distortion: with two cameras, a free rotation and distortion let
bundle adjustment drift from a good start (on Harmony4D 001_mma5 cam19+cam20
the start is within 4 degrees of the true relative rotation).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from kineo.annotations import (
    Annotations,
    CameraExtrinsicsAnnotation,
    CameraExtrinsicsAnnotations,
    CameraExtrinsicsAnnotationsMetadata,
)
from kineo.datasets.keypoints_sequence_dataset import ViewInput
from kineo.io.gvhmr_bundle import PERSON_FILE_TEMPLATE
from kineo.pipeline.pipeline import Pipeline, PipelineStage
from kineo.pipeline.stages.gvhmr_keypoints_load import GVHMRKeypointsLoadStage, _to_container


@dataclass
class GVHMRCameraExtrinsicsInitializationRuntimeConfig:
    # View whose camera frame becomes the world frame.
    reference_view: str = "view_0"
    # Approximate rest position of the SMPL-X neutral pelvis, in meters.
    root_offset: list[float] = field(default_factory=lambda: [0.0031, -0.3514, 0.0120])
    # Frames whose rotation is further than max(outlier_factor * median, outlier_min_deg)
    # from the first mean are dropped before the final mean.
    outlier_factor: float = 2.0
    outlier_min_deg: float = 10.0
    # Only frames where GVHMR's tracker observed both people.
    observed_only: bool = True
    min_frames: int = 10


class GVHMRCameraExtrinsicsInitializationStage(PipelineStage[GVHMRCameraExtrinsicsInitializationRuntimeConfig]):
    def __init__(
        self,
        name: str,
        order: int,
        runtime_cfg: GVHMRCameraExtrinsicsInitializationRuntimeConfig,
        dynamic_runtime_cfg: dict[str, GVHMRCameraExtrinsicsInitializationRuntimeConfig] | None = None,
    ):
        super().__init__(name=name, order=order, runtime_cfg=runtime_cfg, dynamic_runtime_cfg=dynamic_runtime_cfg)

    def forward(
        self,
        sequence_name: str,
        pipeline: Pipeline,
        views: list[ViewInput],
        annotations: dict[str, Annotations],
        gt_annotations: dict[str, Annotations],
        runtime_cfg: GVHMRCameraExtrinsicsInitializationRuntimeConfig,
    ):
        load_stage = next((s for s in pipeline.stages if isinstance(s, GVHMRKeypointsLoadStage)), None)
        if load_stage is None or not hasattr(load_stage, "resolved_subject_id_map"):
            raise ValueError("GVHMR camera initialization needs the GVHMR keypoints load stage to run first.")
        view_dirs = _to_container(load_stage.runtime_cfg.view_dirs) or {}
        id_maps = load_stage.resolved_subject_id_map  # view_id -> {track: subject id}

        ref = runtime_cfg.reference_view
        view_ids = [v["view_id"] for v in views]
        if ref not in view_ids:
            raise ValueError(f"reference_view {ref!r} is not one of the views {view_ids}")
        offset = np.asarray(list(runtime_cfg.root_offset), dtype=np.float64)

        poses = {}
        for view_id in view_ids:
            for track, subject in id_maps.get(view_id, {}).items():
                f = Path(view_dirs[view_id]) / PERSON_FILE_TEMPLATE.format(person=track)
                if f.exists():
                    poses[(view_id, subject)] = _load_incam(f, offset)

        Rts = {ref: np.eye(4)}
        for view_id in view_ids:
            if view_id == ref:
                continue
            subjects = sorted(
                s for (v, s) in poses if v == view_id and (ref, s) in poses
            )
            rels, X_ref, X_v = [], [], []
            for s in subjects:
                R_r, P_r, o_r, f_r = poses[(ref, s)]
                R_v, P_v, o_v, f_v = poses[(view_id, s)]
                common, i_r, i_v = np.intersect1d(f_r, f_v, return_indices=True)
                keep = o_r[i_r] & o_v[i_v] if runtime_cfg.observed_only else np.ones(len(common), bool)
                i_r, i_v = i_r[keep], i_v[keep]
                rels.append(np.einsum("tij,tkj->tik", R_v[i_v], R_r[i_r]))
                X_ref.append(P_r[i_r])
                X_v.append(P_v[i_v])
            n = sum(len(r) for r in rels)
            if n < runtime_cfg.min_frames:
                raise ValueError(
                    f"GVHMR camera initialization: {view_id} and {ref} share {n} frames of the same people "
                    f"(subjects {subjects}), fewer than {runtime_cfg.min_frames}; use sfm_camera_extrinsics_initialization."
                )
            rels, X_ref, X_v = np.concatenate(rels), np.concatenate(X_ref), np.concatenate(X_v)

            R_rel = _chordal_mean(rels)
            dev = _angle_deg(rels, R_rel)
            inliers = dev <= max(runtime_cfg.outlier_factor * np.median(dev), runtime_cfg.outlier_min_deg)
            R_rel = _chordal_mean(rels[inliers])
            dev = _angle_deg(rels[inliers], R_rel)
            t_rel = np.median(X_v[inliers] - X_ref[inliers] @ R_rel.T, axis=0)

            Rt = np.eye(4)
            Rt[:3, :3], Rt[:3, 3] = R_rel, t_rel
            Rts[view_id] = Rt
            axis_angle = np.degrees(np.arccos(np.clip(R_rel[2, 2], -1.0, 1.0)))
            print(
                f"[GVHMR cameras] {view_id} <- {ref}: {int(inliers.sum())}/{len(inliers)} frames of {subjects}, "
                f"rotation spread (median) {np.median(dev):.1f} deg, optical axes {axis_angle:.1f} deg apart, "
                f"baseline {np.linalg.norm(t_rel):.2f} (GVHMR depth units)"
            )

        annotations["cameras_extrinsics"] = CameraExtrinsicsAnnotations(
            metadata=CameraExtrinsicsAnnotationsMetadata(),
            annotations=[
                CameraExtrinsicsAnnotation(
                    view_id=view_id,
                    frame_idx=0,
                    R=torch.as_tensor(Rts[view_id][:3, :3], dtype=torch.float32),
                    t=torch.as_tensor(Rts[view_id][:3, 3], dtype=torch.float32),
                )
                for view_id in view_ids
            ],
        )


def _load_incam(path: Path, root_offset: np.ndarray):
    r = torch.load(path, map_location="cpu", weights_only=True)
    incam = r["smpl_params_incam"]
    R = Rotation.from_rotvec(incam["global_orient"].double().numpy()).as_matrix()
    X = incam["transl"].double().numpy() + R @ root_offset
    n = len(R)
    frames = r["frame_ids"].numpy().astype(np.int64) if "frame_ids" in r else np.arange(n)
    observed = r["observed_mask"].numpy().astype(bool) if "observed_mask" in r else np.ones(n, bool)
    return R, X, observed, frames


def _chordal_mean(Rs: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(Rs.sum(axis=0))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def _angle_deg(Rs: np.ndarray, R: np.ndarray) -> np.ndarray:
    return np.degrees(Rotation.from_matrix(Rs @ R.T).magnitude())
