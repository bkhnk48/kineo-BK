# -----------------------------------------------------------------------------
# Kineo
# Copyright (c) Ecole Centrale de Lyon, CNRS, University Claude Bernard Lyon 1,
# and INSA Lyon. All rights reserved.
#
# Use of this software is strictly for research and evaluation purposes only.
# Commercial use or distribution without prior written consent is prohibited.
# Contact: guillaume.lavoue@enise.ec-lyon.fr
# -----------------------------------------------------------------------------
"""
Saves the triangulated 3D keypoints of a run as one .npz, next to the cameras that produced them.

Arrays (T frames, P subjects, J joints, V views; NaN where a subject has no 3D at a frame):
  frame_ids            (T,)        frame index in the global time reference
  subject_ids          (P,)        Kineo subject ids
  keypoints_3d_world   (T,P,J,3)   Kineo world frame, Kineo units
  scores               (T,P,J)
  valid                (T,P)       subject has 3D at that frame
  keypoints_3d_ref_cam (T,P,J,3)   frame of the reference camera (first view), Kineo units
  metric_scale         ()          GT-free scale from GVHMR depth (NaN if the hmr4d_results_*.pt files are missing):
                                   median over frames, views and subjects of z_gvhmr * (f_kineo / f_gvhmr) / z_kineo
  keypoints_3d_ref_cam_metric (T,P,J,3)  metric_scale * keypoints_3d_ref_cam, meters
  view_ids, camera_names (V,), R (V,3,3), t (V,3) world -> camera, K (V,3,3), dist (V,D), distortion_model (V,),
  resolution_hw (V,2), subject_track_map (V,P): GVHMR track of each Kineo subject in each view ("" if none),
  reference_view_id, reference_camera, skip_unobserved, subject_association, keypoints_format, time_offsets_s (V,),
  track_association_files (V,): track-assoc file each view's ids came from ("" for the reference view or the "map" mode)
GVHMR frames are taken to be the global frames, which holds when --target-fps is the videos' frame rate.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from kineo.pipeline.pipeline import Annotations, Pipeline, PipelineStage, ViewInput
from kineo.pipeline.stages.gvhmr_keypoints_load import GVHMRKeypointsLoadStage, _to_container


@dataclass(frozen=True)
class Pose3DNpzExportRuntimeConfig:
    output_path_template: str = "./outputs/pose3d/{sequence_name}.npz"
    keypoints_3d_key: str = "keypoints_3d"
    cameras_extrinsics_key: str = "cameras_extrinsics"
    cameras_intrinsics_key: str = "cameras_intrinsics"
    cameras_temporal_key: str = "cameras_temporal"
    reference_view_id: str = "view_0"
    gvhmr_metric_scale: bool = True


class Pose3DNpzExportStage(PipelineStage[Pose3DNpzExportRuntimeConfig]):
    def __init__(
        self,
        name: str,
        order: int,
        runtime_cfg: Pose3DNpzExportRuntimeConfig,
        dynamic_runtime_cfg: dict[str, Pose3DNpzExportRuntimeConfig] | None = None,
    ):
        super().__init__(name=name, order=order, runtime_cfg=runtime_cfg, dynamic_runtime_cfg=dynamic_runtime_cfg)

    def forward(
        self,
        sequence_name: str,
        pipeline: Pipeline,
        views: list[ViewInput],
        annotations: dict[str, Annotations],
        gt_annotations: dict[str, Annotations],
        runtime_cfg: Pose3DNpzExportRuntimeConfig,
    ):
        kp3d = annotations.get(runtime_cfg.keypoints_3d_key)
        if kp3d is None:
            raise ValueError(f"Annotations '{runtime_cfg.keypoints_3d_key}' not found")
        kps = list(kp3d)
        frame_ids = np.array(sorted({int(a.frame_idx) for a in kps}), dtype=np.int64)
        subject_ids = sorted({a.subject_id for a in kps})
        n_joints = int(kps[0].xyz.shape[0]) if kps else 0
        T, P = len(frame_ids), len(subject_ids)
        row = {f: i for i, f in enumerate(frame_ids.tolist())}
        X = np.full((T, P, n_joints, 3), np.nan, np.float32)
        S = np.zeros((T, P, n_joints), np.float32)
        for a in kps:
            i, p = row[int(a.frame_idx)], subject_ids.index(a.subject_id)
            X[i, p] = a.xyz.detach().cpu().numpy()
            S[i, p] = a.scores.detach().cpu().numpy()
        valid = np.isfinite(X).all(axis=(2, 3))

        view_ids = [v["view_id"] for v in views]
        gvhmr_stage = next((s for s in pipeline.stages if isinstance(s, GVHMRKeypointsLoadStage)), None)
        gvhmr_cfg = gvhmr_stage.runtime_cfg if gvhmr_stage is not None else None
        view_dirs = (_to_container(gvhmr_cfg.view_dirs) or {}) if gvhmr_cfg is not None else {}
        # ids as the load stage resolved them (subject_id_map or Hungarian association)
        subject_map = getattr(gvhmr_stage, "resolved_subject_id_map", None) or (
            (_to_container(gvhmr_cfg.subject_id_map) or {}) if gvhmr_cfg is not None else {}
        )
        camera_names = [Path(view_dirs[v]).name if v in view_dirs else v for v in view_ids]

        extr = {a.view_id: a for a in annotations[runtime_cfg.cameras_extrinsics_key]}
        intr = {a.view_id: a for a in annotations[runtime_cfg.cameras_intrinsics_key]}
        R = np.stack([extr[v].R.cpu().numpy() for v in view_ids]).astype(np.float64)
        t = np.stack([extr[v].t.cpu().numpy() for v in view_ids]).astype(np.float64)
        K = np.stack([intr[v].K.cpu().numpy() for v in view_ids]).astype(np.float64)
        n_dist = max(int(intr[v].distortion_coefficients.numel()) for v in view_ids)
        dist = np.zeros((len(view_ids), n_dist))
        for i, v in enumerate(view_ids):
            d = intr[v].distortion_coefficients.cpu().numpy().ravel()
            dist[i, : len(d)] = d
        temporal = annotations.get(runtime_cfg.cameras_temporal_key)
        offsets = {a.view_id: float(a.time_offset) for a in temporal} if temporal is not None else {}

        ref = view_ids.index(runtime_cfg.reference_view_id)
        X_ref = X.astype(np.float64) @ R[ref].T + t[ref]

        # GVHMR track behind each Kineo subject: subject_id_map[view][gvhmr id] = kineo id (identity when absent)
        track_map = np.full((len(view_ids), P), "", dtype=object)
        for vi, v in enumerate(view_ids):
            if v not in view_dirs:
                continue
            for f in sorted(Path(view_dirs[v]).glob("keypoints_2d_*.npz")):
                gp = f.stem[len("keypoints_2d_"):]
                kid = subject_map.get(v, {}).get(gp, gp)
                if kid in subject_ids:
                    track_map[vi, subject_ids.index(kid)] = gp

        scale = np.nan
        if runtime_cfg.gvhmr_metric_scale:
            scale = _gvhmr_depth_scale(X, frame_ids, subject_ids, view_ids, view_dirs, track_map, R, t, K)

        out = runtime_cfg.output_path_template.format(sequence_name=sequence_name)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        np.savez_compressed(
            out,
            frame_ids=frame_ids,
            subject_ids=np.array(subject_ids),
            keypoints_3d_world=X,
            scores=S,
            valid=valid,
            keypoints_3d_ref_cam=X_ref.astype(np.float32),
            metric_scale=np.float64(scale),
            keypoints_3d_ref_cam_metric=(scale * X_ref).astype(np.float32),
            view_ids=np.array(view_ids),
            camera_names=np.array(camera_names),
            R=R, t=t, K=K, dist=dist,
            distortion_model=np.array([intr[v].distortion_model.value for v in view_ids]),
            resolution_hw=np.array([intr[v].resolution_hw for v in view_ids], dtype=np.int64),
            subject_track_map=track_map.astype(str),
            reference_view_id=np.array(runtime_cfg.reference_view_id),
            reference_camera=np.array(camera_names[ref]),
            skip_unobserved=np.array(bool(gvhmr_cfg.skip_unobserved) if gvhmr_cfg is not None else False),
            subject_association=np.array(
                str(getattr(gvhmr_stage, "resolved_subject_association", gvhmr_cfg.subject_association))
                if gvhmr_cfg is not None
                else ""
            ),
            track_association_files=np.array(
                [str(getattr(gvhmr_stage, "association_files", {}).get(v, "")) for v in view_ids], dtype=str
            ),
            keypoints_format=np.array(kps[0].format if kps else ""),
            time_offsets_s=np.array([offsets.get(v, 0.0) for v in view_ids]),
        )
        print(f"Pose3D npz saved to {out} ({T} frames, {P} subjects, metric scale {scale:.4g})")


def _gvhmr_depth_scale(X, frame_ids, subject_ids, view_ids, view_dirs, track_map, R, t, K) -> float:
    ratios = []
    root = np.nanmean(X[:, :, [11, 12]].astype(np.float64), axis=2)  # hip midpoint (COCO 11, 12), (T, P, 3)
    for vi, v in enumerate(view_ids):
        if v not in view_dirs:
            continue
        for p, gp in enumerate(track_map[vi]):
            f = Path(view_dirs[v]) / f"hmr4d_results_{gp}.pt"
            if not gp or not f.exists():
                continue
            r = torch.load(f, map_location="cpu", weights_only=True)
            zg = r["smpl_params_incam"]["transl"][:, 2].double().numpy()
            fg = float(r["K_fullimg"][0, 0, 0])
            gframes = r["frame_ids"].numpy() if "frame_ids" in r else np.arange(len(zg))
            gidx = {int(fr): i for i, fr in enumerate(gframes)}
            zk = (root[:, p] @ R[vi].T + t[vi])[:, 2]
            for i, fr in enumerate(frame_ids.tolist()):
                if fr in gidx and np.isfinite(zk[i]) and zk[i] > 0:
                    ratios.append(zg[gidx[fr]] * (K[vi, 0, 0] / fg) / zk[i])
    return float(np.median(ratios)) if ratios else float("nan")
