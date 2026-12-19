"""
Load 2D keypoints inferred offline by GVHMR (ViTPose, COCO-17) for every view.

This stage replaces the GPU-only detection stages of the offline demo
(SAM2 bounding boxes, MoGe intrinsics and NLF keypoints) so that the rest of
the pipeline (calibration, bundle adjustment, triangulation) can run on
precomputed GVHMR results, including on a machine without an NVIDIA GPU.

Each view needs its own folder. Two layouts are supported:

1. One file per tracked person (multi-person export)::

       <view_dir>/keypoints_2d_p0.npz   # keypoints (F, 17, 3) = [x, y, score]
       <view_dir>/keypoints_2d_p1.npz   # frame_ids (F,), observed_mask (F,)
       <view_dir>/tracking_results.pt   # optional, {"p0": {"bbx_xyxy": (F, 4), ...}, ...}

   tracking_results.pt must come from the same GVHMR run as the keypoints
   (same person order and frames); boxes that do not match the keypoints are
   detected and replaced by boxes built from the keypoints.

2. The output folder of the GVHMR demo (single person, saved as "p0")::

       <view_dir>/preprocess/vitpose.pt  # (F, 17, 3)
       <view_dir>/preprocess/bbx.pt      # optional, {"bbx_xyxy": (F, 4), ...}

Produces the "keypoints_2d" and "bboxes_2d" annotations and, when no stage has
provided them yet, initial "cameras_intrinsics" using GVHMR's own default
pinhole guess (focal length = image diagonal), refined later by bundle
adjustment.

Cross-view identities. Calibration needs a given subject id to be the same
person in every view. Two modes (runtime_cfg.subject_association):

* "map": ids are kept as the trackers numbered them, renamed by subject_id_map
  (--gvhmr-subject-map) when given;
* "hungarian": every view is matched to the reference view without ground
  truth, calibration or intrinsics, from GVHMR's own 3D results
  (<view_dir>/hmr4d_results_<person>.pt, smpl_params_incam). For two tracks of
  the same person seen by two static cameras:
    - G_ref(t) G_other(t)^T, G = global_orient (body -> camera), is the constant
      camera-to-camera rotation, whereas for two different people it drifts as
      they turn independently: c_rot = median angle to the chordal mean;
    - the local joint rotations (body_pose) do not depend on the viewpoint:
      c_pose = median geodesic angle between them.
  cost = weighted mean of c_rot and c_pose (degrees) over the frames both tracks
  observed; scipy's linear_sum_assignment picks the matching, and a pair costing
  more than association_max_cost_deg is left unmatched (bystander, wrong track).
  Matched tracks take the id of their reference-view track; unmatched ones get a
  "<view_id>_<person>" id of their own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf

from kineo.annotations import (
    Annotations,
    BBox2DAnnotation,
    BBox2DAnnotations,
    BBox2DAnnotationsMetadata,
    CameraDistortionModel,
    CameraIntrinsicsAnnotation,
    CameraIntrinsicsAnnotations,
    CameraIntrinsicsAnnotationsMetadata,
    COCO_17_KEYPOINTS_FORMAT,
    Keypoints2DAnnotation,
    Keypoints2DAnnotations,
    Keypoints2DAnnotationsMetadata,
)
from kineo.datasets.keypoints_sequence_dataset import ViewInput
from kineo.pipeline.pipeline import Pipeline, PipelineStage

PERSON_FILE_PREFIX = "keypoints_2d_"
TRACKING_FILE = "tracking_results.pt"
GVHMR_DEMO_KEYPOINTS_FILE = Path("preprocess") / "vitpose.pt"
GVHMR_DEMO_BBOX_FILE = Path("preprocess") / "bbx.pt"


@dataclass
class GVHMRKeypointsLoadRuntimeConfig:
    # view_id -> folder holding the GVHMR results of that view
    view_dirs: dict[str, str] = field(default_factory=dict)
    # Optional renaming of the per-view person ids so that the same person has
    # the same id in every view, e.g. {"view_1": {"p0": "p1", "p1": "p0"}}.
    subject_id_map: dict[str, dict[str, str]] | None = None
    # "map" (subject_id_map, or ids as numbered by the trackers) or "hungarian"
    # (ground-truth-free matching to the reference view, see the module docstring).
    subject_association: str = "map"
    association_reference_view: str = "view_0"
    association_min_overlap_frames: int = 30
    association_max_cost_deg: float = 25.0
    association_weight_rot: float = 1.0
    association_weight_pose: float = 1.0
    # Drop frames where the tracker did not actually observe the person.
    skip_unobserved: bool = True
    # Keypoints scoring below this are ignored when building a bbox from keypoints.
    bbox_keypoint_min_score: float = 0.3
    # Relative margin added around a bbox built from keypoints.
    bbox_margin: float = 0.1
    # Provide GVHMR's default intrinsics if no previous stage estimated them.
    estimate_intrinsics: bool = True
    # tracking_results.pt / bbx.pt boxes are ignored for a person when, on the
    # median frame, fewer than this fraction of the confident keypoints fall
    # inside them: the boxes then come from another GVHMR run or another person,
    # and boxes are built from the keypoints instead.
    tracking_bbox_min_agreement: float = 0.5


@dataclass
class _PersonTrack:
    local_id: str
    keypoints: torch.Tensor  # (F, 17, 3)
    frame_ids: torch.Tensor  # (F,)
    observed: torch.Tensor  # (F,) bool
    bboxes_xyxy: torch.Tensor | None  # (F_track, 4), indexed by frame id


class GVHMRKeypointsLoadStage(PipelineStage[GVHMRKeypointsLoadRuntimeConfig]):
    def __init__(
        self,
        name: str,
        order: int,
        runtime_cfg: GVHMRKeypointsLoadRuntimeConfig,
        dynamic_runtime_cfg: dict[str, GVHMRKeypointsLoadRuntimeConfig] | None = None,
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
        runtime_cfg: GVHMRKeypointsLoadRuntimeConfig,
    ):
        view_dirs: dict[str, str] = _to_container(runtime_cfg.view_dirs) or {}
        subject_id_map: dict[str, dict[str, str]] = (
            _to_container(runtime_cfg.subject_id_map) or {}
        )

        missing = [v["view_id"] for v in views if v["view_id"] not in view_dirs]
        if missing:
            raise ValueError(
                f"No GVHMR folder configured for view(s) {missing}. "
                "Set runtime_cfg.view_dirs (or pass --gvhmr-dir to kineo-offline)."
            )

        tracks_per_view = {v["view_id"]: _load_view_tracks(Path(view_dirs[v["view_id"]])) for v in views}

        if runtime_cfg.subject_association == "hungarian":
            if subject_id_map:
                raise ValueError(
                    "subject_association='hungarian' computes the cross-view ids itself: "
                    "do not also pass subject_id_map (--gvhmr-subject-map)."
                )
            subject_id_map = _hungarian_subject_map(tracks_per_view, view_dirs, runtime_cfg)
        elif runtime_cfg.subject_association != "map":
            raise ValueError(
                f"subject_association must be 'map' or 'hungarian', got {runtime_cfg.subject_association!r}"
            )
        # Read back by later stages (e.g. the pose3d npz export) to know which track each subject is.
        self.resolved_subject_id_map = {
            view_id: {
                t.local_id: str(subject_id_map.get(view_id, {}).get(t.local_id, t.local_id)) for t in tracks
            }
            for view_id, tracks in tracks_per_view.items()
        }

        keypoints_annotations: list[Keypoints2DAnnotation] = []
        bboxes_annotations: list[BBox2DAnnotation] = []
        subjects_per_view: dict[str, list[str]] = {}

        for view in views:
            view_id = view["view_id"]
            view_dir = Path(view_dirs[view_id])
            n_frames = view["frame_loader"].n_frames
            img_h, img_w = view["frame_loader"].resolution_hw
            id_map = {str(k): str(v) for k, v in subject_id_map.get(view_id, {}).items()}

            tracks = tracks_per_view[view_id]
            subjects_per_view[view_id] = []
            n_kept = n_out_of_range = 0

            for track in tracks:
                subject_id = id_map.get(track.local_id, track.local_id)
                subjects_per_view[view_id].append(subject_id)

                agreement = _tracking_bbox_agreement(track, runtime_cfg.bbox_keypoint_min_score)
                if agreement is not None and agreement < runtime_cfg.tracking_bbox_min_agreement:
                    print(
                        f"[GVHMR] Warning: {view_id} person '{track.local_id}': the tracking boxes "
                        f"contain only {agreement:.0%} of the keypoints on the median frame, so they do "
                        "not belong to these keypoints (other GVHMR run or person order swapped). "
                        "Building the boxes from the keypoints instead."
                    )
                    track.bboxes_xyxy = None

                for i, frame_idx in enumerate(track.frame_ids.tolist()):
                    if runtime_cfg.skip_unobserved and not bool(track.observed[i]):
                        continue
                    if frame_idx < 0 or frame_idx >= n_frames:
                        n_out_of_range += 1
                        continue

                    xy = track.keypoints[i, :, :2].clone()
                    scores = track.keypoints[i, :, 2].clamp(0.0, 1.0)
                    finite = torch.isfinite(xy).all(dim=-1)
                    scores = torch.where(finite, scores, torch.zeros_like(scores))
                    xy = torch.where(finite[:, None], xy, torch.zeros_like(xy))
                    if not bool((scores > 0).any()):
                        continue

                    keypoints_annotations.append(
                        Keypoints2DAnnotation(
                            view_id=view_id,
                            frame_idx=int(frame_idx),
                            subject_id=subject_id,
                            xy=xy,
                            scores=scores,
                            format=COCO_17_KEYPOINTS_FORMAT.name,
                        )
                    )

                    xyxy = _bbox_for_frame(
                        track,
                        frame_idx,
                        xy,
                        scores,
                        min_score=runtime_cfg.bbox_keypoint_min_score,
                        margin=runtime_cfg.bbox_margin,
                        img_hw=(img_h, img_w),
                    )
                    bboxes_annotations.append(
                        BBox2DAnnotation(
                            view_id=view_id,
                            frame_idx=int(frame_idx),
                            subject_id=subject_id,
                            category_id=0,
                            xyxy=xyxy,
                            score=float(scores.mean()),
                        )
                    )
                    n_kept += 1

            print(
                f"[GVHMR] {view_id}: {len(tracks)} person(s) {subjects_per_view[view_id]} "
                f"from {view_dir}, {n_kept} keypoint frames kept"
                + (f", {n_out_of_range} outside the video ignored" if n_out_of_range else "")
            )

        if not keypoints_annotations:
            raise ValueError("No GVHMR keypoints could be loaded for any view.")

        all_subjects = sorted({s for ids in subjects_per_view.values() for s in ids})
        for view_id, ids in subjects_per_view.items():
            absent = [s for s in all_subjects if s not in ids]
            if absent:
                print(f"[GVHMR] Warning: {view_id} has no data for subject(s) {absent}.")
        if len(all_subjects) > 1 and runtime_cfg.subject_association == "map":
            print(
                "[GVHMR] Several people found: calibration assumes that a given id "
                "(e.g. 'p0') is the same person in every view. Use subject_id_map "
                "(--gvhmr-subject-map) if the trackers numbered them differently, or "
                "subject_association='hungarian' (--gvhmr-association hungarian)."
            )

        annotations["keypoints_2d"] = Keypoints2DAnnotations(
            metadata=Keypoints2DAnnotationsMetadata(formats=[COCO_17_KEYPOINTS_FORMAT]),
            annotations=keypoints_annotations,
        )
        annotations["bboxes_2d"] = BBox2DAnnotations(
            metadata=BBox2DAnnotationsMetadata(),
            annotations=bboxes_annotations,
        )

        if runtime_cfg.estimate_intrinsics and "cameras_intrinsics" not in annotations:
            annotations["cameras_intrinsics"] = _gvhmr_default_intrinsics(views)


def _to_container(value):
    if isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=True)
    return value


HMR4D_FILE_TEMPLATE = "hmr4d_results_{}.pt"


def _hungarian_subject_map(
    tracks_per_view: dict[str, list[_PersonTrack]],
    view_dirs: dict[str, str],
    cfg: GVHMRKeypointsLoadRuntimeConfig,
) -> dict[str, dict[str, str]]:
    """Ground-truth-free cross-view ids: every view is matched to the reference view (module docstring)."""
    from scipy.optimize import linear_sum_assignment

    ref = cfg.association_reference_view
    if ref not in tracks_per_view:
        raise ValueError(f"association_reference_view {ref!r} is not one of the views {list(tracks_per_view)}")
    smpl = {
        view_id: {t.local_id: _load_hmr4d_rotations(Path(view_dirs[view_id]), t.local_id) for t in tracks}
        for view_id, tracks in tracks_per_view.items()
    }
    ref_ids = [t.local_id for t in tracks_per_view[ref]]
    subject_map: dict[str, dict[str, str]] = {ref: {i: i for i in ref_ids}}

    for view_id, tracks in tracks_per_view.items():
        if view_id == ref:
            continue
        other_ids = [t.local_id for t in tracks]
        n, m = len(ref_ids), len(other_ids)
        cost = np.full((n, m), np.inf)
        detail = {}
        for a, ra in enumerate(ref_ids):
            for b, ob in enumerate(other_ids):
                c = _association_cost(smpl[ref][ra], smpl[view_id][ob], cfg)
                if c is not None:
                    cost[a, b] = c[0]
                    detail[(ra, ob)] = c
        # Square problem with "unmatched" slots: leaving one side of a pair unmatched costs
        # max_cost / 2, so a pair is kept only when it costs less than max_cost.
        big = 1e6
        half = cfg.association_max_cost_deg / 2.0
        full = np.full((n + m, m + n), big)
        full[:n, :m] = np.where(np.isfinite(cost), cost, big)
        full[np.arange(n), m + np.arange(n)] = half
        full[n + np.arange(m), np.arange(m)] = half
        full[n:, m:] = 0.0
        rows, cols = linear_sum_assignment(full)

        view_map = {ob: f"{view_id}_{ob}" for ob in other_ids}
        for r, c in zip(rows, cols):
            if r < n and c < m and np.isfinite(cost[r, c]) and cost[r, c] < cfg.association_max_cost_deg:
                view_map[other_ids[c]] = ref_ids[r]
        subject_map[view_id] = view_map

        print(f"[GVHMR] Hungarian association {view_id} -> {ref} (cost = weighted mean of c_rot, c_pose, degrees):")
        for (ra, ob), (c, c_rot, c_pose, n_frames) in sorted(detail.items()):
            chosen = " <- matched" if view_map[ob] == ra else ""
            print(
                f"[GVHMR]   {ref}:{ra} vs {view_id}:{ob}: cost {c:5.1f} "
                f"(c_rot {c_rot:5.1f}, c_pose {c_pose:5.1f}, {n_frames} frames){chosen}"
            )
        unmatched = [ob for ob, s in view_map.items() if s not in ref_ids]
        if unmatched:
            print(f"[GVHMR]   {view_id}: no match for {unmatched}, kept as separate subject(s).")
    return subject_map


def _load_hmr4d_rotations(view_dir: Path, local_id: str) -> dict:
    path = view_dir / HMR4D_FILE_TEMPLATE.format(local_id)
    if not path.exists():
        raise FileNotFoundError(
            f"subject_association='hungarian' needs GVHMR's 3D results next to the keypoints: {path} is missing."
        )
    r = _torch_load(path)
    params = r["smpl_params_incam"]
    global_orient = np.asarray(params["global_orient"], dtype=np.float64).reshape(-1, 3)
    body_pose = np.asarray(params["body_pose"], dtype=np.float64).reshape(global_orient.shape[0], -1, 3)
    n = global_orient.shape[0]
    frame_ids = np.asarray(r["frame_ids"], dtype=np.int64).reshape(-1) if "frame_ids" in r else np.arange(n)
    observed = np.asarray(r["observed_mask"], dtype=bool).reshape(-1) if "observed_mask" in r else np.ones(n, bool)
    return {"frame_ids": frame_ids, "observed": observed, "global_orient": global_orient, "body_pose": body_pose}


def _association_cost(a: dict, b: dict, cfg: GVHMRKeypointsLoadRuntimeConfig):
    """(cost, c_rot, c_pose, n_frames) over the frames both tracks observed, or None if too few."""
    from scipy.spatial.transform import Rotation

    ia = {int(f): i for i, f in enumerate(a["frame_ids"]) if a["observed"][i]}
    ib = {int(f): i for i, f in enumerate(b["frame_ids"]) if b["observed"][i]}
    common = sorted(set(ia) & set(ib))
    if len(common) < cfg.association_min_overlap_frames:
        return None
    ra = [ia[f] for f in common]
    rb = [ib[f] for f in common]

    # Implied rotation between the two cameras; constant over time for the same person.
    rel = Rotation.from_rotvec(a["global_orient"][ra]) * Rotation.from_rotvec(b["global_orient"][rb]).inv()
    c_rot = float(np.degrees(np.median((rel.mean().inv() * rel).magnitude())))

    pa = Rotation.from_rotvec(a["body_pose"][ra].reshape(-1, 3))
    pb = Rotation.from_rotvec(b["body_pose"][rb].reshape(-1, 3))
    c_pose = float(np.degrees(np.median((pa.inv() * pb).magnitude())))

    w_rot, w_pose = cfg.association_weight_rot, cfg.association_weight_pose
    cost = (w_rot * c_rot + w_pose * c_pose) / max(w_rot + w_pose, 1e-9)
    return cost, c_rot, c_pose, len(common)


def _load_view_tracks(view_dir: Path) -> list[_PersonTrack]:
    if not view_dir.is_dir():
        raise FileNotFoundError(f"GVHMR folder not found: {view_dir}")

    person_files = sorted(view_dir.glob(f"{PERSON_FILE_PREFIX}*.npz"))
    if person_files:
        tracking = _torch_load(view_dir / TRACKING_FILE) if (view_dir / TRACKING_FILE).exists() else {}
        tracks = []
        for person_file in person_files:
            local_id = person_file.stem[len(PERSON_FILE_PREFIX):]
            with np.load(person_file, allow_pickle=False) as data:
                if "keypoints" not in data.files:
                    raise ValueError(f"{person_file} has no 'keypoints' array (found {data.files}).")
                keypoints = torch.from_numpy(np.asarray(data["keypoints"], dtype=np.float32))
                n = keypoints.shape[0]
                frame_ids = torch.from_numpy(
                    np.asarray(data["frame_ids"], dtype=np.int64)
                    if "frame_ids" in data.files
                    else np.arange(n, dtype=np.int64)
                )
                observed = torch.from_numpy(
                    np.asarray(data["observed_mask"], dtype=bool)
                    if "observed_mask" in data.files
                    else np.ones(n, dtype=bool)
                )
            person_tracking = tracking.get(local_id, {}) if isinstance(tracking, dict) else {}
            tracks.append(
                _make_track(
                    person_file,
                    local_id,
                    keypoints,
                    frame_ids,
                    observed,
                    person_tracking.get("bbx_xyxy"),
                )
            )
        return tracks

    demo_keypoints_file = view_dir / GVHMR_DEMO_KEYPOINTS_FILE
    if demo_keypoints_file.exists():
        keypoints = torch.as_tensor(_torch_load(demo_keypoints_file), dtype=torch.float32)
        bbx_file = view_dir / GVHMR_DEMO_BBOX_FILE
        bboxes = _torch_load(bbx_file).get("bbx_xyxy") if bbx_file.exists() else None
        n = keypoints.shape[0]
        return [
            _make_track(
                demo_keypoints_file,
                "p0",
                keypoints,
                torch.arange(n),
                torch.ones(n, dtype=torch.bool),
                bboxes,
            )
        ]

    raise FileNotFoundError(
        f"No GVHMR keypoints in {view_dir}: expected {PERSON_FILE_PREFIX}<person>.npz "
        f"files or {GVHMR_DEMO_KEYPOINTS_FILE.as_posix()}."
    )


def _make_track(source, local_id, keypoints, frame_ids, observed, bboxes) -> _PersonTrack:
    if keypoints.ndim != 3 or keypoints.shape[1:] != (17, 3):
        raise ValueError(
            f"{source}: expected COCO-17 keypoints of shape (F, 17, 3), got {tuple(keypoints.shape)}."
        )
    if frame_ids.shape[0] != keypoints.shape[0] or observed.shape[0] != keypoints.shape[0]:
        raise ValueError(
            f"{source}: keypoints, frame_ids and observed_mask must have the same length."
        )
    if bboxes is not None:
        bboxes = torch.as_tensor(bboxes, dtype=torch.float32)
        if bboxes.ndim != 2 or bboxes.shape[1] != 4:
            bboxes = None
    return _PersonTrack(local_id, keypoints, frame_ids, observed, bboxes)


def _torch_load(path: Path):
    # weights_only=True only rebuilds tensors and containers: no code is executed.
    return torch.load(path, map_location="cpu", weights_only=True)


def _tracking_bbox_agreement(track: _PersonTrack, min_score: float, margin: float = 0.1) -> float | None:
    """Median fraction of the confident keypoints of a frame that fall inside its tracking box."""
    if track.bboxes_xyxy is None:
        return None
    usable = (track.frame_ids >= 0) & (track.frame_ids < track.bboxes_xyxy.shape[0])
    if not bool(usable.any()):
        return None
    boxes = track.bboxes_xyxy[track.frame_ids[usable]]
    keypoints = track.keypoints[usable]

    valid_box = torch.isfinite(boxes).all(dim=-1) & (boxes[:, 2:] > boxes[:, :2]).all(dim=-1)
    pad = (boxes[:, 2:] - boxes[:, :2]) * margin
    lo, hi = boxes[:, None, :2] - pad[:, None], boxes[:, None, 2:] + pad[:, None]
    xy = keypoints[..., :2]
    confident = (keypoints[..., 2] >= min_score) & torch.isfinite(xy).all(dim=-1)
    inside = ((xy >= lo) & (xy <= hi)).all(dim=-1) & confident

    n_confident = confident.sum(dim=1)
    checked = valid_box & (n_confident > 0)
    if not bool(checked.any()):
        return None
    fraction = inside.sum(dim=1)[checked].float() / n_confident[checked].float()
    return float(fraction.median())


def _bbox_for_frame(
    track: _PersonTrack,
    frame_idx: int,
    xy: torch.Tensor,
    scores: torch.Tensor,
    min_score: float,
    margin: float,
    img_hw: tuple[int, int],
) -> torch.Tensor:
    if track.bboxes_xyxy is not None and frame_idx < track.bboxes_xyxy.shape[0]:
        xyxy = track.bboxes_xyxy[frame_idx]
        if bool(torch.isfinite(xyxy).all()) and bool((xyxy[2:] > xyxy[:2]).all()):
            return xyxy.clone()

    confident = scores >= min_score
    points = xy[confident] if bool(confident.any()) else xy[scores > 0]
    x0, y0 = points.min(dim=0).values
    x1, y1 = points.max(dim=0).values
    pad_x = (x1 - x0) * margin + 1.0
    pad_y = (y1 - y0) * margin + 1.0
    img_h, img_w = img_hw
    return torch.stack(
        [
            (x0 - pad_x).clamp(0, img_w - 1),
            (y0 - pad_y).clamp(0, img_h - 1),
            (x1 + pad_x).clamp(0, img_w - 1),
            (y1 + pad_y).clamp(0, img_h - 1),
        ]
    ).float()


def _gvhmr_default_intrinsics(views: list[ViewInput]) -> CameraIntrinsicsAnnotations:
    """Same guess as GVHMR's estimate_K: focal length = image diagonal, centered principal point."""
    intrinsics = []
    for view in views:
        img_h, img_w = view["frame_loader"].resolution_hw
        focal = float((img_w**2 + img_h**2) ** 0.5)
        K = torch.tensor(
            [[focal, 0.0, img_w / 2.0], [0.0, focal, img_h / 2.0], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        intrinsics.append(
            CameraIntrinsicsAnnotation(
                view_id=view["view_id"],
                frame_idx=0,
                K=K,
                distortion_coefficients=torch.zeros(5),
                distortion_model=CameraDistortionModel.BROWN_CONRADY,
                resolution_hw=(img_h, img_w),
            )
        )
    return CameraIntrinsicsAnnotations(
        metadata=CameraIntrinsicsAnnotationsMetadata(),
        annotations=intrinsics,
    )
