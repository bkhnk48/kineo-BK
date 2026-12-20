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
       <view_dir>/gvhmr_results.pkl     # optional, GVHMR 3D results of every person
       <view_dir>/hmr4d_results_p0.pt   # optional, GVHMR 3D results of one person

   tracking_results.pt must come from the same GVHMR run as the keypoints
   (same person order and frames); boxes that do not match the keypoints are
   detected and replaced by boxes built from the keypoints.

   A gvhmr_results.pkl bundle is split into hmr4d_results_<person>.pt files
   next to it before anything else (runtime_cfg.split_gvhmr_bundle): files
   already there are kept when they hold the same content, and the run stops
   when they hold another one (results of another GVHMR run).

2. The output folder of the GVHMR demo (single person, saved as "p0")::

       <view_dir>/preprocess/vitpose.pt  # (F, 17, 3)
       <view_dir>/preprocess/bbx.pt      # optional, {"bbx_xyxy": (F, 4), ...}

Produces the "keypoints_2d" and "bboxes_2d" annotations and, when no stage has
provided them yet, initial "cameras_intrinsics" using GVHMR's own default
pinhole guess (focal length = image diagonal), refined later by bundle
adjustment.

Cross-view identities. Calibration needs a given subject id to be the same
person in every view. Modes (runtime_cfg.subject_association):

* "auto" (default): "hungarian" when there are several views, every view has
  GVHMR 3D results (hmr4d_results_*.pt or gvhmr_results.pkl) and no
  subject_id_map is given; "map" otherwise;
* "map": ids are kept as the trackers numbered them, renamed by subject_id_map
  (--gvhmr-subject-map) when given;
* "hungarian": every view is matched to the reference view without ground
  truth, calibration or intrinsics by the shared track-assoc package (the same
  matching AlignFuse, MUC, UncalibPose... read), from GVHMR's own 3D results
  (<view_dir>/hmr4d_results_<person>.pt). Each camera pair is matched once and
  stored in <association_store_dir>/v1/<camA>__<camB>.json (default store:
  <folder holding the camera folders>/track_assoc): if another method or run
  already made that file it is read, otherwise it is computed and written.
  Cameras are named after their folders. Matched tracks take the id of their
  reference-view track; unmatched ones get a "<view_id>_<person>" id of their own.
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
from kineo.io.gvhmr_bundle import PERSON_FILE_TEMPLATE as PERSON_3D_FILE_TEMPLATE
from kineo.io.gvhmr_bundle import find_bundle, split_gvhmr_bundle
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
    # "map" (subject_id_map, or ids as numbered by the trackers), "hungarian"
    # (ground-truth-free matching with the track-assoc package) or "auto"
    # (hungarian when every view has GVHMR 3D results, see the module docstring).
    subject_association: str = "auto"
    # Split each <view_dir>/gvhmr_results.pkl into hmr4d_results_<person>.pt files next to it.
    split_gvhmr_bundle: bool = True
    association_reference_view: str = "view_0"
    # Folder of the track-assoc files (default: <folder holding the camera folders>/track_assoc).
    association_store_dir: str | None = None
    # When an association file was made from other GVHMR results: "error" or "recompute".
    association_on_stale: str = "error"
    # Matching parameters; other values than track-assoc's defaults are stored in another folder.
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

        if runtime_cfg.split_gvhmr_bundle:
            for v in views:
                _split_gvhmr_bundle(Path(view_dirs[v["view_id"]]))

        tracks_per_view = {v["view_id"]: _load_view_tracks(Path(view_dirs[v["view_id"]])) for v in views}
        self.association_files: dict[str, str] = {}

        mode = runtime_cfg.subject_association
        if mode == "auto":
            no_3d = [v for v in tracks_per_view if not _has_gvhmr_3d(Path(view_dirs[v]))]
            if len(tracks_per_view) > 1 and not no_3d and not subject_id_map:
                mode = "hungarian"
                reason = "every view has GVHMR 3D results"
            else:
                mode = "map"
                reason = (
                    "subject_id_map given" if subject_id_map
                    else f"no GVHMR 3D results for {no_3d}" if no_3d
                    else "single view"
                )
            print(f"[GVHMR] Cross-view ids: subject_association auto -> {mode} ({reason})")
        # Read back by later stages (e.g. the pose3d npz export).
        self.resolved_subject_association = mode

        if mode == "hungarian":
            if subject_id_map:
                raise ValueError(
                    "subject_association='hungarian' computes the cross-view ids itself: "
                    "do not also pass subject_id_map (--gvhmr-subject-map)."
                )
            subject_id_map, self.association_files = _hungarian_subject_map(tracks_per_view, view_dirs, runtime_cfg)
        elif mode != "map":
            raise ValueError(f"subject_association must be 'auto', 'map' or 'hungarian', got {mode!r}")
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
        if len(all_subjects) > 1 and mode == "map":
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


def _split_gvhmr_bundle(view_dir: Path):
    """Writes the hmr4d_results_<person>.pt files of <view_dir>/gvhmr_results.pkl that are not there yet."""
    bundle = find_bundle(view_dir)
    if bundle is None:
        return
    try:
        written = split_gvhmr_bundle(bundle, keep_matching=True)
    except FileExistsError as e:
        raise FileExistsError(
            f"{e}. These hmr4d_results files and the bundle come from different GVHMR runs: "
            "keep only one of them in the folder."
        ) from e
    except OSError as e:
        # track-assoc reads the bundle itself, so the association still works without the split files
        print(f"[GVHMR] Warning: could not split {bundle} ({e}); its hmr4d_results files are missing.")
        return
    if written:
        print(f"[GVHMR] Split {bundle} into {', '.join(p.name for p in written)}")
    else:
        print(f"[GVHMR] {bundle}: hmr4d_results files already split")


def _has_gvhmr_3d(view_dir: Path) -> bool:
    return find_bundle(view_dir) is not None or any(view_dir.glob(PERSON_3D_FILE_TEMPLATE.format(person="*")))


def _hungarian_subject_map(
    tracks_per_view: dict[str, list[_PersonTrack]],
    view_dirs: dict[str, str],
    cfg: GVHMRKeypointsLoadRuntimeConfig,
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """Cross-view ids from the shared track-assoc files; also returns view_id -> association file."""
    try:
        from track_assoc import AssociationParams, get_or_create
    except ImportError as e:
        raise ImportError(
            "subject_association='hungarian' needs the track-assoc package: it is declared in pyproject.toml, "
            "run `pixi install`."
        ) from e

    ref = cfg.association_reference_view
    if ref not in tracks_per_view:
        raise ValueError(f"association_reference_view {ref!r} is not one of the views {list(tracks_per_view)}")
    cameras = {view_id: Path(view_dirs[view_id]).name for view_id in tracks_per_view}
    if len(set(cameras.values())) != len(cameras):
        raise ValueError(f"track-assoc names cameras after their folders, which must differ: {cameras}")
    params = AssociationParams(
        min_overlap_frames=int(cfg.association_min_overlap_frames),
        max_cost_deg=float(cfg.association_max_cost_deg),
        weight_rot=float(cfg.association_weight_rot),
        weight_pose=float(cfg.association_weight_pose),
    )

    ref_cam = cameras[ref]
    ref_ids = {t.local_id for t in tracks_per_view[ref]}
    subject_map: dict[str, dict[str, str]] = {ref: {i: i for i in sorted(ref_ids)}}
    files: dict[str, str] = {}
    for view_id, tracks in tracks_per_view.items():
        if view_id == ref:
            continue
        cam = cameras[view_id]
        assoc = get_or_create(
            {ref_cam: view_dirs[ref], cam: view_dirs[view_id]},
            cfg.association_store_dir,
            params=params,
            on_stale=cfg.association_on_stale,
        )
        files[view_id] = str(assoc.path)
        to_ref = assoc.match(cam, ref_cam)
        subject_map[view_id] = {t.local_id: to_ref.get(t.local_id, f"{view_id}_{t.local_id}") for t in tracks}

        print(
            f"[GVHMR] Track association {view_id} ({cam}) -> {ref} ({ref_cam}): "
            f"{'computed and written to' if assoc.created else 'read from'} {assoc.path}"
        )
        for s in assoc.subjects.values():
            print(
                f"[GVHMR]   {ref_cam}:{s['tracks'][ref_cam]} <-> {cam}:{s['tracks'][cam]}: cost {s['cost_deg']:.1f} deg "
                f"(c_rot {s['c_rot_deg']:.1f}, c_pose {s['c_pose_deg']:.1f}, {s['overlap_frames']} frames)"
            )
        unmatched = [t.local_id for t in tracks if t.local_id not in to_ref]
        if unmatched:
            print(f"[GVHMR]   {view_id}: no match for {unmatched}, kept as separate subject(s).")
        unknown = sorted(set(to_ref.values()) - ref_ids) + sorted(
            set(to_ref) - {t.local_id for t in tracks}
        )
        if unknown:
            print(
                f"[GVHMR] Warning: the association matches track(s) {unknown} that have no 2D keypoints here: "
                "the keypoints and the hmr4d_results files do not list the same tracks."
            )
    return subject_map, files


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
