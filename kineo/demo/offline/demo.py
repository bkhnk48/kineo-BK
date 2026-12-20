# -----------------------------------------------------------------------------
# Kineo
# Copyright (c) Ecole Centrale de Lyon, CNRS, University Claude Bernard Lyon 1,
# and INSA Lyon. All rights reserved.
#
# Use of this software is strictly for research and evaluation purposes only.
# Commercial use or distribution without prior written consent is prohibited.
# Contact: guillaume.lavoue@enise.ec-lyon.fr
# -----------------------------------------------------------------------------

import torch
import warnings
warnings.filterwarnings("ignore")

from kineo.pipeline.pipeline import Pipeline
from kineo.datasets.keypoints_sequence_dataset import ViewInput
from kineo.io.frame_sequence_loader import VideoLoader
from kineo.io.audio_loader import VideoAudioLoader
import argparse
import json
from omegaconf import OmegaConf
import os

DEFAULT_CONFIG_FILE = "configs/demo/offline/nlf_single_person_sam2.yaml"
GVHMR_CONFIG_FILE = "configs/demo/offline/gvhmr_keypoints_cpu.yaml"

_STAGES = "kineo.pipeline.stages."
SFM_INIT_STAGE = _STAGES + "sfm_camera_extrinsics_initialization.SfMCameraExtrinsicsInitializationStage"
BUNDLE_ADJUSTMENT_STAGE = _STAGES + "bundle_adjustment.BundleAdjustmentStage"
GVHMR_INIT_MODULE = _STAGES + "gvhmr_camera_extrinsics_initialization."

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

def print_system_info(device: torch.device):
    print(f"Torch version: {torch.__version__}")
    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU Name: {torch.cuda.get_device_name(device)}")
        print(
            f"GPU Memory: {torch.cuda.get_device_properties(device).total_memory / 1024**3:.2f} GB"
        )

def create_views(video_paths: list[str], device: torch.device):
    views = []
    for i, video_path in enumerate(video_paths):
        views.append(
            ViewInput(
                view_id=f"view_{i}",
                frame_loader=VideoLoader(video_path=video_path, device=device),
                audio_loader=VideoAudioLoader(video_path=video_path, device=device),
            )
        )
    return views

def main(
    config_file: str,
    sequence_name: str,
    video_paths: list[str],
    batch_size: int | None = None,
    target_fps: int | None = 50,
    shared_intrinsics: bool = False,
    use_cache: bool = False,
    gvhmr_dir: str | None = None,
    gvhmr_subject_map: str | None = None,
    reference_pose3d_dir: str | None = None,
    reference_subject_map: str | None = None,
    gvhmr_association: str | None = None,
    track_assoc_dir: str | None = None,
    gvhmr_camera_init: bool = False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_system_info(device)

    cfg = OmegaConf.load(config_file)

    if batch_size is not None:
        cfg.batch_size = batch_size

    if target_fps is not None:
        cfg["pipeline"]["stages"]["global_time_resampling"]["runtime_cfg"]["target_fps"] = target_fps

    cfg.shared_intrinsics = shared_intrinsics
    cfg.use_cache = use_cache

    if gvhmr_dir is not None:
        configure_gvhmr_inputs(
            cfg,
            video_paths,
            gvhmr_dir,
            gvhmr_subject_map,
            reference_pose3d_dir,
            reference_subject_map,
            gvhmr_association,
            track_assoc_dir,
        )
        if gvhmr_camera_init:
            use_gvhmr_camera_init(cfg)

    pipeline = Pipeline.build_pipeline_from_config(cfg, device)

    views = create_views(video_paths, device)

    _ = pipeline.run(
        sequence_name=sequence_name,
        views=views,
        annotations={},
        gt_annotations={}
    )


def configure_gvhmr_inputs(
    cfg,
    video_paths: list[str],
    gvhmr_dir: str,
    gvhmr_subject_map: str | None,
    reference_pose3d_dir: str | None,
    reference_subject_map: str | None,
    gvhmr_association: str | None = None,
    track_assoc_dir: str | None = None,
):
    """Point the GVHMR stages of the config at the per-video GVHMR results."""
    stages = cfg.pipeline.stages
    if "gvhmr_keypoints_load" not in stages:
        raise ValueError(
            "--gvhmr-dir needs a config with a gvhmr_keypoints_load stage, "
            f"e.g. {GVHMR_CONFIG_FILE}"
        )

    # One folder per video, named after the video file: <gvhmr_dir>/<video stem>/
    view_dirs = {}
    stem_to_view_id = {}
    for i, video_path in enumerate(video_paths):
        stem = os.path.splitext(os.path.basename(video_path))[0]
        view_id = f"view_{i}"
        view_dir = os.path.join(gvhmr_dir, stem)
        if not os.path.isdir(view_dir):
            raise FileNotFoundError(
                f"No GVHMR results for video '{video_path}': expected the folder {view_dir} "
                "(one folder per video, named after the video file)."
            )
        view_dirs[view_id] = view_dir
        stem_to_view_id[stem] = view_id
        print(f"{view_id}: {video_path} <- {view_dir}")

    load_cfg = stages.gvhmr_keypoints_load.runtime_cfg
    load_cfg.view_dirs = view_dirs
    if gvhmr_association is not None:
        load_cfg.subject_association = gvhmr_association
    if track_assoc_dir is not None:
        load_cfg.association_store_dir = track_assoc_dir

    if gvhmr_subject_map is not None:
        per_video = _read_json(gvhmr_subject_map)
        unknown = [stem for stem in per_video if stem not in stem_to_view_id]
        if unknown:
            raise ValueError(f"{gvhmr_subject_map}: unknown video(s) {unknown}, expected {list(stem_to_view_id)}")
        load_cfg.subject_id_map = {stem_to_view_id[stem]: m for stem, m in per_video.items()}

    if reference_pose3d_dir is not None:
        if "reference_scale_estimation" not in stages:
            raise ValueError("--reference-pose3d-dir needs a config with a reference_scale_estimation stage")
        scale_cfg = stages.reference_scale_estimation.runtime_cfg
        scale_cfg.pose3d_dir = reference_pose3d_dir
        if reference_subject_map is not None:
            scale_cfg.subject_id_map = _read_json(reference_subject_map)
    elif stages.get("reference_scale_estimation") is not None:
        fallback = cfg.get("smpl_global_scale_estimation_fallback")
        if fallback is not None and os.path.exists(fallback.smpl_model_path):
            print("No --reference-pose3d-dir: estimating the metric scale with the SMPL body model.")
            stages.reference_scale_estimation = fallback
        else:
            print(
                "Warning: no --reference-pose3d-dir and no SMPL model, the reconstruction "
                "keeps an arbitrary scale (not in meters)."
            )
            stages.reference_scale_estimation = None
            stages.global_scale_application = None


def use_gvhmr_camera_init(cfg):
    """--gvhmr-camera-init: cameras initialized from GVHMR's 3D results instead of SfM on the 2D keypoints;
    bundle adjustment then keeps their rotations and leaves out lens distortion."""
    stages = cfg.pipeline.stages
    sfm_keys = [k for k, s in stages.items() if s is not None and s.get("_target_") == SFM_INIT_STAGE]
    if not sfm_keys:
        raise ValueError("--gvhmr-camera-init needs a config with an SfM camera extrinsics initialization stage.")
    order = stages[sfm_keys[0]].order
    for key in sfm_keys:
        stages[key] = None
    stages.gvhmr_camera_extrinsics_initialization = {
        "_target_": GVHMR_INIT_MODULE + "GVHMRCameraExtrinsicsInitializationStage",
        "name": "GVHMR Camera Extrinsics Initialization",
        "order": order,
        "runtime_cfg": {"_target_": GVHMR_INIT_MODULE + "GVHMRCameraExtrinsicsInitializationRuntimeConfig"},
    }

    ba_keys = [k for k, s in stages.items() if s is not None and s.get("_target_") == BUNDLE_ADJUSTMENT_STAGE]
    for key in ba_keys:
        stages[key].runtime_cfg.optimize_rotation = False
        stages[key].runtime_cfg.optimize_distortion_coefficients = False
    print(
        f"--gvhmr-camera-init: cameras initialized from GVHMR's 3D results (in place of {', '.join(sfm_keys)}); "
        f"rotations kept and no lens distortion in {', '.join(ba_keys) or 'no bundle adjustment stage'}."
    )


def _read_json(path: str):
    # utf-8-sig also accepts the BOM that Windows editors and PowerShell often write
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def expand_video_inputs(paths: list[str]) -> list[str]:
    """Expand a single directory into a list of video files."""
    if len(paths) == 1 and os.path.isdir(paths[0]):
        root = paths[0]
        exts = {".mp4", ".mov", ".avi", ".mkv"}
        files = [
            os.path.join(root, f)
            for f in sorted(os.listdir(root))
            if os.path.splitext(f)[1].lower() in exts
        ]
        if not files:
            raise ValueError(f"No video files found in directory: {root}")
        return files
    return paths

def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config-file",
        type=str,
        default=None,
        help=f"Defaults to {DEFAULT_CONFIG_FILE}, or {GVHMR_CONFIG_FILE} with --gvhmr-dir.",
    )
    parser.add_argument("--sequence-name", type=str, default="offline_demo")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--target-fps", type=int, default=None)
    parser.add_argument("--shared-intrinsics", action="store_true", default=False)
    parser.add_argument("--use-cache", action="store_true", default=False)
    parser.add_argument(
        "--gvhmr-dir",
        type=str,
        default=None,
        help="Use 2D keypoints inferred by GVHMR instead of SAM2 + NLF (runs on CPU). "
        "Folder holding one sub-folder per video, named after the video file, with "
        "keypoints_2d_p*.npz (+ optional gvhmr_results.pkl or hmr4d_results_p*.pt, and tracking_results.pt) "
        "or a GVHMR demo output. A gvhmr_results.pkl is split into hmr4d_results_p*.pt next to it.",
    )
    parser.add_argument(
        "--gvhmr-subject-map",
        type=str,
        default=None,
        help='JSON file renaming person ids per video so they match across views, e.g. {"cam02": {"p0": "p1", "p1": "p0"}}.',
    )
    parser.add_argument(
        "--gvhmr-association",
        choices=["auto", "map", "hungarian"],
        default=None,
        help="How person ids are matched across views: 'map' keeps the tracker ids (renamed by --gvhmr-subject-map), "
        "'hungarian' matches every view to the first one without ground truth with the shared track-assoc package, "
        "from GVHMR's hmr4d_results_<person>.pt (reads or writes <gvhmr-dir>/track_assoc/v1/<camA>__<camB>.json), "
        "'auto' picks 'hungarian' when every video folder has GVHMR 3D results (gvhmr_results.pkl or "
        "hmr4d_results_*.pt) and no --gvhmr-subject-map is given. Defaults to the config's subject_association.",
    )
    parser.add_argument(
        "--track-assoc-dir",
        type=str,
        default=None,
        help="Folder of the shared track-assoc files used by --gvhmr-association hungarian "
        "(default: <gvhmr-dir>/track_assoc).",
    )
    parser.add_argument(
        "--reference-pose3d-dir",
        type=str,
        default=None,
        help="Folder of reference COCO-17 3D keypoints of the same people in meters, e.g. ground truth (one .npy per frame, {subject: (17, 3|4)}), used to set the metric scale.",
    )
    parser.add_argument(
        "--reference-subject-map",
        type=str,
        default=None,
        help='Optional JSON file pairing reconstructed and reference subjects, e.g. {"p0": "aria01", "p1": "aria02"}.',
    )
    parser.add_argument(
        "--gvhmr-camera-init",
        action="store_true",
        default=False,
        help="Initialize the cameras from GVHMR's 3D results (hmr4d_results_*.pt or gvhmr_results.pkl in every "
        "video folder) instead of SfM on the 2D keypoints; bundle adjustment then keeps their rotations and leaves "
        "out lens distortion. Uses no ground truth; helps when few cameras (e.g. 2) constrain the calibration.",
    )
    parser.add_argument("video_paths", type=str, nargs="+")
    args = parser.parse_args()
    if args.gvhmr_camera_init and args.gvhmr_dir is None:
        parser.error("--gvhmr-camera-init needs --gvhmr-dir.")

    args.video_paths = expand_video_inputs(args.video_paths)

    if args.config_file is None:
        args.config_file = GVHMR_CONFIG_FILE if args.gvhmr_dir else DEFAULT_CONFIG_FILE

    main(
        args.config_file,
        args.sequence_name,
        args.video_paths,
        args.batch_size,
        args.target_fps,
        args.shared_intrinsics,
        args.use_cache,
        gvhmr_dir=args.gvhmr_dir,
        gvhmr_subject_map=args.gvhmr_subject_map,
        reference_pose3d_dir=args.reference_pose3d_dir,
        reference_subject_map=args.reference_subject_map,
        gvhmr_association=args.gvhmr_association,
        track_assoc_dir=args.track_assoc_dir,
        gvhmr_camera_init=args.gvhmr_camera_init,
    )

if __name__ == "__main__":
    cli()