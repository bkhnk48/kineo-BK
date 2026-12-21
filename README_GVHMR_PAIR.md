# Running Kineo on one camera pair from GVHMR results

How to run Kineo on two cameras of the same sequence (here `cam19` and `cam20` of Harmony4D `001_mma5`), starting from results already inferred by [GVHMR](https://github.com/zju3dv/GVHMR), and what the Hungarian matching does in that run. It runs on CPU and needs no checkpoint. The other options of this mode are in the [main README](README.md#offline-from-gvhmr-keypoints-cpu-only).

## 1. Input files

```
001_mma5/
  videos/
    cam19.mp4
    cam20.mp4
  gvhmr/                       <- --gvhmr-dir
    cam19/                     <- same name as the video, without its extension
      gvhmr_results.pkl        GVHMR 3D results of every person (SMPL)
      keypoints_2d_p0.npz      2D keypoints of person p0 (ViTPose, COCO-17)
      keypoints_2d_p1.npz      2D keypoints of person p1
    cam20/
      gvhmr_results.pkl
      keypoints_2d_p0.npz
      keypoints_2d_p1.npz
```

- One `keypoints_2d_<person>.npz` per person, with the same person ids as in the pkl of that camera and from the same GVHMR run.
- `hmr4d_results_p0.pt`, `hmr4d_results_p1.pt`, … can be given instead of `gvhmr_results.pkl`.
- The videos must be synchronized and the cameras static.
- The videos are still required, although their images are not analyzed: Kineo reads their name, resolution, number of frames and timestamps.

## 2. Command

```sh
pixi run kineo-offline-gvhmr --gvhmr-dir ./001_mma5/gvhmr --sequence-name 001_mma5_cam19_cam20 --target-fps 20 --shared-intrinsics --gvhmr-camera-init ./001_mma5/videos/cam19.mp4 ./001_mma5/videos/cam20.mp4
```

The first run installs the small `gvhmr` environment of this mode by itself (about 0.6 GB to download, CPU only, nothing to compile). The full environment of `pixi install`, with CUDA and SAM2, is not needed.

Name the two videos explicitly to run one pair: giving the folder `./001_mma5/videos` instead runs every video in it.

| Parameter | Role |
|---|---|
| `--gvhmr-dir` | **Required.** Folder holding one sub-folder per camera. |
| the two videos, last | **Required.** The first one is the reference camera: the people keep the ids they have in it. |
| `--target-fps` | **Set it to the frame rate of the videos** (20 for this sequence). The default, 30, resamples other videos, and Kineo frames then no longer match GVHMR frames. |
| `--sequence-name` | Name of the output files. Use a different one per pair, or a run overwrites the previous one. |
| `--gvhmr-camera-init` | **Recommended with two cameras.** Starts the calibration from GVHMR's 3D results, see [below](#role-3-start-the-calibration). |
| `--shared-intrinsics` | One set of intrinsics (focal length, distortion) for both cameras. Leave it out if the cameras or lenses differ. |
| `--gvhmr-association` | `auto` (default), `hungarian` or `map`, see [section 3](#3-what-the-hungarian-matching-does). |
| `--track-assoc-dir` | Where the matching is stored. Default: `<gvhmr-dir>/track_assoc`. |
| `--reference-pose3d-dir` | 3D keypoints of the same people in meters, used only to set the metric scale. If they are ground truth, the scale is no longer ground-truth-free. |

None of the parameters of the command above uses ground truth.

## 3. What the Hungarian matching does

GVHMR tracks people in each video on its own, so `p0` in one camera is not always `p0` in the other. In `001_mma5` the ids are swapped: `cam19:p0` is the same fighter as `cam20:p1`. The Hungarian matching finds who is who, without ground truth, calibration or intrinsics.

### How

For every track `a` of the first camera and `b` of the second, over the frames where both were observed (at least 30), the cost is the mean of two angles:

- `c_rot`: seen by two static cameras, the body orientations of the same person differ by a constant rotation, the one between the cameras. For two different people that rotation changes over time. `c_rot` measures how much it changes.
- `c_pose`: the joint rotations of a person do not depend on the camera. `c_pose` measures how much they differ between the two tracks.

The Hungarian algorithm then picks the one-to-one matching with the lowest total cost. A pair costing 25 degrees or more is left unmatched, for example a bystander seen by one camera only.

|  | `cam20:p0` | `cam20:p1` |
|---|---|---|
| **`cam19:p0`** | 21.7° | **13.4°** |
| **`cam19:p1`** | **6.7°** | 23.2° |

### Role 1: give a person the same id in both cameras

The tracks of the second camera take the id of the track they match in the first one. An unmatched track becomes a subject of its own, `<view>_<person>`; seen by one camera only, its 3D is not reliable.

### Role 2: pair the right 2D keypoints

Calibration, bundle adjustment and triangulation all pair the keypoints that have the same subject id, frame and joint in both views. With swapped ids, they would match the joints of one fighter with those of the other.

### Role 3: start the calibration

With `--gvhmr-camera-init`, the relative pose of the cameras is computed from the matched people: the same body, seen by both cameras at the same time, gives the rotation and translation between them. Bundle adjustment then keeps the rotation and leaves out lens distortion. A wrong matching gives a wrong start.

### Role 4: share one matching between methods

The matching is done by the [track-assoc](https://github.com/bkhnk48/track-assoc) package and written to `<gvhmr-dir>/track_assoc/v1/cam19__cam20.json`. This file is an **output**: it does not have to exist before the run. The next runs read it, as can any other method using track-assoc, so that all of them compare on the same matching. Both camera orders share one file.

The matching does not pair the reconstructed people with the ground truth: that belongs to the evaluation.

### Modes of `--gvhmr-association`

| Mode | Behavior |
|---|---|
| `auto` (default) | `hungarian` if every camera folder has GVHMR 3D results and no `--gvhmr-subject-map` is given, `map` otherwise. |
| `hungarian` | Always match, as described above. |
| `map` | Keep the tracker ids, renamed by `--gvhmr-subject-map` if given. Only right if the ids already agree. |

### Checking it

The run prints the matching:

```
[GVHMR] Cross-view ids: subject_association auto -> hungarian (every view has GVHMR 3D results)
[GVHMR] Track association view_1 (cam20) -> view_0 (cam19): computed and written to ...
[GVHMR]   cam19:p0 <-> cam20:p1: cost 13.4 deg (c_rot 14.2, c_pose 12.7, 170 frames)
[GVHMR]   cam19:p1 <-> cam20:p0: cost 6.7 deg (c_rot 7.3, c_pose 6.1, 131 frames)
```

It can also be printed, or made again after a new GVHMR run, on its own:

```sh
pixi run -e gvhmr track-assoc show ./001_mma5/gvhmr/track_assoc/v1/cam19__cam20.json
pixi run -e gvhmr track-assoc pair --recompute ./001_mma5/gvhmr/cam19 ./001_mma5/gvhmr/cam20
```

## 4. Outputs

In `outputs/infer_gvhmr_keypoints/offline_demo/` (set the environment variable `OUTPUT_ROOT_DIR` to replace `outputs`):

- `annotations/<sequence-name>/keypoints_3d.pkl`: 3D keypoints;
- `annotations/<sequence-name>/cameras_extrinsics.pkl`, `cameras_intrinsics.pkl`: cameras;
- `<sequence-name>.rrd`: Rerun recording.

Without `--reference-pose3d-dir` or the SMPL model, the scale of these files is arbitrary, not in meters.

The run also writes in `--gvhmr-dir`: `hmr4d_results_<person>.pt`, split from each `gvhmr_results.pkl`, and `track_assoc/`.

### One `.npz` in meters, for evaluation

```sh
pixi run kineo-offline-gvhmr --config-file configs/demo/offline/gvhmr_keypoints_cpu_unmasked_npz.yaml --gvhmr-dir ./001_mma5/gvhmr --sequence-name 001_mma5_cam19_cam20 --target-fps 20 --shared-intrinsics --gvhmr-camera-init ./001_mma5/videos/cam19.mp4 ./001_mma5/videos/cam20.mp4
```

This config writes `pose3d/<sequence-name>.npz`, with the 3D keypoints in the frame of the first camera, in meters (`keypoints_3d_ref_cam_metric`), at a scale taken from GVHMR's depth, without ground truth. It also keeps the frames where GVHMR's tracker did not observe the person (`skip_unobserved: false`), and makes no Rerun recording. The arrays are described in [pose3d_npz_export.py](kineo/pipeline/stages/pose3d_npz_export.py).

## 5. What to expect

`001_mma5`, `cam19` + `cam20`, one run each with the same seed. Errors against the Harmony4D ground truth, over 169 frames:

| Run | PA-MPJPE | Relative camera rotation error |
|---|---|---|
| Hungarian matching, without `--gvhmr-camera-init` | 208 mm | 75.1° |
| Tracker ids (`--gvhmr-association map`), with `--gvhmr-camera-init` | 153 mm | 171.3° |
| **Hungarian matching, with `--gvhmr-camera-init`** | **109 mm** | **3.7°** |

These numbers come from a single pair of a single sequence, on which `--gvhmr-camera-init` was also developed: check them on other sequences before relying on them. With two cameras the focal length stays poorly constrained (about 3200 px estimated here, against 1762 px for the real fisheye lens).

## 6. Common errors

| Message | What to do |
|---|---|
| `No GVHMR results for video ...` | The sub-folder of `--gvhmr-dir` must have the name of the video, without its extension. |
| `Already there with other content than ...` | The `hmr4d_results_*.pt` files and `gvhmr_results.pkl` come from different GVHMR runs: keep only one of them. |
| `... does not match the GVHMR results on disk` | GVHMR was run again after the matching: use `track-assoc pair --recompute` as above. |
| `... share N frames of the same people ...` | Too few common frames for `--gvhmr-camera-init` (10 at least): leave the option out. |
| `Failed to build sam2` ... `PyTorch is not importable` | The full environment is being installed, which this mode does not need: update the repository, and add `-e gvhmr` to `pixi run` for commands other than `kineo-offline-gvhmr` and `gvhmr-split`. |
| The run starts downloading checkpoints | Use `pixi run kineo-offline-gvhmr`, not `pixi run kineo-offline`. |
