<div align="center">
    <a href="https://github.com/liris-xr/kineo">
      <img alt="Kineo banner." src="docs/static/images/kineo.png" width="400">
    </a>
</div>
<p align="center">
    Charles Javerliat, Pierre Raimbaud, Guillaume Lavoué
    <br />
    <a href="https://liris-xr.github.io/kineo/"><strong>🌐 Project Page »</strong></a>&emsp;
    <a href="https://arxiv.org/abs/2510.24464"><strong>📄Paper »</strong></a>&emsp;
    <br />
</p>

Kineo is a calibration-free metric motion capture system that reconstructs 3D motion from sparse RGB cameras. It leverages existing 2D keypoints detectors to estimate 3D poses without requiring complex calibration procedures, making motion capture more accessible and flexible.

<div align="center">
    <img alt="StoneQuarry" src="docs/static/images/stone_quarry.gif" width="600">
</div>

## ⚡Quick Install

Kineo uses Pixi for environment management. Install pixi [here](https://pixi.prefix.dev/latest/installation/).

Once Pixi is available, install the environment with:
```sh
pixi install
```

## 🚀 How to use

Kineo provides two processing modes: offline and online. The offline mode is the primary mode, designed for unconstrained, real-world video capture, delivering high reconstruction accuracy and supporting long sequences without on-site calibration. The online mode enables real-time processing of live video streams, offering immediate feedback for interactive applications.

### Prerequisites

Download the required model checkpoints:
```sh
pixi run download-checkpoints
```
You will be prompted to provide SMPL and SMPL-X credentials.

### Offline

In offline mode, Kineo uses the full video sequence to produce high-accuracy calibration of camera parameters and 3D motion reconstructions. This mode can be used on any video by running the following command:

```sh
pixi run kineo-offline --sequence-name stone_quarry --batch-size 16 --target-fps 50 --shared-intrinsics ./assets/stone_quarry/
```

A window will appear prompting you to select the person to track. Once selected, you can use the slider to verify that the track remains accurate throughout the video. When you press Continue, a new window will open for the next view, and this process repeats until the person has been selected in all views.

<div align="center" style="display: flex; justify-content: center; gap: 10px;">
    <img src="docs/static/images/ui/sam2_base.png" alt="SAM2 Base Image" width="250">
    <img src="docs/static/images/ui/sam2_select.png" alt="SAM2 Select Image" width="250">
    <img src="docs/static/images/ui/sam2_propagate.png" alt="SAM2 Propagate Image" width="250">
</div>

This step relies on our [custom fork of SAM2](https://github.com/cjaverliat/sam2) to run without requiring the entire video to be loaded into RAM or VRAM (which led to OOM in the original implementation), to define custom memory/forgetting strategies and to use EfficientTAM for faster inference.

The pipeline will output results in the `outputs/infer_nlf_single_person_sam2/offline_demo/` folder, including all generated annotations in `.pkl` format (e.g. bboxes, camera parameters, 3D keypoints, etc.), a `.rrd` rerun file that can be visualized with [Rerun](https://www.rerun.io/), along with a `.bvh` file that can be imported in Blender, Maya, Unity, Unreal Engine, etc.

<div align="center" style="display: flex; justify-content: center; flex-direction: column;">
    <img src="docs/static/images/stone_quarry_rrd.gif" alt="Stone Quarry Rerun" width="500">
    <p><i>Rerun visualization of the reconstructed motion from multiple views.</i></p>
</div>

<div align="center" style="display: flex; justify-content: center; flex-direction: column;">
    <img src="docs/static/images/stone_quarry_bvh.gif" alt="Stone Quarry Blender" width="500">
    <p><i>3D motion imported into Blender via BVH format for animation or analysis.</i></p>
</div>

### Offline from GVHMR keypoints (CPU only)

If 2D keypoints were already inferred with [GVHMR](https://github.com/zju3dv/GVHMR) (ViTPose, COCO-17) for every video, Kineo can skip SAM2, MoGe and NLF and only run the calibration, bundle adjustment and triangulation, which works without an NVIDIA GPU and without downloading checkpoints. The first run installs a small environment of its own, `gvhmr` (CPU PyTorch, nothing to compile), so `pixi install` is not needed for this mode:

```sh
pixi run kineo-offline-gvhmr --gvhmr-dir ./gvhmr_results --reference-pose3d-dir ./pose3d --sequence-name my_scene --shared-intrinsics ./videos/
```

To run one pair of cameras, and for what the Hungarian matching of people does, see [Running Kineo on one camera pair from GVHMR results](README_GVHMR_PAIR.md).

`--gvhmr-dir` holds one folder per video, named after the video file (`./videos/cam01.mp4` → `./gvhmr_results/cam01/`), containing either:

- `keypoints_2d_p0.npz`, `keypoints_2d_p1.npz`, … (one per person: `keypoints` `(F, 17, 3)` as `[x, y, score]`, `frame_ids` `(F,)`, `observed_mask` `(F,)`) and optionally `tracking_results.pt` with the person bounding boxes. It must come from the same GVHMR run as the keypoints; boxes that do not contain the keypoints are ignored and rebuilt from the keypoints. Or
- the output folder of the GVHMR demo (`preprocess/vitpose.pt`, `preprocess/bbx.pt`).

GVHMR's SMPL results go in the same folder, used to match people across views: either the multi-person bundle of the camera, `gvhmr_results.pkl` (format `gvhmr-*`), or GVHMR's per-person files `hmr4d_results_p0.pt`, `hmr4d_results_p1.pt`, … So a folder can hold just:

```
gvhmr_results/cam01/
  gvhmr_results.pkl
  keypoints_2d_p0.npz
  keypoints_2d_p1.npz
```

At the start of the run, each `gvhmr_results.pkl` is split into `hmr4d_results_<person>.pt` next to it: every person entry is written unchanged, with its numpy arrays turned into torch tensors. Files already there are kept if they hold the same content; if they hold another one (another GVHMR run), the run stops so that you keep only one of the two. The bundle is read with numpy arrays only, so no code from the pickle runs. It holds no 2D keypoints: `keypoints_2d_*.npz` are still needed. The split can also be run on its own (`-o <folder>` for a single bundle, `--overwrite` to replace existing files):

```sh
pixi run gvhmr-split ./gvhmr_results/cam01 ./gvhmr_results/cam02   # folders holding gvhmr_results.pkl, or the .pkl files
```

Options:

- `--reference-pose3d-dir`: reference COCO-17 3D keypoints of the same people, such as the dataset ground truth (one `.npy` per frame holding `{subject: (17, 3|4)}` in meters), used to put the reconstruction in meters by comparing bone lengths. Without it, the SMPL body model is used if downloaded, otherwise the scale stays arbitrary.
- `--gvhmr-association`: how people are matched across views. `hungarian` matches them without ground truth from GVHMR's SMPL results, with the shared [track-assoc](https://github.com/bkhnk48/track-assoc) package (files in `<gvhmr-dir>/track_assoc/`); `map` keeps the tracker ids. The default, `auto`, uses `hungarian` when every video folder has GVHMR SMPL results and no `--gvhmr-subject-map` is given, `map` otherwise.
- `--gvhmr-camera-init`: initialize the cameras from GVHMR's SMPL results instead of SfM on the 2D keypoints. GVHMR gives every person's orientation and position in the frame of each camera, so the same person seen by two cameras gives their relative pose. Bundle adjustment then keeps these camera rotations and leaves out lens distortion. No ground truth is used. It helps when few cameras constrain the calibration: with 2 cameras the SfM start can be tens of degrees off.
- `--gvhmr-subject-map`: JSON file renaming person ids per video when the trackers numbered people differently, e.g. `{"cam02": {"p0": "p1", "p1": "p0"}}`. Calibration needs the same id for the same person in every view.
- `--reference-subject-map`: JSON file pairing reconstructed and reference people, e.g. `{"p0": "aria01", "p1": "aria02"}` (optional).

Results (cameras, 3D keypoints, Rerun `.rrd`) are written to `outputs/infer_gvhmr_keypoints/offline_demo/`. This mode does not fit an SMPL mesh, so no `.bvh` is exported. Videos must be synchronized, and at least two views are needed.

### Online

In online mode, Kineo first performs a short calibration sequence to estimate the camera parameters. After this initial step, the video streams are processed in real time to produce the 3D output. By default, the program uses all available webcams.

```sh
pixi run kineo-online
```

## 📊 Evaluation

Kineo sets a new state-of-the-art on EgoHumans and Human3.6M, reducing camera translation error by ~83–85%, camera angular error by ~86–92%, and world mean-per-joint error (W-MPJPE) by ~83–91% compared to prior methods, while efficiently handling multi-view sequences.

To reproduce our results, download, preprocess then benchmark on the datasets using the provided commands:
```sh
# For H3.65M
pixi run h36m-download <path-to-h36m-dataset>
pixi run h36m-preprocess <path-to-h36m-dataset>
pixi run h36m-benchmark <path-to-h36m-dataset> [path-to-config.yaml]

# For EgoHumans
pixi run egohumans-download <path-to-egohumans-dataset>
pixi run egohumans-preprocess <path-to-egohumans-dataset>
pixi run egohumans-benchmark <path-to-egohumans-dataset> [path-to-config.yaml]
```

If no `path-to-config.yaml` is not given, uses `configs/experiments/benchmarks/*_benchmark_nlf_estRt_estK_estD.yaml` by default.
All configurations used in the paper are available in the `configs` directory.

### Reproducing the paper

Each launcher of `experiments/` runs the configurations of some tables and
figures, skips the runs already finished, and writes the tables to
`$OUTPUT_ROOT_DIR/tables` and the figures to `$OUTPUT_ROOT_DIR/figures`.

```sh
export KINEO_DATASETS_DIR=<path-to-datasets>  # parent of H3.6M, EgoHumans, AIST++
export PASCAL_VOC_DIR=<path-to-pascal-voc>    # pixi run pascal-voc-download
export DEMAND_DIR=<path-to-demand>            # pixi run demand-download
export H36M_RUNTIME_VIDEOS_DIR=<path>         # {short,medium,long}_video/<camera>.mp4
export HSFM_EVAL_DIR=<path-to-hsfm-results>   # optional, comparison with HSfM

pixi run reproduce-paper
```

| Launcher | Results |
|---|---|
| `run_benchmarks.sh` | Human and camera metrics, detectors, AIST++ synchronization, distortion error |
| `run_ablation_study_camera_params.sh` | Camera parameters |
| `run_ablation_study_global_scaling.sh` | Global scale estimation |
| `run_ablation_study_sampling.sh` | Sampling strategies, confidence filter and weights with RTMPose |
| `run_ablation_study_confidence.sh` | Detection confidence with NLF and DWPose |
| `run_ablation_study_n_views.sh` | Number of views |
| `run_aistpp_sync_ablation.sh` | Robustness of the audio synchronization |
| `run_online_vs_offline.sh` | Online against offline mode |
| `run_runtime_benchmarks.sh` | Calibration runtime |
| `run_method_figures.sh` | Figures of the method |

Set `SEQUENCES=<name>,...` to try a launcher on a few sequences first.

### Online mode

The online benchmark replays each H3.6M sequence as a stream: it calibrates on
the first seconds only, never rewinds, and scores accuracy and latency over the
same run. `OUTPUT_ROOT_DIR` decides where it lands.

```sh
export OUTPUT_ROOT_DIR=<path-to-results>

pixi run h36m-online-benchmark <path-to-h36m-dataset> [path-to-config.yaml]
pixi run h36m-online-report $OUTPUT_ROOT_DIR/h36m_online
```

If no `path-to-config.yaml` is given, uses
`configs/experiments/online_vs_offline/h36m_online.yaml`. Its sibling
`h36m_offline.yaml` is the same arm with the calibration allowed to read the
whole sequence instead of the first 10 s, which is the one difference between
online and offline mode; both reconstruct the same frames with the same models,
so their metrics are directly comparable. Give each arm its own
`OUTPUT_ROOT_DIR`.

The report prints the camera and human metrics, the per-phase latency
distribution and the throughput, and writes `metrics_summary.json`,
`latency_summary.txt` and `environment.json` beside the run.

Only the `h36m_trt_fp16` arm can be scored against H3.6M: the other arms run the
stock estimator, which emits COCO wholebody. The calibration is solved with the
backends pinned, so it reproduces exactly; the stream keeps the fast backends
because it is the thing being timed.

A frame covers every view at once, so `frames/s` is 3D poses per second and
`view-frames/s` is that times the number of cameras.

## 👁️ Previewing a dataset

Check a preprocessed sequence and its ground truth in [rerun](https://rerun.io):
3D skeletons and cameras, 2D skeletons and boxes over the footage, and a lane
per view showing when it was recording and which part is annotated.

```sh
export KINEO_DATASETS_DIR=<path-to-datasets>   # parent of AIST++, H3.6M, EgoHumans

pixi run preview-egohumans tennis_001
pixi run preview-aistpp mBR2_ch01
pixi run preview-h36m S9_Directions
```

Each task also takes the dataset directory as its last argument, for datasets
kept outside `$KINEO_DATASETS_DIR`:

```sh
pixi run preview-egohumans tennis_001 <path-to-EgoHumans>
```

A sequence is picked by name, or by any fragment naming exactly one.

```sh
pixi run preview-aistpp mBR2_ch01 refined       # AIST++ variant: raw or refined
pixi run preview-h36m "S1_Directions 1" train   # H3.6M split: val or train
```

## 🤝 Contributing

The pipeline is modular and can easily be extended by changing the stages defined in the configuration files. Example of configuration files are available in the `configs` directory. If you want to integrate your own work in Kineo, feel free to fork the repository and modify the code to suit your needs.

## 🙏 Acknowledgments

This work was supported by the Auvergne-Rhône-Alpes region as part of the PROMESS project. This work was granted access to the HPC resources of IDRIS under the allocation 2025-AD010614830 made by GENCI. We also express our gratitude to the Guédelon Castle for kindly welcoming us and permitting the captures that were essential to this study.

## 📜 License

Kineo is distributed under a non-commercial research license. The full terms are available in the [LICENSE file](LICENSE.md).
For commercial use, please contact us at guillaume.lavoue@enise.ec-lyon.fr.

## 📚 BibTeX

```
@article{javerliat2025kineo,
  title={Kineo: Calibration-Free Metric Motion Capture From Sparse RGB Cameras}, 
  author={Charles Javerliat and Pierre Raimbaud and Guillaume Lavoué},
  year={2025},
  eprint={2510.24464},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2510.24464}, 
}
```