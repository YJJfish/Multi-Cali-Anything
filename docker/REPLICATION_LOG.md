---
venue: IROS
year: 2025
repo: YJJfish__Multi-Cali-Anything
url: https://github.com/YJJfish/Multi-Cali-Anything
commit: 2afe3cb
paper: "Multi-Cali Anything: Dense Feature Multi-Frame Structure-from-Motion for Large-Scale Camera Array Calibration"
languages: C++, CUDA, Python
ros: none
upstream_docker: Dockerfile works (dependencies only; built with job limits added, otherwise unchanged)
replication_files: docker/Dockerfile.demo, docker/README.md, docker/run_demo.sh, docker/evaluate.py, docker/fetch_multiface.py
base_image: nvidia/cuda:11.7.1-devel-ubuntu22.04 (through the authors' Dockerfile)
gpu_required: "yes"
data: "downloaded: 304 images (38 cameras x 8 frames, 0.95 GB) and the KRT file of Multiface subject 6795937, expression E057 (CC BY-NC 4.0)"
demo: README pipeline (Pixel-Perfect SfM with SuperPoint+SuperGlue, S2DNet features, refinement) on 8 frames, errors of the intrinsics against the KRT calibration and against Tables I and II
run_command: "docker build -t calibration:1.0 . && docker build -f docker/Dockerfile.demo -t multicali:demo . && python3 docker/fetch_multiface.py <data> && docker run --rm --gpus all --shm-size=8g --user \"$(id -u):$(id -g)\" -v <data>:/data:ro -v <out>:/out multicali:demo"
result: partial
result_detail: "8 frames, 38 cameras, 2 runs: refined multi-frame focal error 4.83 and 8.44 px (paper 5.405), principal point 1.68 and 1.65 px (paper 1.994), from Pixel-Perfect SfM input of 511 and 254 px (paper 491); single-frame focal 12.8 px in both (paper 6.598), so the criterion set beforehand gives FAIL twice"
fixes: "S2DNet weights: the Dropbox link inside pixsfm is dead, same file taken from a public Kaggle copy with a SHA-256 check; README's --mode pixelsfm is rejected by the program, --mode 1 used; job limits (-j3) for COLMAP and pixsfm; fetcher that reads only the needed images from the 6 GB tar"
image_size: 18 GB
build_minutes: 31
work_minutes: 190
date: "2026-12-25"
---

## Summary

Multi-Cali Anything refines the focal lengths and principal points of a large fixed camera array. It starts from
one sparse model per frame (COLMAP or Pixel-Perfect SfM), pulls the extrinsics towards the known ones, adds a dense
feature cost and shares the intrinsics between frames. The authors' code was run unmodified on the dataset, subject and
expression of the paper, with eight frames. The paper does not say which eight of the 51 it used, so ours were
fixed before the first run.

The main effect is reproduced: the input models are wrong by hundreds of pixels in focal length and the refined
intrinsics by a few. The multi-frame focal error was **4.83 px** in the first run and **8.44 px** in the second (paper 5.405), with
principal point errors of 1.68 and 1.65 px (paper 1.994). The single-frame error was **12.8 px** in both runs, about twice the
paper's 6.598. Our criterion, written before the runs, asked for both; both runs print `FAIL`, so the result is `partial`.

## Repository

- `src/`: C++20/CUDA program `calibration` (Ceres 2.1.0 bundle adjustment, cost maps on the GPU).
- `script/`: Python wrappers for sorting images, COLMAP, Pixel-Perfect SfM and S2DNet features.
- `Dockerfile`: CUDA 11.7.1, Ceres 2.1.0, COLMAP 3.8, LightGlue, hloc 1.4, pixsfm. It does not compile `src/`.
- No data, sample output or evaluation script; the program itself prints the metrics of Eq. 14-21.
- The KRT intrinsics are used only for these printed errors (`BundleAdjuster.cpp:521`), not in the optimisation.

## Steps

1. **Data.** Multiface is a public download (CC BY-NC 4.0, no form). The archive of the expression is a 6.07 GB tar;
   its headers were read with range requests (1976 files) and only 304 images fetched. PNG checksums of all images are
   valid. The images show a real person: they are not in the image, this log or the repository.
2. **Criterion**, written before any reconstruction. Frames 021897 021918 021939 021960 021981 022002 022023 022044 (every 7th).
   PASS needs (a) multi-frame focal <= 8.11 px and pp <= 2.99 px, (b) single-frame mean focal <= 9.90 px and pp <= 3.34 px
   (both 1.5 x paper), (c) multi-frame focal at least 10 times below the input. It was not changed.
3. **Authors' Dockerfile.** Built in a copy with two changes to limit the load of our machine: `ninja -j3` for COLMAP and `-j3` in the
   `setup.py` of pixsfm (both use all cores otherwise). It built at the first attempt in 31 minutes. The unpinned PyTorch
   resolved to 2.14.1+cu130, which worked.
   `ARG CUDA_ARCHITECTURES` stands before `FROM` and is not visible in the build stage: COLMAP reports
   `Enabling CUDA support (version: 11.7.99, archs: )`. The value the README asks to choose has no effect there
   (harmless here: COLMAP runs); the one in `src/CMakeLists.txt` does count.
4. **S2DNet weights.** pixsfm downloads them from Dropbox at the first use; that page now says "File Deleted". Two public Kaggle
   datasets (`alexanderveicht/imc-23-weigths`, `ritianitian/imc-23-weights`) hold a file of the same name, with identical SHA-256
   `9f0f5d6b...60d6016d`; it downloads without an account and loads in pixsfm. We could not compare it with the deleted original.
   S2DNet's repository is MIT; the SuperPoint and SuperGlue weights come with hloc (Magic Leap, non-commercial research).
5. **README command.** `./src/build/calibration ... --mode pixelsfm` stops with
   `Invalid argument "pixelsfm" - allowed options: {0, 1}`; the program wants `--mode 1`.
6. **Run 1** (stages run one by one): SfM and features 31 min, then 8 frames together, 8 frames singly, and both again without dense
   features, 20 min. Our `evaluate.py` first crashed on the CSV header; fixed, and the stored results evaluated.
7. **Run 2**: everything again with the default command into a new folder, 66 min.
8. **COLMAP input**: `colmap_batch.py` on the same frames, input errors only (own script, not the authors' program). Frame 021981 split into
   two models and `sparse/0` is the small one (10 cameras); the script asks for a manual check, so `sparse/1` (33 cameras) was used.
   The program always reads `sparse/0`; with it the mean focal error would be 1331.7 px.
9. **Why are single frames worse?** In the bad frames all cameras share nearly the same focal error (021960: fx - truth
   +9.7 to +14.4 px between the 10 % and 90 % cameras; 021918: -13.2 to -9.7), with a sign that changes between frames, so it averages
   out over eight. To see if the solver stops early along this common scale, four frames of run 1 were refined
   without dense features with `--terminationLambda1 1e12` and with `--scale 1.2`: errors moved from 27.4 to 26.6 / 26.3, 18.4 to
   18.4 / 15.9, 18.8 to 18.8 / 19.1 and 6.8 to 6.8 / 7.0 px. So the schedule does not explain it.

All containers ran with `--cpus=3`, builds with at most 3 jobs, GPU at most 62 °C in the checks made. The computer was busy with other work, also on the GPU,
at times: times are indicative.

## Result

Mean over the registered cameras of |dfx|+|dfy| and |dcx|+|dcy| in pixels, per mille in brackets:

| | focal, paper | focal, run 1 | focal, run 2 | pp, paper | pp, run 1 | pp, run 2 |
| --- | --- | --- | --- | --- | --- | --- |
| COLMAP, input (mean of frames) | 240.107 (31.610) | 272.052 (35.833) | - | 66.786 (42.415) | 64.076 (40.785) | - |
| Pixel-Perfect SfM (SuperPoint+SuperGlue), input | 490.563 (65.008) | 511.434 (67.933) | 253.766 (33.423) | 207.518 (130.619) | 205.570 (130.736) | 171.238 (102.595) |
| Single frame, no dense features (Table II, row 3) | 6.616 (0.873) | 12.876 (1.705) | 12.717 (1.686) | 2.241 (1.492) | 2.440 (1.607) | 2.839 (1.792) |
| Single frame (row 6) | 6.598 (0.870) | 12.802 (1.695) | 12.782 (1.694) | 2.227 (1.483) | 2.447 (1.611) | 2.839 (1.792) |
| Eight frames, no dense features | not given | 4.907 (0.647) | 8.568 (1.136) | not given | 1.684 (1.194) | 1.656 (1.176) |
| **Eight frames (row 7)** | **5.405 (0.712)** | **4.832 (0.637)** | **8.441 (1.119)** | **1.994 (1.335)** | **1.679 (1.192)** | **1.646 (1.169)** |

Single-frame focal range: paper 2.950 to 8.916, run 1 4.186 to 27.840, run 2 4.364 to 27.740 (worst frame 021960 in both).

```
[demo] (a) multi: focal <= 8.11 px, pp <= 2.99 px           ok          (run 2: NOT met)
[demo] (b) single: focal <= 9.90 px, pp <= 3.34 px          NOT met     (run 2: NOT met)
[demo] (c) multi focal at least 10 times below the input    ok          (run 2: ok)
[demo] RESULT: FAIL (multi-frame focal 4.832 px, pp 1.679 px; paper 5.405, 1.994)      run 1
[demo] RESULT: FAIL (multi-frame focal 8.441 px, pp 1.646 px; paper 5.405, 1.994)      run 2
```

- Several frames are better than one, as the paper says, and by more than in the paper.
- The dense feature term changes little (at most 0.13 px in the averages), as in Table II (6.616 to 6.598).
- The Pixel-Perfect SfM input is random: the same images gave 511 and 254 px. This passes on to the refined result.
- 27 to 33 of the 38 cameras were registered per frame, 34 in at least one frame (both runs). The errors cover only these.
  The paper does not give its numbers.
- A separate script on the saved intrinsics gives the same multi-frame errors as the program.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/YJJfish__Multi-Cali-Anything.git
cd YJJfish__Multi-Cali-Anything
docker build -t calibration:1.0 .                                  # uses all cores
docker build -f docker/Dockerfile.demo -t multicali:demo .
python3 docker/fetch_multiface.py <data>                           # 0.95 GB
mkdir -p <out>
docker run --rm --gpus all --shm-size=8g --user "$(id -u):$(id -g)" -v <data>:/data:ro -v <out>:/out multicali:demo
```

`<out>` needs about 6 GB. Parts can be run alone with `-e STAGES="multi evaluate"`; `-e INPUT=colmap` uses COLMAP models.
For another graphics card set the architecture in `src/CMakeLists.txt`.

## Limitations / notes

- One subject and one expression, as in the paper, but probably not the same eight frames. The choice of frames does not seem to explain
  the larger single-frame errors: a second set of eight frames gives 13.1 px (run 3, below). Frame 021960 is about 28 px off in runs 1 and 2.
- Not run: the "Fix Extrinsic" baselines, Table II rows 1, 2, 4 and 5 (non-progressive weights, values not published), DISK, R2D2,
  DUSt3R and VGGSfM inputs, and the qualitative reconstructions (Fig. 2 to 5).
- `--lambda5` is accepted but never used: `main.cpp:146` defines it and no line copies it to the parameters, so 0.02 always applies.
  The default equals the paper's value, so the results here are not affected (test below).
- A GPU is needed for the cost maps (CUDA). With `--lambda3 0` they are skipped, and the refinement then runs
  without a GPU (tested with seven frames, 6 min with 2 CPU cores).
- Multiface is CC BY-NC 4.0 and shows real people: do not publish the images.

## Reviewer note (2026-12-25)

- Computed again with a separate script from the saved intrinsics (`optimized.txt`) and the KRT file, for all 36 refinements of both runs: eight frames 4.832 / 1.679 and 8.441 / 1.646 px, single frames 12.802 / 2.447 and 12.782 / 2.839 px, and the same rows without dense features. All equal to the table.
- `optimized.txt` lists all 38 cameras, but writes zeros for those that were not registered (4 of 38 with eight frames, 5 to 11 with one). The printed errors leave them out, so a user of the file has to do the same.
- Confirmed in the source: `--lambda5` is not copied to the parameters; `--mode` takes an integer, while the README (line 162) gives `pixelsfm`; `ARG CUDA_ARCHITECTURES` stands before `FROM`.
- The criterion was written before the first reconstruction and not changed; it fails in both runs because of the single frames, and in run 2 also because of the multi-frame focal error (8.44 px, limit 8.11). `partial`.

## Checks made for the pull request (2026-12-25)

- **Demo.** `Dockerfile.demo` was built from a fresh clone. The image of the authors' Dockerfile from step 3 was tagged `calibration:1.0`
  and not built again. The demo now has an exit code: 0 if every step ends and (c) is met; `STRICT=1` asks for all criteria.
  The limits are unchanged, and on the stored results of runs 1 and 2 it still prints `FAIL`.
- **Run 3, eight other frames.** Fixed before the run: 021900 021921 021942 021963 021984 022005 022026 022047 (each one 3 numbers
  later), with the same program, settings and limits; 52 min. It is an additional test and does not change the verdict of runs 1 and 2.

  | Run 3 | focal | pp |
  | --- | --- | --- |
  | Pixel-Perfect SfM, input | 3730.651 (485.680) | 489.615 (282.520) |
  | Input without frame 022026 | 331.7 | 219.1 |
  | Single frame, no dense features | 13.507 (1.797) | 2.835 (1.801) |
  | Single frame | 13.125 (1.747) | 2.944 (1.858) |
  | Eight frames, no dense features | 9.284 (1.230) | 2.154 (1.450) |
  | Eight frames | 8.819 (1.168) | 2.189 (1.466) |

  (a) NOT met, (b) NOT met, (c) ok, `FAIL`. Single-frame focal range 6.586 to 19.944 px. The input of frame 022026 failed: only 15 cameras,
  one of them with a focal error of 378000 px. The other frames have 28 to 32 cameras, and 33 are registered in at least one frame.
  Without 022026 the single-frame mean is 13.6 px, and the other seven frames together, without dense features, give 9.878 / 2.082 px,
  so this frame is not the reason.
  As in run 1, all cameras of a frame share nearly the same error (021984: fx - truth +3.6 to +7.2 px between the 10 % and 90 % cameras;
  022026: -4.6 to -1.2). So the choice of frames, at least between these two sets, does not explain the difference from the paper.
- **`--lambda5`.** Eight frames of run 1, without dense features. Released program: `--lambda5 0.02` and `--lambda5 2` give identical
  files (4.90659 / 1.68409 px), and `parameters.txt` says 0.02 both times. With one more line after `main.cpp:181`
  (`bundleAdjusterParameters.lambda5 = static_cast<double>(program.get<float>("--lambda5"));`): 4.90659 / 1.68409 px with 0.02
  and 4.99456 / 1.71153 px with 2, and `parameters.txt` says 2.
- **`--mode`.** The help text of the program is right ("0 for COLMAP, 1 for PixelSfM"), and `--mode pixelsfm` is right for
  `extract_dense_features.py` (README line 152). Only line 162 needs `--mode 1`.
- **`CUDA_ARCHITECTURES`.** Only the CMake configuration of COLMAP 3.8 was tested, in the image of the authors' Dockerfile. As released:
  `archs: ` (empty), and nvcc uses its default. With `ARG CUDA_ARCHITECTURES` repeated after `FROM`: `archs: 86`.
- **S2DNet weights.** No official replacement was found. The dead link belongs to pixsfm and S2DNet, not to this repository; a request for a
  new link is open (germain-hug/S2DNet-Minimal#5).
