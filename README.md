# DI-ASLM

We recommend using a conda environment over a virtual environment. This repository is the official code for the DI-ASLM system.

Our code is based on Matlab and Python.

# Update Plan

- [x] Image preprocessing pipeline

- [x] DI-ASLM-Stitcher for Inter-Section NonRigid Stitching (Demo)
- [x] DI-ASLM-Stitcher for Inter-Section NonRigid Stitching (Official)

# Setup repository and environment

The pipeline has two parts with different environments: the MATLAB preprocessing scripts (`Preprocessing/`) and the Python stitching code (`di-ASLM-Stitcher/` demo, `di-ASLM-Stitcher-official/` release). Set up only the parts you need.

- **Preprocessing**: MATLAB R2020b or later with the Image Processing Toolbox; no Python environment needed. See the preprocessing tutorial below for details.
- **Stitching demo / official**: Python 3.11 in a conda environment. Install the demo dependencies (`requirements_demo.txt`) for the elastix demo, or the full dependencies (`requirements.txt`) for the official release.
- **elastix** (demo only) and **ffmpeg** (preprocessing only) are external binaries, not pip packages. See the corresponding sections below.
- **Demo data**: download from https://atlas.brainsmatics.cn/a/luo2612 and place the folders under `demo_data/`.

```bash
# Clone the repository
git clone git@github.com:Brainsmatics-Opticalimaging/di-ASLM.git
cd di-ASLM

# Create and activate a conda environment (Python 3.11)
conda create -n diASLM python=3.11 -y
conda activate diASLM

# Install dependencies: choose one
pip install -r requirements_demo.txt   # elastix-based demo (Steps 1-3)
pip install -r requirements.txt        # full pipeline / official release
```

Installation takes a few minutes. The MATLAB preprocessing step requires no additional install beyond MATLAB and its toolboxes.

# Complete Preprocessing Pipeline Tutorial

Before Inter-Section NonRigid Stitching, the raw HEVC videos are decoded, resliced and deconvolved, then rigidly stitched within each section.

- **Environment**: three MATLAB scripts in `Preprocessing/`; no Python environment or third-party MATLAB package needed.
- **Requirements**: MATLAB R2020b or later with the Image Processing Toolbox; the Parallel Computing Toolbox is optional (`parfor` falls back to serial). `mean_deconv.m` is a local helper shipped with the scripts.
- **Platform**: Windows 10/11 recommended, because a pre-built `ffmpeg.exe` is bundled for decoding. Linux is also supported with a self-installed ffmpeg (see below). All scripts use `fullfile()`, so paths work on both systems.
- **Hardware**: multi-core CPU, ≥16 GB RAM (one reslicing strip holds a 240 × 2560 × 1000 `uint16` volume in memory) and ≥8 GB free disk; the bundled demo data totals ~7.5 GB.
- **Installation time**: none beyond MATLAB and its toolboxes; on Linux `sudo apt install ffmpeg` takes about one minute.
- **Demo data**: download from https://atlas.brainsmatics.cn/a/luo2612 and place the folders under `demo_data/`.
- **How to run**: open MATLAB in `Preprocessing/` and run the three scripts in order. Pre-configured for sample `260314`, section 140, strips 48–49 (`data_root = <repo>/demo_data/demo_Prepocessing`). Change the USER CONFIGURATION block at the top of each script for your own data.

## Decoding

Setup the .mp4 file path and decode each HEVC MP4 into per-frame 16-bit grayscale TIFFs with the bundled `ffmpeg.exe` (NVIDIA `hevc_cuvid` hardware decoder). Run in MATLAB:

```matlab
decode_gpu.m
```

- Input: `demo_data/demo_Prepocessing/260314/CH1/260314_CH1_00140/` (2 tiles, strips 48–49, 2560 × 240 × 1000 frames each, 495 MB total).
- Output: `demo_data/demo_Prepocessing/260314/decode_gpu/260314_CH1_00140/260314_00140_{48,49}_CH1_0/` (2 × 1000 TIFFs of 240 × 2560 `uint16`, ~1.2 MB each, 2.4 GB total).
- Expected time: 1.82 s per tile (3.65 s for both).

On Windows, `ffmpeg.exe` is already in `demo_data/demo_Prepocessing/` and used automatically. On Linux, install ffmpeg from https://ffmpeg.org/download.html (or `sudo apt install ffmpeg`) and leave `ffmpeg_exe = 'ffmpeg'` in the script. FFmpeg is licensed under LGPL v2.1+; some optional components are GPL v2+ when built with `--enable-gpl` (see https://ffmpeg.org/legal.html; keep the license notices when redistributing the binary). Without an NVIDIA GPU, replace `-c:v hevc_cuvid` with a software decoder (e.g. `-c:v hevc`).

## Reslicing and deconvolution for dual-illumination optical path fusion

Reorder the decoded frames into per-slice stacks and apply 2-tap mean pre-filtering plus 2-iteration Richardson–Lucy deconvolution (`mean_deconv.m`). Run in MATLAB:

```matlab
Reslice_n_Deconv.m
```

- Input: the `decode_gpu/` folders above.
- Output: `demo_data/demo_Prepocessing/260314/Reslice_n_Deconv/260314_CH1_00140_48/` and `..._49/` (240 TIFFs per strip of 1000 × 2560 `uint16`, ~5.1 MB each, 1.2 GB per strip, 2.4 GB total).
- Expected time: 61.35 s per strip (122.71 s for both).

## Intra-section rigid stitching and oblique-plane shear correction

Rigidly stitch strips 48 and 49 with the acquisition-derived offsets (horizontal overlap 108 px, vertical shift −15 px), then apply the oblique-plane (Z) shear correction. Run in MATLAB:

```matlab
Rigid_Stitching_n_Shear_Correction.m
```

- Input: the two `Reslice_n_Deconv/260314_CH1_00140_{48,49}/` folders above.
- Output: `demo_data/demo_Prepocessing/260314/Rigid_Stitching_n_Shear_Correction/260314_CH1_00140/` (240 TIFFs of 1000 × 5012 `uint16`, ~10 MB each, 2.3 GB total).
- Expected time: 24.13 s for both strips.

## Measured preprocessing runtime

| Step | Time | Input | Output |
| --- | --- | --- | --- |
| Decoding | 3.65 s | 2 MP4, 495 MB | 2000 frames, 2.4 GB |
| Reslicing + deconvolution | 122.71 s | 2000 frames, 2.4 GB | 480 slices, 2.4 GB |
| Rigid stitch + shear | 24.13 s | 480 slices, 2.4 GB | 240 slices, 2.3 GB |
| **Total** | **2.51 min** | | |

# DI-ASLM-Stitcher for Inter-Section NonRigid Stitching (Demo)

Inter-Section NonRigid Stitching in 3D: XY alignment, deformation propagation, and Z-overlap fusion.

This demo uses elastix only to illustrate deformation-field generation. The published implementation uses ANTs (see the official section below).

## Requirements

| Item | Verified value |
| --- | --- |
| OS | Ubuntu 20.04.6 LTS, x86_64 |
| Python | 3.11.15 |
| elastix / transformix | 4.9.0 (external binaries) |
| MPI | Not required for the demo; MPI code is kept as comments. |
| Hardware | Standard workstation; ~8 GB free disk for the demo. |

Demo Python packages are listed in the root `requirements_demo.txt`:

| Package | Version |
| --- | --- |
| numpy | 2.3.5 |
| scipy | 1.15.2 |
| scikit-image | 0.26.0 |
| Pillow | 12.2.0 |
| tifffile | 2026.3.3 |
| matplotlib | 3.10.9 |
| SimpleITK | 2.5.5 |
| PyWavelets | 1.8.0 |

The full pipeline dependencies are in the root `requirements.txt`.

## Installation

```bash
git clone git@github.com:Brainsmatics-Opticalimaging/di-ASLM.git
cd di-ASLM
conda create -n diASLM python=3.11 -y
conda activate diASLM
pip install -r requirements_demo.txt
# pip install -r requirements.txt   # full pipeline
```

Install time: a few minutes.

## elastix (must be installed before the demo)

Step 1.2 calls `elastix` and Step 2.2 calls `transformix`. Install these binaries first; otherwise the scripts fail with "executable not found". The Python packages alone are not enough.

Official site: https://elastix.dev/. Binaries and manual: https://github.com/SuperElastix/elastix/releases.

```bash
tar -xzf elastix-*-linux.tar.gz
export PATH="$PWD/elastix-<version>-linux/bin:$PATH"
elastix --version   # e.g. "elastix version: 4.900"
export ELASTIX_EXE="$PWD/elastix-<version>-linux/bin/elastix"
export TRANSFORMIX_EXE="$PWD/elastix-<version>-linux/bin/transformix"
```

elastix is Copyright 2014 University Medical Center Utrecht and contributors, licensed under Apache-2.0 (http://www.apache.org/licenses/LICENSE-2.0). Keep its `LICENSE` and `NOTICE` files when redistributing the binaries. This repository does not bundle elastix.

## Demo dataset

All demo data are available at https://atlas.brainsmatics.cn/a/luo2612. Download and place them under `demo_data/` (`demo_Prepocessing/` for the MATLAB preprocessing tutorial and `demo_Stitcher/` for the stitching demo).

`demo_data/demo_Stitcher/crop/` holds 480 `uint16` TIFFs (2560 × 1000) of sample `260314`. Section 141 is layers 33601–33840; section 142 is layers 33841–34080. File names follow `SampleName_i_CH1.tif`.

## Run the demo

All scripts run on one machine (`rank=0, size=1`). MPI lines are kept as comments. Input/output paths point to `demo_data/demo_Stitcher/`. Before starting, make sure `ELASTIX_EXE` and `TRANSFORMIX_EXE` are exported as in the elastix section above.

### Step 1: XY alignment

Register adjacent sections on the overlap band and compute the initial XY deformation field.

```bash
cd di-ASLM-Stitcher/Step1_XY_Plane_Alignment
python 1_Max_projection4Overlap.py   # paired MIPs of the overlap band
python 2_XY_Align.py                 # elastix alignment of the MIP pairs
```

Outputs: `Max_projection/` (4 MIPs); `Registration/tranpara_141-142/` (transform parameters, log, result image).

`0_crop.py` is only needed for custom data; the demo is already cropped.

### Step 2: Deformation propagation

Propagate the 2D field through depth and warp the image stacks.

```bash
cd ../Step2_XY_Deform_Nonlinear_Propagation
python 1_XY_deform_filed_propagation.py   # 2D field -> 3D field (Elastix TXT)
python 2_Transform.py                     # transformix warps section 142 layer by layer
python 3_Move_first_section_to_Final.py   # copy unchanged section 141 into Final
```

Outputs: `Transformation/` (240 deformation fields); `Final/` (480 `uint16` layers, 33601–34080). Only section 142 is deformed; section 141 is copied unchanged. The script copies by default; use `--move` to remove the raw files from `crop/`.

The 8-bit option is a commented block in `2_Transform.py`; enable it and set `Bit_depth = 8` in both Step 3 scripts if smaller files are needed.

### Step 3: Z fusion

Align and blend the Z-overlap, then assemble the seam-free volume.

```bash
cd ../Step3_Z_Alignment_N_Fusion
python 1_Z_Fusion_blockwise.py   # align and blend the overlap block by block
python 2_Z_block_Stitch.py       # reassemble the fused blocks
python 3_Replace_overlap.py      # write Final_seamless with the overlap replaced
```

Outputs: `block_z/` (2 blocks × 110 fused layers); `stitch_z/` (110 `uint16` layers, 33786–33895); `Final_seamless/` (480 `uint16` layers with the overlap replaced). `Final_seamless/` is a safe copy; in production the fused layers can be written back into `Final/` directly. Cubic Z resampling uses multi-threaded SimpleITK BSpline; `resize_method = 1` selects linear interpolation.

## Measured runtime

| Step | Time | Peak RSS |
| --- | --- | --- |
| 1.1 Max projection | 1 s | ~100 MB |
| 1.2 XY alignment | 27 s | ~160 MB |
| 2.1 Field propagation | 0.6 s | ~66 MB |
| 2.2 Transform | 79 s | ~220 MB |
| 2.3 Copy first section | <1 s | — |
| 3.1 Blockwise fusion | 25 s | ~5–6 GB |
| 3.2 Block stitch | 0.5 s | — |
| 3.3 Replace overlap | 1 s | — |
| **Total** | **2.2 min** | — |

## Files to keep

Only `Final_seamless/` is required (480 `uint16` layers, ~2.3 GB). The full demo folder is ~5 GB. Delete intermediates after use:

- `Max_projection/`, `Registration/`, `Transformation/`: after Step 2.
- `Final/`, `block_z/`, `stitch_z/`, `Transformix_work/`: after Step 3.
- `crop/`: keep only if you want to re-run the demo.

# DI-ASLM-Stitcher (Official)

ANTs-based Inter-Section NonRigid Stitching and Z-fusion for DI-ASLM image tiles.

Implements the post-MATLAB-stitching stages of the DI-ASLM pipeline: adjacent sections are registered on their overlapping projections, the deformation field is propagated across depth, the Z-overlap is blended, and the strip stacks are assembled into a global XY canvas.

All four scripts share one JSON config (`config.json`). Memory is managed per acquisition strip (~2560 × 50000 px). The full pipeline works on a single workstation without MPI; MPI is used only to scale the same scripts across multiple ranks / nodes.

## 1. Setup

Linux is the supported platform. `modules/node_semaphore.py` uses POSIX `fcntl`, so the pipeline is **not** supported on native Windows; edit on Windows and run on Linux (or WSL).

```bash
git clone <repo-url>
cd di-ASLM-Stitcher-official

# Conda is recommended (matches the top-level README)
conda create -n diASLM python=3.11 -y
conda activate diASLM
pip install -r requirements.txt
```

Sanity-check the runtime:

```bash
python -c "import ants, SimpleITK, numpy, scipy, pandas, tifffile, imagecodecs, pywt, psutil, tqdm"
```

> `antspyx` provides the `import ants` symbol used by Step 1 — do **not** install the unrelated `ants` package. MPI is **not** required for the sanity-check above; install `mpi4py` only when you intend to scale up.

Set the threading env-vars once per shell:

```bash
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
```

## 2. Pipeline overview

| #    | Script                                            | Paper step                    | Required | Purpose                                                      |
| ---- | ------------------------------------------------- | ----------------------------- | -------- | ------------------------------------------------------------ |
| 1    | `Step1_XY_Alignment_and_Nonlinear_Propagation.py` | Step 1 + Step 2               | **yes**  | ANTs SyN registration on overlapping projections; depth-decaying deformation propagation applied to every strip layer. Output: `Transforms/`. |
| 2    | `Step2_Z_Alignment_and_Fusion.py`                 | Step 3                        | **yes**  | NCC-based overlap estimation. Output: `Fusion/` (boundary layers only). |
| 3    | `Step3_Commit_Fusion_to_Transforms.py`            | —                             | optional | Copy boundary layers from `Fusion/` back into `Transforms/`. Run this only when downstream stages read `Transforms/` as a complete stack. |
| 4    | `Step4_Intra_Section_Rigid_Stitching.py`          | Intra-Section Rigid Stitching | optional | Build a per-Z global canvas from the strips. In the official ANTs release this runs **after** Inter-Section NonRigid Stitching (different convention from the Elastix-based demo) — it keeps peak memory at one acquisition strip per rank. |

Each script processes at most one acquisition strip (~2560 × 50000 px) at a time. `Step2` additionally holds two overlapping tiles × 55 boundary layers per strip for NCC.

## 3. Single-workstation tutorial (no MPI)

Every script calls `MPI.COMM_WORLD`, which falls back to a single rank (`rank=0, size=1`) when launched without `mpirun` / `srun`. The whole pipeline therefore runs on one workstation out of the box; §4 shows how to scale the same scripts across ranks.

### 3.1 Prepare the data layout

```text
data/
  raw/
    <sample>_CH1_<strip_id>/
      <sample>_<global_layer:05d>_<strip_id>_CH1.tif
      ...
  projection/
    <strip_id>/
      <sample>_Maxprojection_<section:05d>_1.tif   # head projection for lowwer overlapping region of n-Section
      <sample>_Maxprojection_<section:05d>_2.tif   # tail projection for uppper overlapping region of n+1-Section
  roi/
    <sample>_ROI.txt
    <sample>_ROI.txt.change
```

`Step1` walks one directory above `autopipeline.root_dir`, so `projection/` and the per-strip folders must be siblings.

### 3.2 Edit `config.json`

The shipped `config.json` uses relative paths from the project root (where you launch `Run_Pipeline.py`) and points at the default `data/` and `results/` layout from §3.1. For a first run:

```bash
mkdir -p data/roi data/raw/projection   # place your inputs per §3.1
mkdir -p results                        # pipeline writes here
```

The default `config.json` looks like this:

```json
{
  "common": {
    "sample_name": "250606",
    "job_id":      "250606",
    "ch_id":       "CH1",
    "roi_file_path":        "data/roi/250606_ROI.txt",
    "roi_change_file_path": "data/roi/250606_ROI.txt.change",
    "begin_section": 1,
    "end_section":   2,
    "dof":   240,
    "roi_size": 2000
  },
  "autopipeline": {
    "root_dir":      "data/raw/projection/",
    "output_dir":    "results/",
    "raw_height":    240,
    "ants_threads":  16,
    "worker_num":    4
  },
  "fusion": {
    "input_path":   "results/Transforms/",
    "output_path":  "results/Fusion/",
    "bit_depth":    16,
    "ncc_step":     3,
    "resize_method": 1
  },
  "stitch": {
    "input_path":  "results/Transforms/",
    "output_path": "results/Stitched/"
  }
}
```

To customise, copy `config.json` to `config.local.json` and edit:

- **paths**: any `*_path` / `root_dir` / `output_dir`; use absolute paths if needed.
- **range**: `common.begin_section` / `common.end_section`; defaults `1`–`2` are for preview.
- **tuning**: `autopipeline.ants_threads`, `fusion.ncc_step`, etc. See §5.

Then pass `-c config.local.json` instead of `-c config.json` in §3.3.

Invariants that the scripts assume:

```text
common.sample_name       == common.job_id
common.ch_id             == "CH1"
autopipeline.raw_height  == common.dof
fusion.input_path        == <autopipeline.output_dir>/Transforms
stitch.input_path        == fusion.input_path
```

### 3.3 Run the four steps in order

```bash
# Step 1 — ANTs SyN registration on overlapping projections + depth-decaying
#          per-layer deformation propagation. Writes results/Transforms/.
python Step1_XY_Alignment_and_Nonlinear_Propagation.py \
    -c config.local.json --mode static

# Step 2 — NCC-based Z fusion on the section boundary. Writes results/Fusion/
#          (boundary layers only).
python Step2_Z_Alignment_and_Fusion.py -c config.local.json

# Step 3 — (optional) overwrite results/Transforms/ with results/Fusion/.
#          Skip if nothing downstream reads Transforms/ as a complete stack.
python Step3_Commit_Fusion_to_Transforms.py -c config.local.json --dry-run
python Step3_Commit_Fusion_to_Transforms.py -c config.local.json -w 4

# Step 4 — (optional) intra-Section rigid strip stitching into a per-Z canvas.
#          Skip if downstream consumers read per-strip TIFFs directly.
python Step4_Intra_Section_Rigid_Stitching.py -c config.local.json --dry-run
python Step4_Intra_Section_Rigid_Stitching.py -c config.local.json
```

`--dry-run` is supported by `Step3` and `Step4`: it prints what would be done without touching the filesystem, useful for verifying config / path sanity.

Each command blocks until completion. Step 1 is by far the slowest (ANTs SyN per pair); Steps 2–4 are dominated by I/O.

### 3.4 Outputs

```text
results/
  Transforms/<sample>_CH1_<strip_id>/...          # Step 1 + Step 3 overwrite
  Global_SyN_Grid8/<pair_id>/...                  # Step 1 deformation fields, previews
  Fusion/<sample>_CH1_<strip_id>/...              # Step 2 - boundary TIFFs only
  Stitched/<sample>_<global_layer:05d>_CH1.tif    # Step 4 - one full canvas per Z
```

`Fusion/` holds only the boundary overlap layers. After Step 3, `Transforms/` becomes the non-overlapping union of Step 1 outputs and Step 2 fused boundaries. Step 4 consumes the rewritten `Transforms/` and writes per-Z canvases into `Stitched/`.

## 4. MPI tutorial (multi-rank)

Run the **exact same scripts** with `mpirun` (or `srun`) as a prefix. The pipeline is intentionally MPI-first in its design (every script partitions work by MPI rank), so no code changes are needed.

### 4.1 Quick MPI run

```bash
mpirun -np 4 python Step1_XY_Alignment_and_Nonlinear_Propagation.py \
    -c config.local.json --mode static
mpirun -np 4 python Step2_Z_Alignment_and_Fusion.py            -c config.local.json
mpirun -np 4 python Step3_Commit_Fusion_to_Transforms.py       -c config.local.json -w 4
mpirun -np 4 python Step4_Intra_Section_Rigid_Stitching.py       -c config.local.json
```

### 4.2 Sequential wrapper (`Run_Pipeline.py`)

The wrapper script runs Steps 1–4 in order with one shared config. It stops on the first non-zero exit code unless `--keep-going` is set.

```bash
export RUN_XY_ANTS=1          # Step 1
export RUN_Z_FUSION=1         # Step 2
export RUN_Z_FUSIONTOTRANS=1  # Step 3 (set 0 to skip)
export RUN_XY_STITCH=1        # Step 4 (set 0 to skip)
export PIPELINE_LAUNCHER="mpirun -np 4"

python Run_Pipeline.py -c config.local.json
```

The wrapper launches each child step **once** under the prefix given by `PIPELINE_LAUNCHER` / `--launcher`. **Do not** launch the wrapper itself with `mpirun` / `srun` — that would multiply the whole pipeline, not parallelise it.

### 4.3 SLURM example

```bash
#!/bin/bash
#SBATCH --job-name=di-aslm-ants
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -euo pipefail
source activate diASLM

export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PIPELINE_LAUNCHER="srun -n ${SLURM_NTASKS}"

cd /path/to/di-ASLM-Stitcher-official
python Run_Pipeline.py -c config.local.json
```

### 4.4 Choosing `-np`

- One acquisition strip (~2560 × 50000 px) is the largest per-rank resident buffer. Step 2 additionally needs ~2 × 55 boundary layers per strip.
- Pick `-np` so each rank has enough RAM for one strip plus ANTs scratch. With the defaults and 16-bit images, ~16 GB per rank is a safe lower bound.
- `mpirun -np 4` is an example only. The `NodeSemaphore` caps concurrent ANTs runs per node, not arbitrary stack allocation.
- All MPI ranks must see the same input, output, config, and lock directories (shared filesystem / NFS / Lustre).

## 5. Configuration reference

Top-level keys in `config.json`:

| Key            | Used by                    | Purpose                                              |
| -------------- | -------------------------- | ---------------------------------------------------- |
| `common`       | Step1, Step2, Step3, Step4 | sample name, channel, ROI files, Z-range             |
| `autopipeline` | Step1                      | projection dir, output dir, geometry, ANTs threads   |
| `fusion`       | Step2, Step3               | Transforms ↔ Fusion paths, NCC params, wavelet flags |
| `stitch`       | Step4                      | Transforms → Stitched path                           |

Required invariants (repeated here for quick lookup):

```text
common.sample_name       == common.job_id
common.ch_id             == "CH1"
autopipeline.raw_height  == common.dof
fusion.input_path        == <autopipeline.output_dir>/Transforms
stitch.input_path        == fusion.input_path
```

## 6. File map

```text
di-ASLM-Stitcher-official/
  Step1_XY_Alignment_and_Nonlinear_Propagation.py   # paper Step 1 + Step 2
  Step2_Z_Alignment_and_Fusion.py                   # paper Step 3
  Step3_Commit_Fusion_to_Transforms.py              # optional
  Step4_Intra_Section_Rigid_Stitching.py              # optional, runs last
  Run_Pipeline.py                       # sequential wrapper (MPI)
  modules/
    node_semaphore.py
    image_corrector.py
  config.json
  README.md                  ← this file
  requirements.txt
```

* **For a more detailed Chinese-language manual and tutorial please contact us via email.**

# License

This repository is licensed under Apache-2.0; see `LICENSE` at the repository root. Third-party tools keep their own licenses: elastix is Copyright 2014 University Medical Center Utrecht and contributors, licensed under Apache-2.0, and is not bundled here.

