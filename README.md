# DI-ASLM

We recommend using a conda environment over a virtual environment. This repository is the official PyTorch code for the DI-ASLM system.

Our code is based on Matlab and Python.

# Update Plan

- [x] Image preprocessing pipeline 

- [x] DI-ASLM-Stitcher for Inter-section NonRigid Stitching（Demo）
- [x] DI-ASLM-Stitcher for Inter-section NonRigid Stitching（Offical）

# Setup repository and environment

```
# clone our repository
git clone git@github.com:Brainsmatics-Opticalimaging/di-ASLM.git

# Create a Conda Environment
conda create --name diASLM

# Activate the Conda Environment
conda activate diASLM

# Install Required Packages
pip install -r requirements.txt
```

# Complete Preprocessing Pipeline Tutorial

## Decoding 

Setup .mp4 file path. Decode using ffmpeg.exe by run the decode_gpu.m demo file in MATLAB:

```
decode_gpu.m
```

## **Reslicing &  Deconvolution** for Dual-illumination Optical Path Fusion

Run the Reslice_n_Deconv.m file in MATLAB:

```
Reslice_n_Deconv.m
```

Note: the function file of **mean_deconv.m**  is needed for runing Reslice_n_Deconv.m file.

## Intra-Section Rigid Stitching and Oblique-plane Shear Correction

Run the Rigid_Stitching_n_Shear_Correction.m file in MATLAB:

```
Rigid_Stitching_n_Shear_Correction.m
```

## DI-ASLM-Stitcher for Inter-Section NonRigid Stitching（Demo）

This tool performs 3D non-rigid stitching to correct misalignments between adjacent image Sections within a Z-stack. The process consists of three sequential steps to achieve precise alignment in both XY and Z dimensions.

* **Note:** This demo  version uses elastix as an example method for non-rigid deformation  field generation, for illustrative purposes only. The manuscript’s final implementation uses ANTs; the official code release will use ANTs and will be made available later.

**Input Data Requirement:**

- Input images must be named in the format: `SampleName_i_CH1.tif`
  - `i` represents the Z-index (image number).
  - `CH1` indicates the fluorescence channel.
- For custom datasets, ensure consistent adherence to this naming convention.

### **Step 1: XY Plane Alignment Via Overlapping region**

Navigate to the `Step1_XY_Plane_Alignment` directory ,and run all commands one by one.

```
cd ../Step1_XY_Plane_Alignment
```

**0. Crop Images (Optional) **

If pre-cropping of the image data is required, run:

```
python 0_crop.py
```

**1. Generate Overlap Projection Pairs**
Create paired MIP images from the overlapping region to guide alignment. Specify the Z-range for the overlapping region (e.g., `55`), run:

```
python 1_Max_projection4Overlap.py
```

**2. Calculate Initial XY Deformation Field**
Uses `Elastix` (`elastix.exe`) to align the MIP pairs and compute the initial XY deformation field, run:

```
python 2_XY_Align.py
```

*Note: This script may utilize MPI for parallel computation on distributed  systems. For single-machine use, you can disable related MPI features.*

### Step 2: XY Deformation Field Nonlinear Propagation

Navigate to the `Step2_XY_Deform_Nonlinear_Propagation` directory,and run all commands one by one.

```
cd ../Step2_XY_Deform_Nonlinear_Propagation
```

**1. Propagate the Deformation Field**

Apply nonlinear propagation to the initial field from Step 1, run:

```
python 1_XY_deform_filed_propagation.py
```

*This script processes the deformation field based on Elastix's TXT file format.*

**2. Apply the Final XY Transformation**
Apply the refined deformation field to transform all original image of Sections, run:

```
python 2_Transform.py
```

*This step uses `Elastix's` `transformix.exe` to perform the image transformations.*

### **Step 3: Z Alignment & Fusion**

Navigate to the `Step3_Z_Alignment_N_Fusion` directory, and run all commands one by one.

```
cd ../Step3_Z_Alignment_N_Fusion
```

**1. Block-wise Z Fusion**
Perform Z alignment and fusion on the overlap region volume in manageable blocks to handle large datasets efficiently, run:

```
python 1_Z_Fusion_blockwise.py
```

**2. Stitch Blocks into Final Volume of Overlap Region**
Seamlessly reassemble the processed sub-blocks, run:

```
python 2_Z_block_Stitch.py
```

------

**Final Output:** After completing all three steps, you will have a fully stitched,  corrected 3D image stack ready for downstream analysis or visualization.

# DI-ASLM-Stitcher (Official)

ANTs-based inter-section non-rigid stitching and Z-fusion for DI-ASLM = image stacks. 

Implements the post-MATLAB-stitching stages of the DI-ASLM pipeline: adjacent sections are registered on their overlapping projections, the deformation field is propagated across depth, the Z-overlap is blended, and the strip stacks are assembled into a global XY canvas.

All four scripts share one JSON config (`config.json`). Memory is managed per acquisition strip (~2560 × 50000 px). The full pipeline works on a single workstation without MPI; MPI is used only to scale the same scripts across multiple ranks / nodes.

## 1. Setup

Linux is the supported platform. `modules/node_semaphore.py` uses POSIX`fcntl`, so the pipeline is **not** supported on native Windows; edit on Windows and run on Linux (or WSL).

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
| 4    | `Step4_Intra_Section_Rigid_Stitching.py`          | Intra-Section Rigid Stitching | optional | Build a per-Z global canvas from the strips. In the official ANTs release this runs **after** the non-rigid inter-section alignment (different convention from the Elastix-based demo) — it keeps peak memory at one acquisition strip per rank. |

Each script processes at most one acquisition strip (~2560 × 50000 px) at a time. `Step2` additionally holds the two overlapping stacks (~2 × 55 boundary
layers per strip) for NCC.

## 3. Single-workstation tutorial (no MPI) 

Every script calls `MPI.COMM_WORLD`, which falls back to a single rank (`rank=0, size=1`) when launched **without** `mpirun` / `srun`. This means the
whole pipeline runs on one workstation out of the box — perfect for debugging, small datasets, or previewing a single strip. The MPI section at the bottom shows how to scale the exact same scripts across multiple ranks.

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

`Step1` walks one directory above `autopipeline.root_dir`, so the`projection/` folder and the per-strip folders must be siblings.

### 3.2 Edit `config.json`

The shipped `config.json` already points at the default `data/` and `results/`
layout from §3.1 using **relative paths from the project root** (the directory
where you launch `Run_Pipeline.py`). For a quick first run you only need to:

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

To customise for your environment, copy `config.json` to `config.local.json`and edit either:

- **path fields** (any `*_path` / `root_dir` / `output_dir`) — replace the relative `data/...` and `results/...` with absolute paths to your locations;
- **range fields** (`common.begin_section`, `common.end_section`) — the Section span to process; defaults `1`–`2` are for previewing, raise them once you
  confirm a single section looks right;
- **tuning fields** (`autopipeline.ants_threads`, `fusion.ncc_step`, …) — see §5 for the full list and the invariants below.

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
- Pick `-np` so each rank has enough RAM for one strip plus ANTs scratch. With the defaults above and 16-bit images, ~16 GB per rank is a safe lower
  bound.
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
  README_ANTs_Stitching.md   ← detailed reference
  requirements.txt
```

* **For a more detailed Chinese-language manual and tutorial please contact us via email.**
