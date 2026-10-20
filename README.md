# DI-ASLM

We recommend using a conda environment over a virtual environment. This repository is the official PyTorch code for the DI-ASLM system.

Our code is based on Matlab and Python.

# Update Plan

- [x] Image preprocessing pipeline 

- [x] DI-ASLM-Stitcher for Inter-Slice NonRigid Stitching（Demo）
- [ ] DI-ASLM-Stitcher for Inter-Slice NonRigid Stitching（Offical）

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

## Intra-Slice Rigid Stitching and Oblique-plane Shear Correction

Run the Rigid_Stitching_n_Shear_Correction.m file in MATLAB:

```
Rigid_Stitching_n_Shear_Correction.m
```

## DI-ASLM-Stitcher for Inter-Slice NonRigid Stitching（Demo）

This tool performs 3D non-rigid stitching to correct misalignments between adjacent image slices within a Z-stack. The process consists of three sequential steps to achieve precise alignment in both XY and Z dimensions.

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
Apply the refined deformation field to transform all original image of slices, run:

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
