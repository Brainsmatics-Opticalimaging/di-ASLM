"""Fuse the overlapping layers between neighbouring z-slices, block by block.

The images produced by Step 2 are split into ``ROI_size x ROI_size`` blocks. For
every slice pair, the redundant layers of the two neighbouring blocks are matched
by normalised cross correlation (NCC), blended with a linear distance-weighted
ramp and the fused stack is stretched back to ``2 * Overlap`` layers before being
written out. The blocks are distributed over MPI ranks.
"""

import numpy as np
import tifffile
import tifffile as tiff
import SimpleITK as sitk
from skimage.transform import resize
# from mpi4py import MPI   # MPI disabled for the single-machine demo
import scipy.ndimage
import subprocess
from PIL import Image
import pywt
import os
import re
import gc
import time
import skimage.io as io
from scipy.ndimage import zoom

# ---------------------------------------------------------------------------
# Input / output paths (generic relative defaults)
# ---------------------------------------------------------------------------
input_path = "../../demo_data/demo_Stitcher/Final/" # directory of the XY-registered whole images (Step 2 output)
output_path = "../../demo_data/demo_Stitcher/block_z/" # directory of the fused blocks, shaped (ROI_size, ROI_size, 2 * Overlap); input of 2_Z_block_Stitch.py

##### Acquisition settings #####
Sample_name = '260314'     # sample identifier
DOF = 240                  # layers acquired per slice  320: 108 um    160: 54 um
x_num = 2560               # width of the input image [px]
y_num = 1000               # height of the input image [px]

##### Processing range #####
Begin_section = 141     # first slice
End_section =  141      # last slice

##### Parameters #####
Bit_depth = 16             # image bit depth: 8 -> 8 bit, 16 -> 16 bit (must match the Step 2 output)
ROI_size = 2000             # block size in px (main accuracy/speed trade-off; 2000 for images of about 20000 x 20000)
NCC_Step = 3               # step of the NCC search over the redundant layers (3 by default; smaller is more accurate but slower)
resize_method = 3          # interpolation used for the z-stretch: 1 -> linear, 3 -> cubic B-spline

#### Intermediate output switches ####
ROI_Flag = 0                 # write the block-wise intermediate results: 0 -> no, 1 -> yes
ADD_Flag = 0                 # write the blended result: 0 -> no, 1 -> yes
STITCH_Flag = 0              # write the stitched result: 0 -> no, 1 -> yes
RESIZE_Flag = 0              # write the stretched result: 0 -> no, 1 -> yes
Enhance_Flag = 0             # wavelet signal enhancement: 0 -> off, 1 -> on
Debug_flag = 0               # debug output: 0 -> off, 1 -> on

# Wavelet parameters used to equalise the brightness between the redundant blocks
# (only relevant when the enhancement is enabled; defaults are used otherwise)
Wavelet = 'haar'             #
Level = 1
Threshold = 35
Factor = 1.2
#######################################################################################

def resize_image_itk(np_array, newSize, resamplemethod=sitk.sitkNearestNeighbor):
    itkimage = sitk.GetImageFromArray(np.ascontiguousarray(np_array))
    resampler = sitk.ResampleImageFilter()
    originSize = itkimage.GetSize()  # size of the original voxel block
    originSpacing = itkimage.GetSpacing()
    newSize = np.array(newSize,float)
    factor = originSize / newSize
    newSpacing = originSpacing * factor
    newSize = newSize.astype(int) # the spacing cannot be an integer
    resampler.SetReferenceImage(itkimage)  # target image defining the resampling grid
    resampler.SetSize(newSize.tolist())
    resampler.SetOutputSpacing(newSpacing.tolist())
    resampler.SetTransform(sitk.Transform(3, sitk.sitkIdentity))
    resampler.SetInterpolator(resamplemethod)
    itkimgResampled = resampler.Execute(itkimage)  # resampled image
    np_arrayResampled = sitk.GetArrayFromImage(itkimgResampled)
    return np_arrayResampled

# Apply a wavelet transform enhancement to a single image layer
def enhance_layer(img, wavelet, level, threshold, factor):
    # Wavelet decomposition
    coeffs = pywt.wavedec2(img, wavelet, level=level)
    coeffs_H = list(map(lambda x: pywt.threshold(x, threshold, mode='soft') * factor if isinstance(x, np.ndarray) else x, coeffs))
    # Reconstruct the image
    enhanced_img = pywt.waverec2(coeffs_H, wavelet)
    return enhanced_img
#######################################################################################

if DOF == 160:
    Overlap = 30 # number of redundant layers
    NCC_num = 15 # up to 15 similarity values are stored
if DOF == 240:
    Overlap = 55
    NCC_num = 28

# Main processing: the block-wise fusion is distributed over the MPI ranks
# MPI disabled for the single-machine demo; uncomment the three lines below
# (and the mpi4py import above) to restore multi-rank execution.
# comm = MPI.COMM_WORLD
# rank = comm.Get_rank()
# size = comm.Get_size()
rank = 0  # single-machine demo
size = 1  # single-machine demo
comm = None
start_time = time.time()

if not os.path.exists(output_path):
    os.makedirs(output_path, exist_ok=True)

files = os.listdir(input_path)
# Extract the slice index from each file name with a regular expression
pattern = f"{Sample_name}_(\d+)_CH1.tif"
numbers = []
for tif_file in files:
    match = re.search(pattern, tif_file)
    if match:
        numbers.append(int(match.group(1)))

##### Initialisation #####
group_x_num = np.ceil(x_num / ROI_size).astype(int) # number of blocks along x
group_y_num = np.ceil(y_num / ROI_size).astype(int) # number of blocks along y
block_num = group_x_num * group_y_num # total number of blocks
step = block_num * 2
parsexy_tasknum = [] # position (x, y) and slice index of every pending block; used as the task list
for k in range(Begin_section,End_section+1):
    for i in range(group_x_num):
        for j in range(group_y_num):
            check_file = f"{output_path}{Sample_name}_{k}_{i}_{j}.tif" # slice index + block coordinates (x, y)
            if not os.path.exists(check_file):
                parsexy_tasknum.append([i,j,k])
task_num = len(parsexy_tasknum) # total number of tasks = number of slices * number of blocks
print(f"Error_num:{task_num}")

for rank_num in range(rank, task_num, size):
    if rank_num % size == rank:
        sec_number = parsexy_tasknum[rank_num][2] # slice index of the block assigned to the current process
        number = sec_number * DOF - Overlap + 1 # layer index of the first redundant layer of this slice
        group_x = parsexy_tasknum[rank_num][0]
        group_y = parsexy_tasknum[rank_num][1]
        if Debug_flag == 1:
            print(f'Stitched Result output: {number}-{group_x}-{group_y}-{rank}')
        if Debug_flag == 0:
            # Check whether the block lies inside the image; blocks at the border are clipped
            if (group_x + 1) * ROI_size > x_num and (group_y + 1) * ROI_size <= y_num: # x overflow
                # Recompute the remaining block size from its top-left and bottom-right corners
                rows = [group_x * ROI_size , x_num]
                columns = [group_y * ROI_size , (group_y + 1) * ROI_size]
            elif (group_y + 1) * ROI_size > y_num and (group_x + 1) * ROI_size <= x_num: # y overflow
                rows = [group_x * ROI_size , (group_x + 1) * ROI_size ]
                columns = [group_y * ROI_size , y_num]
            elif (group_x + 1) * ROI_size > x_num and (group_y + 1) * ROI_size > y_num: # x and y overflow
                rows = [group_x * ROI_size , x_num]
                columns = [group_y * ROI_size , y_num]
            else: # no overflow
                rows = [group_x * ROI_size , (group_x + 1) * ROI_size]
                columns = [group_y * ROI_size , (group_y + 1) * ROI_size]
            # Size of the (possibly clipped) block
            rows_size = rows[1] - rows[0]
            columns_size = columns[1] - columns[0]
            # Initialise the redundant stacks of the upper slice (image 2) and of the lower
            # slice (image 1), shaped [c, w, h]; they are used for the NCC matching and for
            # the z-corrected fusion
            if Bit_depth == 8:
                stack_up = np.zeros((Overlap, columns_size, rows_size), dtype=np.uint8)
                stack_down = np.zeros((Overlap, columns_size, rows_size), dtype=np.uint8)
            if Bit_depth == 16:
                stack_up = np.zeros((Overlap, columns_size, rows_size), dtype=np.uint16)
                stack_down = np.zeros((Overlap, columns_size, rows_size), dtype=np.uint16)
            for i in range(Overlap):
                # Read the redundant layers of the upper slice (image 2), from the first to
                # the last one, cropped to the current block (rows x columns)
                num1 = number + i
                file_name1 = f"{Sample_name}_{num1:05d}_CH1.tif"
                file_path_up = os.path.join(input_path, file_name1)
                with tiff.TiffFile(file_path_up) as tif_up: # open the full redundant layer [c, w, h]
                    #page = tif_up.pages[0]
                    # extract the block data
                    block_img1  = [tif_up.pages[0].asarray()[columns[0]:columns[1], rows[0]:rows[1]]]
                block_img1 = np.array(block_img1)
                stack_up[i] = block_img1 # [w, h] stored into [c, w, h]; upper redundant block complete
                if num1 % DOF == 0: # all redundant layers have been read, e.g. 16131-16160
                    for j in range(Overlap): 
                        # Read the redundant block of the lower slice (image 1); same procedure as above
                        num2 = num1 + j + 1
                        file_name2 = f"{Sample_name}_{num2:05d}_CH1.tif"
                        file_path_down = os.path.join(input_path, file_name2)
                        with tiff.TiffFile(file_path_down) as tif_down:
                            block_img2 = [tif_down.pages[0].asarray()[columns[0]:columns[1], rows[0]:rows[1]]]
                        block_img2 = np.array(block_img2)
                        stack_down[j] = block_img2 # lower redundant block complete
                        if num2 % DOF == Overlap:
                            break
            # First ROI stack (upper slice)
            First_section_ROI = stack_up
            # Second ROI stack (lower slice)
            Second_section_ROI = stack_down
            # Calculate the layer of maximum similarity
            max_sim_layer = np.zeros((NCC_num, 2)) # holds up to NCC_num similarity values
            First_section_ROI = First_section_ROI.transpose(2, 1, 0) # [c,w,h] ---> [h,w,c]
            Second_section_ROI = Second_section_ROI.transpose(2, 1, 0)
            A = Second_section_ROI[:, :, 0] # first layer of the lower slice (image 1), used as the template
            # Variables used by the NCC computation
            A_mean = A.mean()
            count = 0
            for l in range(1, Overlap+1,NCC_Step): # walk over the redundant layers of the upper slice with the chosen step
                count += 1
                B = First_section_ROI[:, :, l - 1]  # layer index = l - 1
                B_mean = B.mean()
                ncc = np.sum((A - A_mean) * (B - B_mean)) / np.sqrt(np.sum((A - A_mean) ** 2) * np.sum((B - B_mean) ** 2))
                # Result matrix holding the layer index and its NCC value
                max_sim_layer[count - 1, 0] = l 
                max_sim_layer[count - 1, 1] = ncc
            max_value, max_index = max_sim_layer[:, 1].max(), max_sim_layer[:, 1].argmax()
            max_slice = max_sim_layer[max_index, 0] # layer index of the maximum
            redundancy = Overlap - max_slice # Pz: z-shift that registers the lower slice onto the upper one
            redundancy = int(redundancy)
            # The block boundaries have already been clipped above, so the four branches
            # below are redundant (kept from the original implementation)
            if (group_x + 1) * ROI_size > x_num and (group_y + 1) * ROI_size <= y_num: # x overflow
                # The upper slice (image 2) and the lower slice (image 1) are split into four
                # parts ABCD; B and C are blended into E, and AED is written out
                # Part A [h,w,c], c ranging from 0 to Overlap - redundancy
                First_rest_section = np.array(First_section_ROI[ : , :, 0 : Overlap - redundancy])
                # Part B
                First_fusion_section = np.array(First_section_ROI[ : , :, Overlap - redundancy : Overlap])
                # Part C
                Second_fusion_section = np.array(Second_section_ROI[ : ,  : , 0 : redundancy])
                # Part D
                Second_rest_section = np.array(Second_section_ROI[ : ,  : , redundancy : Overlap])
                # Matrix E, same size as C and D
                fused_image = np.ones((x_num - group_x * ROI_size, ROI_size, redundancy))
            elif (group_x + 1) * ROI_size <= x_num and (group_y + 1) * ROI_size > y_num:
                First_rest_section = np.array(First_section_ROI[: ,  : , 0 : Overlap - redundancy])
                First_fusion_section = np.array(First_section_ROI[: ,  : , Overlap - redundancy : Overlap])
                Second_fusion_section = np.array(Second_section_ROI[ :, : , 0 : redundancy])
                Second_rest_section = np.array(Second_section_ROI[ : , :, redundancy : Overlap])
                fused_image = np.ones((ROI_size, y_num - group_y * ROI_size, redundancy))
            elif (group_x + 1) * ROI_size > x_num and (group_y + 1) * ROI_size > y_num:
                First_rest_section = np.array(First_section_ROI[ : ,   :, 0 : Overlap - redundancy])
                First_fusion_section = np.array(First_section_ROI[ : , : , Overlap - redundancy : Overlap])
                Second_fusion_section = np.array(Second_section_ROI[ :, : , 0 : redundancy])
                Second_rest_section = np.array(Second_section_ROI[  :,   :, redundancy : Overlap])
                fused_image = np.ones((x_num - group_x * ROI_size, y_num - group_y * ROI_size, redundancy))
            else:
                First_rest_section = np.array(First_section_ROI[ : ,  : , 0 :  Overlap - redundancy])
                First_fusion_section = np.array(First_section_ROI[ : ,   : , Overlap - redundancy : Overlap])
                Second_fusion_section = np.array(Second_section_ROI[  : ,  : , 0 : redundancy])
                Second_rest_section = np.array(Second_section_ROI[ : ,  : , redundancy : Overlap])
                fused_image = np.ones((ROI_size, ROI_size, redundancy))
            if ROI_Flag == 1:
                # Save the four blocks ABCD to verify the result
                # Convert the first rest section to images
                for k in range(First_rest_section.shape[2]):
                    folderName_fusion = f'First_Rest_Section_{group_x + 1}_{group_y + 1}'
                    if not os.path.isdir(folderName_fusion):
                        os.makedirs(folderName_fusion)
                    Image.fromarray(First_rest_section[:, :, k]).save(f'{folderName_fusion}/blended_image{k + 1}.tif')

                # Convert the first fusion section to images
                for k in range(First_fusion_section.shape[2]):
                    folderName_fusion = f'First_Fusion_Section_{group_x + 1}_{group_y + 1}'
                    if not os.path.isdir(folderName_fusion):
                        os.makedirs(folderName_fusion)
                    Image.fromarray(First_fusion_section[:, :, k]).save(f'{folderName_fusion}/blended_image{k + 1}.tif')

                # Convert the second fusion section to images
                for k in range(Second_fusion_section.shape[2]):
                    folderName_fusion = f'Second_Fusion_Section_{group_x + 1}_{group_y + 1}'
                    if not os.path.isdir(folderName_fusion):
                        os.makedirs(folderName_fusion)
                    Image.fromarray(Second_fusion_section[:, :, k]).save(
                        f'{folderName_fusion}/blended_image{k + 1}.tif')

                # Convert the second rest section to images
                for k in range(Second_rest_section.shape[2]):
                    folderName_fusion = f'Second_Rest_Section_{group_x + 1}_{group_y + 1}'
                    if not os.path.isdir(folderName_fusion):
                        os.makedirs(folderName_fusion)
                    Image.fromarray(Second_rest_section[:, :, k]).save(f'{folderName_fusion}/blended_image{k + 1}.tif')
            if Enhance_Flag == 1:
                # Enhance First_rest_section
                for k in range(First_rest_section.shape[2]):
                    First_rest_section[:, :, k] = enhance_layer(First_rest_section[:, :, k], Wavelet, Level, Threshold, Factor)
                # Enhance First_fusion_section
                for k in range(First_fusion_section.shape[2]):
                    First_fusion_section[:, :, k] = enhance_layer(First_fusion_section[:, :, k], Wavelet, Level, Threshold, Factor)
            shape1 =  First_fusion_section.shape
            shape2 =  Second_fusion_section.shape
            shape3 = fused_image.shape
            #print(f"First_fusion_section: {shape1}, Second_fusion_section: {shape2}, fused_image: {shape3}")

            # Compute the fused image E: ABCD --> AED
            for z in range(redundancy):
                # Distance-weighted blend factor
                weight = z / (redundancy + 1)
                if Bit_depth == 8:
                    fused_image[:, :, z] = np.round(First_fusion_section[:, :, z] * (1 - weight) + Second_fusion_section[:, :, z] * weight).astype(np.uint8)
                if Bit_depth == 16:
                    fused_image[:, :, z] = np.round(First_fusion_section[:, :, z] * (1 - weight) + Second_fusion_section[:, :, z] * weight).astype(np.uint16)
                # Save the fused image when ADD_Flag is set
                if ADD_Flag == 1:
                    folderName_add = f'Result_add_{group_x + 1}_{group_y + 1}'
                    if not os.path.isdir(folderName_add):
                        os.makedirs(folderName_add)
                    Image.fromarray(fused_image[:, :, z]).save(f'{folderName_add}/blended_image{z + 1}.tif')
            if redundancy == 0: # Pz is zero, so B and C do not exist and AD is written directly
                Stacked_Image = np.concatenate((First_rest_section, Second_rest_section), axis=2)
            else: # Pz is non-zero: write AED
                Stacked_Image = np.concatenate((First_rest_section, fused_image, Second_rest_section), axis=2)
            # Shape of the stacked image
            x, y, Z_size = Stacked_Image.shape
            # Target z size and corresponding scaling factor
            resize_z = Overlap * 2
            scale = resize_z / Z_size
            # Two stretching options
            if resize_method == 1:
            # 3-D scaling with the zoom function
                resize_image = zoom(Stacked_Image, (1, 1, scale), order=1)  # order=1 corresponds to linear interpolation
            if resize_method == 3:
                # Multi-threaded BSpline resampling. The equivalent SciPy call
                # (`scipy.ndimage.zoom(Stacked_Image, (1, 1, scale), order=3)`)
                # is ~5x slower on the demo blocks.
                resize_image = resize_image_itk(Stacked_Image.transpose(2, 1, 0),
                                                [x, y, resize_z], sitk.sitkBSpline).transpose(2, 1, 0)
            resize_image = resize_image.transpose(2, 1, 0) # [c,w,h] --> [h,w,c] for tifffile.imwrite
            if STITCH_Flag == 1:
                # Save every layer of the original redundant block
                # Loop over all layers of Stacked_Image
                for k in range(Stacked_Image.shape[2]):
                    # Build the folder name from group_x and group_y
                    folderName_fusion = f'Result_stitch_{group_x + 1}_{group_y + 1}'
                    # Create the folder if it does not exist yet
                    if not os.path.isdir(folderName_fusion):
                        os.makedirs(folderName_fusion)
                    # Save each layer as a TIFF image in the folder, stored as [c, w, h]
                    Image.fromarray(Stacked_Image[:, :, k]).save(f'{folderName_fusion}/blended_image{k + 1}.tif')
            output_section = (number // DOF) + 1
            #output_num = number - 54
            output_name = f"{Sample_name}_{output_section}_{group_x}_{group_y}.tif"
            # Cubic interpolation can overshoot slightly below 0 / above the dtype
            # range; clip before casting so that negative values do not wrap around.
            if Bit_depth == 8:
                resize_image = np.clip(np.rint(resize_image), 0, 255).astype(np.uint8)
            if Bit_depth == 16:
                resize_image = np.clip(np.rint(resize_image), 0, 65535).astype(np.uint16)
            tifffile.imwrite(f'{output_path}/{output_name}',resize_image) # stored as [h, w, c]
            variables_to_delete = [
                'resize_image', 'block_img1', 'stack_up', 'stack_down',
                'First_section_ROI', 'Second_section_ROI', 'First_rest_section',
                'First_fusion_section', 'Second_fusion_section', 'Second_rest_section',
                'fused_image'
            ]

            for var in variables_to_delete:
                del globals()[var]

            gc.collect()

print(f"Time: {int(time.time() - start_time)} s")

# Entry point (kept commented out in the original code; the file is run under MPI)
#if __name__ == '__main__':
#    main()
