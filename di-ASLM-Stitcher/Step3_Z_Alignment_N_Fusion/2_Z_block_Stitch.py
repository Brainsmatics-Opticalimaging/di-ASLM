"""Stitch the fused blocks back into whole XY images.

Every fused block written by ``1_Z_Fusion_blockwise.py`` is placed back at its
original XY position in order to rebuild the full field of view, one layer at a
time. The layers are distributed over MPI ranks.
"""

import numpy as np
import tifffile
import tifffile as tiff
# from mpi4py import MPI   # MPI disabled for the single-machine demo
import os
import re
import time
# Stitch the fused redundant blocks back into whole XY images

start_time = time.time()
# ---------------------------------------------------------------------------
# Input / output paths (generic relative defaults)
# ---------------------------------------------------------------------------
input_path = "../../demo_data/demo_Stitcher/block_z" # directory holding the fused TIFF blocks (output of 1_Z_Fusion_blockwise.py)
output_path = "../../demo_data/demo_Stitcher/stitch_z" # directory for the stitched TIFF images
##### Parameters #####
Sample_name = '260314'       # sample identifier
x_num = 2560                 # width [px]
y_num = 1000                 # length [px]
ROI_size = 2000              # block size in px (main accuracy/speed trade-off)
DOF = 240                    # layers acquired per slice  320: 108 um    160: 54 um
Bit_depth = 16            # image bit depth: 8 -> 8 bit, 16 -> 16 bit (must match the fused blocks)


def remove_duplicates(arr):
    seen = set()
    result = []
    for item in arr:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result

if DOF == 160:
    Overlap = 30
if DOF == 240:
    Overlap = 55
if not os.path.exists(output_path):
    os.makedirs(output_path, exist_ok=True)


# Main processing: the layers are distributed over the MPI ranks
# MPI disabled for the single-machine demo; uncomment the three lines below
# (and the mpi4py import above) to restore multi-rank execution.
# comm = MPI.COMM_WORLD
# rank = comm.Get_rank()
# size = comm.Get_size()
rank = 0  # single-machine demo
size = 1  # single-machine demo
comm = None


files = os.listdir(input_path)
# Extract the slice and block indices from the file names with a regular expression
pattern = f"{Sample_name}_(\d+)_(\d+)_(\d+).tif"
slice = []
x = []
y = []
for tif_file in files:
    match = re.search(pattern, tif_file)
    if match:
        slice.append(int(match.group(1)))
        x.append(int(match.group(2)))
        y.append(int(match.group(3)))

# De-duplicate and sort the extracted indices
slice = remove_duplicates(slice)
x = remove_duplicates(x)
y = remove_duplicates(y)
sorted_slice = sorted(slice)
sorted_x = sorted(x)
sorted_y = sorted(y)
task_num = len(sorted_slice) * Overlap*2
# Minimum and maximum values
min_slice = sorted_slice[0]
max_slice = sorted_slice[-1]
min_x = sorted_x[0]
max_x = sorted_x[-1]
min_y = sorted_y[0]
max_y = sorted_y[-1]
parsexy_tasknum = []
for i in sorted_slice:
    for j in range(Overlap*2):
        parsexy_tasknum.append([i,j])

for rank_num in range(rank, task_num, size):
    if rank_num % size == rank:
        sec_number = parsexy_tasknum[rank_num][0] # slice index of the current task
        number = sec_number * DOF - Overlap+1 # layer index of the first redundant layer of this slice
        z = parsexy_tasknum[rank_num][1] # index of the layer inside the redundant stack
        #Full_image = np.zeros(y_num,x_num)
        if Bit_depth == 8:
            Full_image = np.zeros((y_num,x_num ), dtype=np.uint8)
        if Bit_depth == 16:
            Full_image = np.zeros((y_num,x_num ), dtype=np.uint16)
        for x_index in sorted_x:
            for y_index in sorted_y:
                start_read = time.time()
                Stack_name = f"{Sample_name}_{sec_number}_{x_index}_{y_index}.tif"
                block_path = os.path.join(input_path, Stack_name)
                if os.path.exists(block_path):
                    with tiff.TiffFile(block_path) as tif:
                        image_block = tif.pages[z].asarray()
                        block_size_x = image_block.shape[1]
                        block_size_y = image_block.shape[0]
                    x_start = x_index * ROI_size
                    y_start = y_index * ROI_size
                    x_end = x_start + block_size_x
                    y_end = y_start + block_size_y
                Full_image[y_start:y_end,x_start:x_end] = image_block
        full_slice_num = number + z
        output_name = f"{Sample_name}_{full_slice_num:05d}_CH1.tif"
        tifffile.imwrite(f'{output_path}/{output_name}', Full_image)
        #print(f"Current task: {rank_num}, slice index: {number}")
        print(f"Completed slice: {full_slice_num}")
end = time.time()
elapsed = end - start_time
print(f"Total runtime: {elapsed} s")
