"""Crop a fixed region of interest (ROI) from every frame of a time-lapse TIFF
series, distributed across MPI ranks.

The acquisition parameters at the top of the file are normally injected by the
PBS submission script. Each rank processes a disjoint subset of the selected
frame indices and writes the cropped frame to ``output_path``.
"""

import os
import numpy as np
import skimage.io as io
from PIL import Image
from mpi4py import MPI
import subprocess
from datetime import datetime
import sys
import re

# ---------------------------------------------------------------------------
# Parameters (normally supplied by the PBS submission script)
# ---------------------------------------------------------------------------
folder_path =  "./CH1/" # input directory of the raw CH1 images
output_path =  "./crop/" # output directory of the cropped images (input of 1_Max_projection4Overlap.py)
sample_name = "250319"
start = 1  # first frame index to process (inclusive)
end = 76560  # last frame index to process (inclusive)
debug_flag = 0

if not os.path.exists(output_path):
    os.makedirs(output_path, exist_ok=True)

comm = MPI.COMM_WORLD  # MPI communicator spanning all launched processes
rank = comm.Get_rank()  # identifier of the current process
size = comm.Get_size()  # total number of processes in the communicator

files = os.listdir(folder_path)
# Extract the frame index from each file name using a regular expression
pattern = f"{sample_name}_(\d+)_CH1.tif"
numbers = []
for tif_file in files:
    match = re.search(pattern, tif_file)
    if match:
        numbers.append(int(match.group(1)))

# Sort the extracted frame indices in ascending order
sorted_numbers = sorted(numbers)
file_slice = [num for num in sorted_numbers if start <= num <= end]

current_slice_num = len(file_slice)
pre_slice_num = end - start + 1

if debug_flag == 1:
    full_range = set(range(start, end+1))
    set_file_slice = set(file_slice)
    missing_num = full_range - set_file_slice
    print(f"Missing frame indices detected, please verify the following:")
    print(f"{missing_num}")
else:
    task_num = current_slice_num
    for rank_num in range(rank, task_num, size):
        if rank_num % size == rank:
            number = file_slice[rank_num]
            if debug_flag == 1:
                print(f'Frame index handled by the current process: {number}-{rank}')
            else:
                #if number % 320 > 1 and  number % 320 < 266:
                i_format = f"{number:05d}"
                image_file = f"{folder_path}{sample_name}_{i_format}_CH1.tif"
                img = io.imread(image_file)
                # 16-bit to 8-bit conversion
                #min_16bit = 0
                #max_16bit = 4095
                #min_16bit = np.min(img)
                #max_16bit = np.max(img)
                #img = 255 * ((img - min_16bit) / (max_16bit - min_16bit))
                #img = img.astype(np.uint8)
                img_crop = img[47000:60500,2500:23000]
                output_file = f"{output_path}{sample_name}_{i_format}_CH1.tif"
                io.imsave(output_file,img_crop)


comm.Barrier()  # wait for all processes to finish
print(f"Process {rank} finished")
