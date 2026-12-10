"""Propagate the in-plane deformation fields along z.

For every slice pair registered in Step 1, the corresponding B-spline
deformation field is attenuated with a sigmoid profile and written out as one
deformation field per layer, so that the deformation applied to the 3-D stack
grows smoothly with depth.
"""

from matplotlib import pyplot as plt
import numpy as np
import math
import os
import time

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
# Input: registration results produced by Step 1, one folder per slice pair
root_directory = '../../demo_data/demo_Stitcher/Registration/'
# Output: sigmoid-attenuated (propagated) deformation fields
new_root_directory = '../../demo_data/demo_Stitcher/Transformation/'
# Prefix of the indexed deformation field folder, e.g. 'tranpara_70-71'
file_prefix = '/tranpara_'
initial_section = 141
final_section = 141
# File name prefix and extension of the generated deformation fields
new_file_prefix = 'Transform_deformation_'
new_file_extension = '.txt'
file_name = '/TransformParameters.0.txt'
# Number of B-spline parameters, as stated in the generated deformation field file
NumberOfParameters = 506  # demo pair tranpara_141-142 (GridSize 23 x 11 x 2)

start_time = time.time()

# Total number of slices to process
cycle_num = final_section - initial_section + 1
# Initialise the parameter vector
result_params = [0] * NumberOfParameters

if not os.path.exists(new_root_directory):
    os.makedirs(new_root_directory, exist_ok=True)

# Attenuation factor of the current layer: z is the layer index (0-239) and the
# returned value decreases monotonically from 1 to 0.
def sigmoid_function(z):
    fz =((-(1 / (1 + math.exp(-(0.06 * (z - 120)))))) + 1)
    return fz

# Iterate over all slices and propagate their deformation fields
for k in range(cycle_num):
    # tranpara_xxx-xxx
    current_filename = f'{file_prefix}{initial_section+k}-{initial_section+k+1}'
    #current_filename = f'{file_prefix}'
    current_filepath = root_directory + current_filename + file_name    # path of the corresponding deformation field file

    # Read the whole content of the k-th deformation field file into a list
    filek = current_filepath
    fidk = open(filek, 'r')
    contentk = fidk.readlines()
    fidk.close()

    # Extract the line holding the TransformParameters values
    transform_param_linek = [line for line in contentk if '(TransformParameters' in line][0]

    # Match the numeric values with a regular expression
    import re
    matchesk = re.findall('(-?\d+\.\d+)', transform_param_linek)

    # Convert the matched strings to floats
    paramsk = [float(x) for x in matchesk]
    # Generate 240 deformation field files, one per layer of the slice
    for m in range(240):
        slice_num = (initial_section + k) * 240 + m + 1;  # deformation field index, expressed as the layer index along z
        new_filename = f'{new_file_prefix}{slice_num}{new_file_extension}' # Transform_deformation_XXXXX.txt
        new_filepath = new_root_directory + new_filename # full file path
        fileID = open(new_filepath, 'w')
        sigmoid = sigmoid_function(m) # attenuation factor of the current layer

        paramsk_new = [i * sigmoid for i in paramsk] # apply the same attenuation to every deformation parameter

        # Copy the file header
        for i, line in enumerate(contentk):
            fileID.write(line)
            if f'(NumberOfParameters {NumberOfParameters})' in line:
                break  # stop copying the header
        # Write the new TransformParameters line from the attenuated values
        fileID.write('(TransformParameters')
        for i in range(len(paramsk_new) - 1):
            fileID.write(f' {paramsk_new[i]:.6f}')
        fileID.write(f' {paramsk_new[-1]:.6f})\n')  # the last value is written separately to append the closing bracket

        # Copy the remaining part of the file
        for i in range(contentk.index(transform_param_linek) + 1, len(contentk)):
            fileID.write(contentk[i])

        fileID.close()
        print(f'Done. Generated deformation field file {slice_num}')

print(f'Time: {int(time.time() - start_time)} s')
