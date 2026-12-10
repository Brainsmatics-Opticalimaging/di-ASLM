import os
import re
import time
from PIL import Image
import numpy as np
import skimage.io as io

Image.MAX_IMAGE_PIXELS = None
# Once the slice depth and the overlap (redundant layers) of the acquisition
# have been confirmed, only the input and output paths below need to be changed.
# Demo paths below are relative to this script's directory.

def main():
    start_time = time.time()
    folder_path = "../../demo_data/demo_Stitcher/crop/"  # input directory (update to your own path)
    output_path = "../../demo_data/demo_Stitcher/Max_projection/"  # output directory
    sample_name = "260314"
    tif_files = os.listdir(folder_path)
    # Extract the frame index from each file name using a regular expression
    pattern = r"_(\d+)\_CH1.tif"
    numbers = []
    for tif_file in tif_files:
        match = re.search(pattern, tif_file)
        if match:
            numbers.append(int(match.group(1)))
    if not os.path.exists(output_path):
        os.makedirs(output_path, exist_ok=True)
    # Sort the extracted frame indices in ascending order
    sorted_numbers = sorted(numbers)
    #print(f"{numbers}")
    # First layer index of the sorted series
    first_number = sorted_numbers[0]
    last_number = sorted_numbers[-1]
    print("First layer index:", first_number)

    # Divide the layer index by the number of layers per slice (240) to obtain the
    # slice index together with the layer position inside that slice.
    First_quotient = first_number // 240     # quotient; quotient + 1 gives the first slice index
    First_remainder = first_number % 240      # remainder; layer position within the first slice

    Last_quotient = last_number // 240     # quotient; quotient + 1 gives the last slice index
    Last_remainder = last_number % 240      # remainder; layer position within the last slice
    if Last_remainder == 0: # a zero remainder confirms the slice count; report the totals
        All_Section = Last_quotient - First_quotient # total number of slices, used as the loop bound below
        print("First slice index:", First_quotient+1)
        print("Last slice index:", Last_quotient)
        print("Total number of slices to process:", Last_quotient - First_quotient )
        # Branch on the remainder
    if First_remainder == 1: # a remainder of 1 confirms the data range is valid
        for section in range(All_Section):
            print("Current slice index:",section)
	    # Maximum projection: read the first image, then compare each following image and keep the per-pixel maximum (memory-limited; trades time for space)
            number = section*240 + first_number
            file_name = f"{sample_name}_{number:05d}_CH1.tif"  # build the file name
            file_path = os.path.join(folder_path, file_name)  # full file path
            max_image = io.imread(file_path)
            max_value_set_image = np.array(max_image) # initialise an array of the same size to hold the maximum projection

            # Read the 55 layers of the current slice and compare them
            for i in range(1,55):
                # Build the image file name
                num = number + i
                file_name = f"{sample_name}_{num:05d}_CH1.tif"
                # Read the image
                current_image = io.imread(os.path.join(folder_path, file_name))
                current_image_array = np.array(current_image)
                # Compare pixel by pixel and keep the maximum value
                max_value_set_image = np.maximum(max_value_set_image, current_image_array)
		# The first pass over the 55 leading redundant layers is complete; save this maximum projection
                if num % 240 == 55:
                    output_name = f"{sample_name}_Maxprojection_{First_quotient+section+1}_1.tif"
                    io.imsave(os.path.join(output_path, output_name), max_value_set_image)
		# Read the first layer of the next (trailing) overlap and start the second maximum projection of this slice from offset 131 (derived from a slice length of 160 = 30 overlap + 100 core + 30 overlap)
                    number2 = num + 131
                    print("num",num)
                    print("number2",number2)
                    file_name = f"{sample_name}_{number2:05d}_CH1.tif"  # build the file name
                    file_path = os.path.join(folder_path, file_name)  # full file path
                    max_image = io.imread(file_path)
                    max_value_set_image = np.array(max_image)
                    print("Completed:",output_name)
		 # Read the 55 layers of the second pass one by one and compare them
                    for i in range(1,55):
                        # Build the image file name
                        num2 = number2 + i
                        file_name = f"{sample_name}_{num2:05d}_CH1.tif"
                        # Read the image
                        current_image = io.imread(os.path.join(folder_path, file_name))
                        current_image_array = np.array(current_image)
                        # Compare pixel by pixel and keep the maximum value
                        max_value_set_image = np.maximum(max_value_set_image, current_image_array)
                    output_name = f"{sample_name}_Maxprojection_{First_quotient + section + 1}_2.tif"
                    io.imsave(os.path.join(output_path, output_name), max_value_set_image)
                    print("Completed:", output_name)
    else:
            # The remainder is not 1: the data range is invalid
            print("Please check the file count; the initial file name is incorrect")
    print(f"Time: {int(time.time() - start_time)} s")

if __name__ == "__main__":
    main()

