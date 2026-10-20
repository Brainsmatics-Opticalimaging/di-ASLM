import os
from mpi4py import MPI
import subprocess
import time

start_time = time.time()

folder_path =  "./Max_projection" # input directory of the maximum projections (output of 1_Max_projection4Overlap.py)
output_path =  "./Registration" # output directory of the elastix registration results (input of Step 2)
sample_name = 250319
deformation_filename = 'testparm_BSplineTransform.txt'
deformation_path = os.path.join(".", deformation_filename) # elastix parameter file (shipped at the repository root)
start_section = 1
end_section = 121  
debug_flag = 0



comm = MPI.COMM_WORLD 
rank = comm.Get_rank() 
size = comm.Get_size() 

# The number of registration tasks equals the number of slices minus one
task_num = end_section - start_section
# All registration tasks: image 2 of one slice is registered against image 1 of the
# neighbouring slice; e.g. indices 101..149, where the last task is 149_2 vs 150_1
all_section = [num for num in range(start_section,end_section)]
task_allocation = []
# 2-D list holding the task indices to be distributed, e.g. [[101], ..., [149]]
for k in range(task_num):
    task_allocation.append([all_section[k]])
# Distribute the task indices across the ranks: rank r handles every size-th task
# starting at index r (the rank identity is assigned by the cluster scheduler)
for rank_num in range(rank, task_num, size):
    if rank_num % size == rank: # verify the task-to-rank assignment
        num = task_allocation[rank_num][0] # task index handled by the current process, used to locate the images
        #num = int(num)
        if debug_flag == 1:
            print(f"ranknum:{rank},tasknum:{num}")
        if debug_flag == 0:
		# load the maximum projection (image 2) of the upper slice
            max_proj_up_name   = f"{sample_name}_Maxprojection_{num}_2.tif"
		# load the maximum projection (image 1) of the corresponding lower slice
            max_proj_down_name = f"{sample_name}_Maxprojection_{num+1}_1.tif"
            max_proj_up_path = f"{folder_path}/{max_proj_up_name}"
            max_proj_down_path = f"{folder_path}/{max_proj_down_name}"
		# output directory for the registration result
            output_filename = f"tranpara_{num}-{num+1}"
            output_whole_file = f"{output_path}/{output_filename}"
            if not os.path.exists(output_whole_file):
                os.makedirs(output_whole_file, exist_ok=True)
		# run elastix as a system call; each rank performs one registration task
            subprocess.run(['elastix', '-f', max_proj_up_path, '-m', max_proj_down_path, '-p', deformation_path ,'-out',output_whole_file])

# wait until all processes have finished
comm.Barrier() 
if rank == 0:
    print("All processes finished.")
    end_time = time.time()
    time = int(end_time - start_time)
    print(f"Time:{time}")
