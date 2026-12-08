import numpy as np
import tifffile
import tifffile as tiff
import SimpleITK as sitk
from skimage.transform import resize
from mpi4py import MPI
import scipy.ndimage
import subprocess
from PIL import Image
import pywt
import os
import re
import gc
import skimage.io as io
from scipy.ndimage import zoom
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
import argparse

# 定义输入和输出的路径
# 这些只是兜底默认值;运行时 load_config_and_update_globals() 会按 config.json
# 覆盖。建议保留与 config.json 同步的占位符,方便阅读代码时一眼看出数据流
# (input 在 data/, output 在 results/),避免误导。
input_path = "results/Transforms/"  # 输入XY配准后整张图像目录
output_path = "results/Fusion/"     # 输出融合后子块（ROI_size,ROI_size,60）目录 60为固定两倍冗余层数 2*30

# ROI 文件路径
ROI_FILE_PATH = "data/roi/250606_ROI.txt"
ROI_CHANGE_FILE_PATH = "data/roi/250606_ROI.txt.change"

#####成像信息设置###########
Sample_name = '250606'     #样本编号
DOF = 240                  #每刀成像深度  320：108um    160：54um

#####处理范围###########
Begin_section = 1       # 起始刀
End_section =  140         # 结束刀

#####参数设置###########
Bit_depth = 16              # 图像位数 8：8bit 16：16bit
ROI_size = 2000             # 网格分块大小（影响精度和速度的重要参数 2000-图size[20000,20000]）
NCC_Step = 3               # NCC计算步进 一般设置3 越小计算越精确，时间越久 用于省略相似性计算的图 每3张计算一次
Cache_Size = 200           # 缓存读取的条带图像数量，避免重复读取。建议 >= 2 * Overlap
resize_method = 1          # Z方向拉伸插值方法 1：线性插值 3：三阶B样条插值

####中间结果输出########
ROI_Flag = 0                 #分块结果输出标志 0：不输出 1：输出
ADD_Flag = 0                 #融合结果输出标志 0：不输出 1：输出
STITCH_Flag = 0              #拼接结果输出标志 0：不输出 1：输出
RESIZE_Flag = 0              #拉伸结果输出标志 0：不输出 1：输出
Enhance_Flag = 0             #小波变换增强信号 0：不开启 1：开启
Debug_flag = 0               #调试标志        0：不开启 1：开启

# 平均冗余块间亮度用 小波变换参数（开启时设置，正常情况下为默认值）
Wavelet = 'haar'             #
Level = 1
Threshold = 35
Factor = 1.2

# =========================================================
# JSON Config Loader
def load_config_and_update_globals(config_path):
    global input_path, output_path, ROI_FILE_PATH, ROI_CHANGE_FILE_PATH
    global Sample_name, DOF, Begin_section, End_section
    global Bit_depth, ROI_size, NCC_Step, Cache_Size, resize_method
    global ROI_Flag, ADD_Flag, STITCH_Flag, RESIZE_Flag, Enhance_Flag, Debug_flag
    global Wavelet, Level, Threshold, Factor
    global Debug_Sections
    Debug_Sections = []
    
    if not os.path.exists(config_path): return
    
    try:
        with open(config_path, 'r') as f:
            data = json.load(f)
        print(f"Loading config from {config_path}...")
        
        if 'common' in data:
            c = data['common']
            if 'roi_file_path' in c: ROI_FILE_PATH = c['roi_file_path']
            if 'roi_change_file_path' in c: ROI_CHANGE_FILE_PATH = c['roi_change_file_path']
            if 'sample_name' in c: Sample_name = c['sample_name']
            if 'dof' in c: DOF = c['dof']
            if 'begin_section' in c: Begin_section = c['begin_section']
            if 'end_section' in c: End_section = c['end_section']
            if 'roi_size' in c: ROI_size = c['roi_size']

        if 'fusion' in data:
            fu = data['fusion']
            if 'input_path' in fu: input_path = fu['input_path']
            if 'output_path' in fu: output_path = fu['output_path']
            if 'bit_depth' in fu: Bit_depth = fu['bit_depth']
            if 'ncc_step' in fu: NCC_Step = fu['ncc_step']
            if 'cache_size' in fu: Cache_Size = fu['cache_size']
            if 'resize_method' in fu: resize_method = fu['resize_method']
            if 'debug_sections' in fu: Debug_Sections = fu['debug_sections']
            
            if 'flags' in fu:
                fl = fu['flags']
                if 'roi' in fl: ROI_Flag = fl['roi']
                if 'add' in fl: ADD_Flag = fl['add']
                if 'stitch' in fl: STITCH_Flag = fl['stitch']
                if 'resize' in fl: RESIZE_Flag = fl['resize']
                if 'enhance' in fl: Enhance_Flag = fl['enhance']
                if 'debug' in fl: Debug_flag = fl['debug']
                
            if 'wavelet' in fu:
                wv = fu['wavelet']
                if 'name' in wv: Wavelet = wv['name']
                if 'level' in wv: Level = wv['level']
                if 'threshold' in wv: Threshold = wv['threshold']
                if 'factor' in wv: Factor = wv['factor']
    except Exception as e:
        print(f"Error loading config: {e}")

# Parse args and load
parser = argparse.ArgumentParser()
parser.add_argument('-c', '--config', default='', help='Config file path')
args, _ = parser.parse_known_args()
if os.path.exists(args.config):
    load_config_and_update_globals(args.config)
# =========================================================

if DOF == 160:
    Overlap = 30 # 冗余层数
    NCC_num = 15 # 最多可存放15个相似性结果
elif DOF == 240:
    Overlap = 55
    NCC_num = 28
else:
    Overlap = 55
    NCC_num = 28

# Define the enhance_layer function to perform wavelet transform enhancement on a single image layer
def enhance_layer(img, wavelet, level, threshold, factor):
    # 执行小波分解
    coeffs = pywt.wavedec2(img, wavelet, level=level)
    coeffs_H = list(map(lambda x: pywt.threshold(x, threshold, mode='soft') * factor if isinstance(x, np.ndarray) else x, coeffs))
    # 重构图像
    enhanced_img = pywt.waverec2(coeffs_H, wavelet)
    return enhanced_img

# Define the read_roi_data function
def read_roi_data(roi_file_path, roi_change_file_path):
    roi_tasks = []
    
    def parse_file(file_path, is_change=False):
        if not os.path.exists(file_path):
            return
        with open(file_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 6:
                    continue
                try:
                    section_idx = int(parts[0])
                    x_range = parts[2].split('-')
                    y_range = parts[4].split('-')
                    
                    task = {
                        'section': section_idx,
                        'x_start': int(x_range[0]),
                        'x_end': int(x_range[1]),
                        'y_start': int(y_range[0]),
                        'y_end': int(y_range[1]),
                        'is_change': is_change
                    }
                    roi_tasks.append(task)
                except Exception as e:
                    print(f"Error parsing line: {line}. Error: {e}")

    # parse_file(roi_file_path) # 暂时只读取 change 文件，根据用户需求
    # parse_file(roi_change_file_path, is_change=True)
    
    if os.path.exists(roi_change_file_path):
        print(f"Reading ROI from Change File: {roi_change_file_path}")
        parse_file(roi_change_file_path, is_change=True)
    else:
        print(f"ROI Change file NOT found. Using Original ROI File: {roi_file_path}")
        parse_file(roi_file_path, is_change=False)
        
    return roi_tasks

def load_tiff_stack(file_list):
    """
    按顺序读取tif列表到一个3D numpy数组中 (Z, H, W)
    """
    if not file_list:
        return None
        
    # 读取第一张获取尺寸和类型
    img0 = tiff.imread(file_list[0])
    z = len(file_list)
    h, w = img0.shape
    dtype = img0.dtype
    
    # 预分配内存
    stack = np.zeros((z, h, w), dtype=dtype)
    stack[0] = img0
    
    for i in range(1, z):
        stack[i] = tiff.imread(file_list[i])
        
    return stack

def fusion_process(First_section_ROI, Second_section_ROI, Overlap, NCC_Step, NCC_num, Bit_depth, 
                   Enhance_Flag=0, Wavelet='haar', Level=1, Threshold=35, Factor=1.2,
                   ROI_Flag=0, ADD_Flag=0, group_x=0, group_y=0, sec_number=-1,y_start=0):
    
    # Input is now assumed to be (H, W, Z) or (W, H, Z) directly passed in
    # Transpose logic removed from inside the function to allow caller control
    
    # Check if this section is in debug list
    is_debug_section = (sec_number in Debug_Sections) if 'Debug_Sections' in globals() else False
    if is_debug_section:
        ROI_Flag = 1 # Force output debug blocks
    
    # ------------------ Debug Output ------------------
    if is_debug_section:
        debug_dir = os.path.join(output_path, "Debug_Check", str(sec_number))
        os.makedirs(debug_dir, exist_ok=True)
        # Check by max projection or center slice
        # Save MIP of both stacks
        # Assuming Data is (H, W, Z), MIP over Z axis=2 gives (H, W) view
        MIP_UP = np.max(First_section_ROI, axis=2)
        MIP_DOWN = np.max(Second_section_ROI, axis=2)
        
        # Use a consistent naming. Since we don't know exact 'group_y' index if pixels passed, just use generic if 0
        suffix = f"Block_{group_y}_{y_start}" if group_y > 0 else f"_{y_start}"
        
        # Warning: writing H, W image. ImageJ opens as (Y, X). If X,Y swapped, it looks rotated.
        tiff.imwrite(os.path.join(debug_dir, f"Sec{sec_number}_{suffix}_MIP_UP.tif"), MIP_UP)
        tiff.imwrite(os.path.join(debug_dir, f"Sec{sec_number}_{suffix}_MIP_DOWN.tif"), MIP_DOWN)
        
        # Save full stacks for manual inspection (Transpose back to ZHW for saving as standard Stack)
        tiff.imwrite(os.path.join(debug_dir, f"Sec{sec_number}_{suffix}_Stack_UP.tif"), First_section_ROI.transpose(2, 0, 1))
        tiff.imwrite(os.path.join(debug_dir, f"Sec{sec_number}_{suffix}_Stack_DOWN.tif"), Second_section_ROI.transpose(2, 0, 1))
    # --------------------------------------------------

    # NCC Calculation
    A = Second_section_ROI[:, :, 0]
    A_mean = A.mean()
    max_sim_layer = np.zeros((NCC_num, 2))
    count = 0
    
    for l in range(1, Overlap + 1, NCC_Step):
        count += 1
        B = First_section_ROI[:, :, l - 1]
        B_mean = B.mean()
        # Avoid division by zero
        denom = np.sqrt(np.sum((A - A_mean) ** 2) * np.sum((B - B_mean) ** 2))
        if denom == 0:
            ncc = 0
        else:
            ncc = np.sum((A - A_mean) * (B - B_mean)) / denom
        
        max_sim_layer[count - 1, 0] = l
        max_sim_layer[count - 1, 1] = ncc
        
    max_value, max_index = max_sim_layer[:, 1].max(), max_sim_layer[:, 1].argmax()
    max_slice = max_sim_layer[max_index, 0]
    redundancy = int(Overlap - max_slice)
    
    # Slicing
    h, w, _ = First_section_ROI.shape
    
    if (group_x + 1) * ROI_size > w and (group_y + 1) * ROI_size <= h: # x超过
        First_rest_section = np.array(First_section_ROI[ : , :, 0 : Overlap - redundancy])
        First_fusion_section = np.array(First_section_ROI[ : , :, Overlap - redundancy : Overlap])
        Second_fusion_section = np.array(Second_section_ROI[ : ,  : , 0 : redundancy])
        Second_rest_section = np.array(Second_section_ROI[ : , :, redundancy : Overlap])
        fused_image = np.ones((h - group_y * ROI_size, w, redundancy)) # Note: dims handled by inputs
    else:
        # Standard case (handled by input slicing)
        First_rest_section = np.array(First_section_ROI[ : ,  : , 0 :  Overlap - redundancy])
        First_fusion_section = np.array(First_section_ROI[ : ,   : , Overlap - redundancy : Overlap])
        Second_fusion_section = np.array(Second_section_ROI[  : ,  : , 0 : redundancy])
        Second_rest_section = np.array(Second_section_ROI[ : ,  : , redundancy : Overlap])
        fused_image = np.ones((h, w, redundancy))
    
    # ROI_Flag debug output (Kept same)
    if ROI_Flag == 1 or is_debug_section:
        # Determine output base folder
        # If debug section, put in specific debug folder, else use generic logic
        if is_debug_section:
            base_debug = os.path.join(output_path, "Debug_Check", str(sec_number), f"Block_{group_y}_Decomp")
        else:
            base_debug = output_path # Or relative path as before

        for k in range(First_rest_section.shape[2]):
            if is_debug_section:
                folderName_fusion = os.path.join(base_debug, 'First_Rest')
            else:
                folderName_fusion = f'First_Rest_Section_{group_x + 1}_{group_y + 1}'

            if not os.path.isdir(folderName_fusion): os.makedirs(folderName_fusion,exist_ok=True)
            Image.fromarray(First_rest_section[:, :, k]).save(f'{folderName_fusion}/blended_image{k + 1}.tif')
            
        for k in range(First_fusion_section.shape[2]):
            if is_debug_section:
                folderName_fusion = os.path.join(base_debug, 'First_Fusion')
            else:
                folderName_fusion = f'First_Fusion_Section_{group_x + 1}_{group_y + 1}'

            if not os.path.isdir(folderName_fusion): os.makedirs(folderName_fusion,exist_ok=True)
            Image.fromarray(First_fusion_section[:, :, k]).save(f'{folderName_fusion}/blended_image{k + 1}.tif')
            
        for k in range(Second_fusion_section.shape[2]):
            if is_debug_section:
                folderName_fusion = os.path.join(base_debug, 'Second_Fusion')
            else:
                folderName_fusion = f'Second_Fusion_Section_{group_x + 1}_{group_y + 1}'

            if not os.path.isdir(folderName_fusion): os.makedirs(folderName_fusion,exist_ok=True)
            Image.fromarray(Second_fusion_section[:, :, k]).save(f'{folderName_fusion}/blended_image{k + 1}.tif')
            
        for k in range(Second_rest_section.shape[2]):
            if is_debug_section:
                folderName_fusion = os.path.join(base_debug, 'Second_Rest')
            else:
                folderName_fusion = f'Second_Rest_Section_{group_x + 1}_{group_y + 1}'

            if not os.path.isdir(folderName_fusion): os.makedirs(folderName_fusion,exist_ok=True)
            Image.fromarray(Second_rest_section[:, :, k]).save(f'{folderName_fusion}/blended_image{k + 1}.tif')

    # Enhance_Flag
    if Enhance_Flag == 1:
        for k in range(First_rest_section.shape[2]):
            First_rest_section[:, :, k] = enhance_layer(First_rest_section[:, :, k], Wavelet, Level, Threshold, Factor)
        for k in range(First_fusion_section.shape[2]):
            First_fusion_section[:, :, k] = enhance_layer(First_fusion_section[:, :, k], Wavelet, Level, Threshold, Factor)

    # Fusion
    for z in range(redundancy):
        weight = z / (redundancy + 1)
        if Bit_depth == 8:
            fused_image[:, :, z] = np.round(First_fusion_section[:, :, z] * (1 - weight) + Second_fusion_section[:, :, z] * weight).astype(np.uint8)
        elif Bit_depth == 16:
            fused_image[:, :, z] = np.round(First_fusion_section[:, :, z] * (1 - weight) + Second_fusion_section[:, :, z] * weight).astype(np.uint16)
        
        if ADD_Flag == 1:
            folderName_add = f'Result_add_{group_x + 1}_{group_y + 1}'
            if not os.path.isdir(folderName_add): os.makedirs(folderName_add,exist_ok=True)
            Image.fromarray(fused_image[:, :, z]).save(f'{folderName_add}/blended_image{z + 1}.tif')

    if redundancy == 0:
        Stacked_Image = np.concatenate((First_rest_section, Second_rest_section), axis=2)
    else:
        Stacked_Image = np.concatenate((First_rest_section, fused_image, Second_rest_section), axis=2)
        
    return Stacked_Image

def downsample_with_padding(stack, factor=4):
    # 1. 记录原始数据类型 (例如 uint16)
    original_dtype = stack.dtype
    
    z, h, w = stack.shape
    
    # 2. 计算需要填充的量
    pad_h = (factor - h % factor) % factor
    pad_w = (factor - w % factor) % factor
    
    # 3. 执行填充
    stack_padded = np.pad(stack, ((0, 0), (0, pad_h), (0, pad_w)), mode='edge')
    
    # 4. 获取新尺寸
    _, new_h_padded, new_w_padded = stack_padded.shape
    
    # 5. 重塑并求平均 (此时 res 会变成 float64)
    res = stack_padded.reshape(
        z, 
        new_h_padded // factor, factor, 
        new_w_padded // factor, factor
    ).mean(axis=(2, 4))
    
    # 6. 关键步骤：四舍五入并转回原始类型
    # 使用 np.round 确保 4.7 变成 5 而不是直接截断成 4
    return np.round(res).astype(original_dtype)

# Define the main function to perform the operations described in the MATLAB code
comm = MPI.COMM_WORLD # 获取通信域对象
rank = comm.Get_rank() # 获取当前进程的编号
size = comm.Get_size() # 获取通信域内的进程总数

if rank == 0:
    if not os.path.exists(output_path):
        os.makedirs(output_path, exist_ok=True)

comm.Barrier()

# 1. 扫描所有 Section 任务 from ROI file (Rank 0 Only & Broadcast)
all_fusion_tasks = None
x_num = 0

roi_task_list = read_roi_data(ROI_FILE_PATH, ROI_CHANGE_FILE_PATH)
roi_dict = {t['section']: t for t in roi_task_list}
if rank == 0:
    # 2. 生成所有需要融合的任务列表 (Task List)
    all_fusion_tasks = []

    # 对每一层进行处理
    for k in range(Begin_section, End_section + 1):
        current_roi = roi_dict.get(k)
        next_roi = roi_dict.get(k + 1)
        
        # 必须有当前层的 ROI 才能定位
        if not current_roi:
            print(f"Skipping Section {k}: No ROI data found.")
            continue
        
        # 如果下一层缺失，使用当前层作为替身进行计算（防止Crash），或者跳过
        if not next_roi:
            print(f"Warning: Section {k+1} ROI missing, assuming same as Section {k}.")
            next_roi = current_roi
            continue

        # 计算全局 Y 范围 (Global Y Range) - 按照当前层的 ROI 指定范围直接分配任务
        # 如：00001 Y 62-88 -> 任务为 Y Block 62 到 87
        y_start_block = current_roi['y_start']
        y_end_block = current_roi['y_end'] + 1

        if Debug_flag == 1:
            print(f"Section {k} Task Range: Block {y_start_block} - {y_end_block}")
        
        for gj in range(y_start_block, y_end_block):
            # 计算当前分块在 Global Canvas 中的绝对坐标
            # 假设 ROI Y 指的是 Block Index
            target_global_y_start = gj * ROI_size
            target_global_y_end = (gj + 1) * ROI_size
            
            task = {
                'section': k,
                'group_y': gj, # 保持兼容性，对应 block index
                'block_range': f"{gj}-{gj+1}", # 用于记录： "62-63"
                'global_y_start': target_global_y_start,
                'global_y_end': target_global_y_end,
                'canvas_h': ROI_size, # 固定高度
                'roi_up': current_roi,
                'roi_down': next_roi
            }
            all_fusion_tasks.append(task)
            
    # 获取图像宽度 x_num (从第一张有效图)
    try:
        first_sec = Begin_section
        tmp_dir_name = os.path.join(input_path, str(first_sec))
        for dirpath,dirnames,filenames in os.walk(tmp_dir_name):
            for filename in filenames:
                if filename.endswith('tif'):
                    with tiff.TiffFile(os.path.join(tmp_dir_name,filename)) as tif_obj:
                        # page.shape is (H, W)
                        x_num = tif_obj.pages[0].shape[1]
                    break
            if x_num != 0:break
    except Exception as e:
        print(f"Error getting image width: {e}")

    task_num = len(all_fusion_tasks)
    print(f"Total Fusion Tasks: {task_num}; Image Width: {x_num}")

# Broadcast tasks and x_num to all ranks
all_fusion_tasks = comm.bcast(all_fusion_tasks, root=0)
x_num = comm.bcast(x_num, root=0)
task_num = len(all_fusion_tasks)# 3. MPI 任务分发 - 基于 Section 的全量处理模式
# 创建锁文件夹
lock_dir = os.path.join(output_path, "locks")
if rank == 0:
    if os.path.exists(lock_dir):
        os.system(f"rm -rf {lock_dir}/*")
    if not os.path.exists(lock_dir):
        os.makedirs(lock_dir, exist_ok=True)
comm.Barrier()

# 按 Section 分组任务
section_tasks = OrderedDict()
for t in all_fusion_tasks:
    s = t['section']
    if s not in section_tasks:
        section_tasks[s] = []
    section_tasks[s].append(t)

# 动态任务分配：所有 Rank 尝试抢占 Section 进行处理
sections = list(section_tasks.keys())
n_sections = len(sections)

def load_full_stack_threaded(file_paths):
    if not file_paths: return None 
    valid_files = [f for f in file_paths if os.path.exists(f)]
    if not valid_files: return None
    
    with ThreadPoolExecutor(max_workers=4) as executor:
        images = list(executor.map(tiff.imread, valid_files))
    if not images: return None
    return np.array(images)

for i in range(n_sections):
    sec_number = sections[i]
    
    # 获取该 Section 下的所有 Block 任务
    tasks = section_tasks[sec_number]

    current_secinfo = roi_dict.get(sec_number)
    next_secinfo = roi_dict.get(sec_number + 1)
    if not current_secinfo or not next_secinfo:
        print(f'[Rank {rank}] Cannot find roi data with section:{sec_number}-{sec_number + 1}')
        continue
    
    # 遍历该层的所有 Block 任务
    for task in tasks:
        gj = task['group_y']
        
        # 细粒度锁：锁定具体的 Section + Block (gj)
        lock_name = f"{sec_number}_{gj}.lock"
        lock_path = os.path.join(lock_dir, lock_name)
        
        lock_fd = None
        try:
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except OSError:
            continue # 已被其他 Rank 抢占
        
        try:
            print(f'[Rank {rank}] Processing Section {sec_number} Block {gj}...')
            
            # 1. 构建针对该 Block (gj) 的文件路径
            # 结构: input_path / {Sample_name}_CH1_{gj} / {Sample_name}_{number}_{gj}_CH1.tif
            
            block_folder_name = f"{Sample_name}_CH1_{gj}"
            block_input_dir = os.path.join(input_path, block_folder_name)
            if os.path.exists(block_input_dir) is not True:
                block_input_dir = os.path.join(input_path, str(gj))
            if os.path.exists(block_input_dir) is not True:
                print(f'Dir not found {block_input_dir}')
                continue
            
            files_up = []
            up_all_done = True
            files_down = []
            down_all_done = True
            
            # 计算上层文件列表
            number = sec_number * DOF - Overlap + 1 
            for idx in range(Overlap):
                # 文件名格式: Sample_00001_62_CH1.tif
                fname = f"{Sample_name}_{number + idx:05d}_{gj}_CH1.tif"
                
                # 优先尝试在 Block 子文件夹中找
                fpath = os.path.join(block_input_dir, fname)
                if not os.path.exists(fpath):
                    # 如果子文件夹里找不到，尝试在根目录找（兼容性）
                    fpath = os.path.join(input_path, fname)
                
                if up_all_done:
                    resfile = os.path.join(output_path, block_folder_name, fname)
                    up_all_done = os.path.exists(resfile)
                        
                files_up.append(fpath)
            
            if up_all_done and down_all_done:
                print(f'[Rank {rank}] Processing Section {sec_number} Block {gj} Pass')
                continue    
            # 计算下层文件列表
            start_down = sec_number * DOF + 1
            for idx in range(Overlap):
                fname = f"{Sample_name}_{start_down + idx:05d}_{gj}_CH1.tif"
                fpath = os.path.join(block_input_dir, fname)
                if not os.path.exists(fpath):
                    fpath = os.path.join(input_path, fname)
                if down_all_done:
                    resfile = os.path.join(output_path, block_folder_name, fname)
                    down_all_done = os.path.exists(resfile)
                files_down.append(fpath)
                
            # 2. 加载小块数据 (直接读取，无需裁切)
            stack_up = load_full_stack_threaded(files_up)
            stack_down = load_full_stack_threaded(files_down) 

            if stack_up is None or stack_down is None:
                # print(f"[Rank {rank}] Error loading data for Sec {sec_number} Block {gj}")
                continue
            
            # 检查数据完整性：Z深度必须等于Overlap
            if stack_up.shape[0] != Overlap or stack_down.shape[0] != Overlap:
                print(f"[Rank {rank}] Warning: Sec {sec_number} Block {gj} 数据不完整! "
                      f"stack_up.z={stack_up.shape[0]}, stack_down.z={stack_down.shape[0]}, 期望={Overlap}")
                print(f"  files_up 缺失: {[f for f in files_up if not os.path.exists(f)]}")
                print(f"  files_down 缺失: {[f for f in files_down if not os.path.exists(f)]}")
                continue

            # ==================== 完整数据 Debug 输出 ====================
            # 在分块前输出完整的 stack_up 和 stack_down，便于检查融合截面
            is_debug_section = (sec_number in Debug_Sections) if 'Debug_Sections' in globals() and Debug_Sections else False
            if is_debug_section:
                debug_full_dir = os.path.join(output_path, "Debug_Check", str(sec_number), f"Block_{gj}_Full")
                os.makedirs(debug_full_dir, exist_ok=True)
                
                # stack_up/stack_down 维度: (Z, H, W) = (55, 30000, 2560)
                print(f"[Debug] Sec {sec_number} Block {gj}: stack_up shape = {stack_up.shape}, stack_down shape = {stack_down.shape}")
                
                # 降采样因子 (在 XY 平面降采样，Z 轴保持不变)
                ds_factor = 4  # 降采样 4 倍 (30000 -> 7500, 2560 -> 640)
                
                # 仅在 XY 平面进行切片降采样 [::4, ::4]
                # stack_up 是 (Z, H, W)，所以是对最后两个维度操作
                stack_up_ds = downsample_with_padding(stack_up, ds_factor)
                stack_down_ds = downsample_with_padding(stack_down, ds_factor)
                
                print(f"[Debug] Downsampled shapes (factor={ds_factor}): {stack_up_ds.shape}, {stack_down_ds.shape}")

                # 保存完整 Stack (降采样后)
                tiff.imwrite(os.path.join(debug_full_dir, f"Sec{sec_number}_Block{gj}_FullStack_UP_ds{ds_factor}x.tif"), 
                             stack_up_ds, compression=tiff.COMPRESSION.LZW)
                tiff.imwrite(os.path.join(debug_full_dir, f"Sec{sec_number}_Block{gj}_FullStack_DOWN_ds{ds_factor}x.tif"), 
                             stack_down_ds, compression=tiff.COMPRESSION.LZW)
                
                # 保存 MIP (最大强度投影) - 沿 Z 方向投影，得到 (H, W) 的俯视图 (使用降采样后的数据)
                MIP_UP_full = np.max(stack_up, axis=0)    # (H_ds, W_ds)
                MIP_DOWN_full = np.max(stack_down, axis=0)
                tiff.imwrite(os.path.join(debug_full_dir, f"Sec{sec_number}_Block{gj}_MIP_Z_UP.tif"), MIP_UP_full)
                tiff.imwrite(os.path.join(debug_full_dir, f"Sec{sec_number}_Block{gj}_MIP_Z_DOWN.tif"), MIP_DOWN_full)
                
                # 保存 XZ 截面 (沿 H 方向中间切一刀) - 这是你想看的"上下融合截面"
                # 使用原始数据切片，保证截面清晰度
                h_mid = stack_up.shape[1] // 2
                XZ_slice_UP = stack_up[:, h_mid, :]       # (Z, W) = (55, 2560)
                XZ_slice_DOWN = stack_down[:, h_mid, :]
                tiff.imwrite(os.path.join(debug_full_dir, f"Sec{sec_number}_Block{gj}_XZ_slice_UP.tif"), XZ_slice_UP)
                tiff.imwrite(os.path.join(debug_full_dir, f"Sec{sec_number}_Block{gj}_XZ_slice_DOWN.tif"), XZ_slice_DOWN)
                
                # 保存 YZ 截面 (沿 W 方向中间切一刀)
                w_mid = stack_up.shape[2] // 2
                YZ_slice_UP = stack_up[:, :, w_mid]       # (Z, H) = (55, 30000)
                YZ_slice_DOWN = stack_down[:, :, w_mid]
                tiff.imwrite(os.path.join(debug_full_dir, f"Sec{sec_number}_Block{gj}_YZ_slice_UP.tif"), YZ_slice_UP)
                tiff.imwrite(os.path.join(debug_full_dir, f"Sec{sec_number}_Block{gj}_YZ_slice_DOWN.tif"), YZ_slice_DOWN)
                
                print(f"[Debug] Full stack debug output saved to: {debug_full_dir}")
                
                # 释放临时降采样数据内存
                del stack_up_ds, stack_down_ds, MIP_UP_full, MIP_DOWN_full
            # ==============================================================

            # 获取维度信息
            z_in, h_dim, w_dim = stack_up.shape
            z_d_in, h_d_dim, w_d_dim = stack_down.shape
            z_out = Overlap * 2

            # 计算共同成像区域
            up_x_pos = 0
            down_x_pos = 0
            common_height = 0
            if current_secinfo['x_start'] > next_secinfo['x_start']:
                down_x_pos = current_secinfo['x_start'] - next_secinfo['x_start']
            else:
                up_x_pos = next_secinfo['x_start'] - current_secinfo['x_start']
            common_height = min(next_secinfo['x_end'],current_secinfo['x_end']) - max(current_secinfo['x_start'], next_secinfo['x_start']) + 1
            
            # 安全检查：将 common_height 限制在实际图像可用范围内
            max_up_h = h_dim - up_x_pos
            max_down_h = h_d_dim - down_x_pos
            effective_common_height = min(common_height, max_up_h, max_down_h)
            if effective_common_height < common_height:
                print(f"[Rank {rank}] Warning: Sec {sec_number} Block {gj} "
                      f"ROI指定共同区域={common_height}, 实际可用={effective_common_height} "
                      f"(up: H={h_dim} offset={up_x_pos} avail={max_up_h}, "
                      f"down: H={h_d_dim} offset={down_x_pos} avail={max_down_h})")
                common_height = effective_common_height
            if common_height <= 0:
                print(f"[Rank {rank}] Skipping Sec {sec_number} Block {gj}: no overlapping region")
                continue
            
            # 预分配结果内存 (Z, H, W)
            # 这里的 h_dim 对应 40000 那个方向，w_dim 对应 2560
            dtype_out = np.uint16 if Bit_depth == 16 else np.uint8
            final_result_buffer = np.zeros((z_out, common_height, w_dim), dtype=dtype_out)

            # 3. 分块循环融合 (Loop Fusion)
            # 沿着 H 方向 (40000) 循环，每次取 ROI_size (2000)
            def process_fusion_chunk(y_start):
                try:
                    y_end_add = min(ROI_size,common_height - y_start)
                    
                    # 切片 (Slicing)
                    sub_stack_up = stack_up[:, up_x_pos + y_start: up_x_pos + y_start + y_end_add, :]
                    sub_stack_down = stack_down[:, down_x_pos + y_start:down_x_pos + y_start + y_end_add, :]
                    
                    # 检查是否有内容 (跳过全黑块)
                    # 阈值可以根据实际调整，这里假设如果是纯黑或只有微弱噪声则跳过
                    # 判断两个 stack 均值或最大值
                    if np.max(sub_stack_up) <= 10 and np.max(sub_stack_down) <= 10:
                        # 全黑区域，final_result_buffer 既然初始化为0，这里直接返回即可
                        # 确保内存被释放
                        del sub_stack_up, sub_stack_down
                        return None

                    # 融合 (Fusion)
                    
                    # 修正: 调整转置顺序以匹配 (H, W, Z) 的直观逻辑，避免 X/Y 互换导致 Debug 图片看起来像侧面
                    # Input: (Z, H, W) -> Transpose(1, 2, 0) -> (H, W, Z)
                    Stacked_Image = fusion_process(sub_stack_up.transpose(1, 2, 0), 
                                                sub_stack_down.transpose(1, 2, 0), 
                                                Overlap, NCC_Step, NCC_num, Bit_depth, 
                                                Enhance_Flag, Wavelet, Level, Threshold, Factor,
                                                ROI_Flag=0, ADD_Flag=0, group_x=0, group_y=gj, sec_number=sec_number,y_start=y_start)
                    
                    # Resize
                    H_res, W_res, Z_res = Stacked_Image.shape  # Stacked_Image is (H, W, Z)
                    scale = z_out / Z_res
                    
                    if resize_method == 1:
                        resize_image = zoom(Stacked_Image, (1, 1, scale), order=1)
                    elif resize_method == 3:
                        resize_image = scipy.ndimage.zoom(Stacked_Image, (1, 1, scale), order=3)
                    else:
                        resize_image = Stacked_Image
                    
                    # Transpose back: (H, W, Z) -> (Z, H, W)
                    # Correct implementation is (2, 0, 1) to map Z(2) -> 0, H(0) -> 1, W(1) -> 2
                    resize_image = resize_image.transpose(2, 0, 1)
                    
                    # 修复：zoom 输出 Z 维度可能因浮点舍入与 z_out 不一致
                    if resize_image.shape[0] != z_out:
                        if resize_image.shape[0] > z_out:
                            resize_image = resize_image[:z_out, :, :]
                        else:
                            pad_z = z_out - resize_image.shape[0]
                            resize_image = np.pad(resize_image, ((0, pad_z), (0, 0), (0, 0)), mode='edge')
                    
                    # 关键修复：插值(Zoom)后可能产生越界值(负数或>max)，强制裁剪防止回绕(Wrap-around)
                    if Bit_depth == 8:
                        resize_image = np.clip(resize_image, 0, 255)
                        resize_image = np.uint8(resize_image)
                    elif Bit_depth == 16:
                        resize_image = np.clip(resize_image, 0, 65535)
                        resize_image = np.uint16(resize_image)
                    
                    # 赋值回结果 Buffer (使用实际切片尺寸，避免图像截断导致的形状不匹配)
                    actual_h = resize_image.shape[1]
                    final_result_buffer[:, y_start: y_start + actual_h, :] = resize_image
                    
                    # 显式清理
                    del sub_stack_up, sub_stack_down, Stacked_Image, resize_image
                    return None
                except Exception as e:
                    return e

            # 使用 ThreadPoolExecutor 并行处理
            # 限制 worker 数量以防止内存溢出 (OOM)
            chunk_starts = range(0, common_height, ROI_size)
            with ThreadPoolExecutor(max_workers=2) as fusion_executor:
                results = list(fusion_executor.map(process_fusion_chunk, chunk_starts))
            
            # 检查是否有异常
            for res in results:
                if isinstance(res, Exception):
                    raise res
            
            # 4. 把计算完成的数据拼接回原始数据中（使用 min 防止越界）
            up_end = min(up_x_pos + common_height, h_dim)
            down_end = min(down_x_pos + common_height, h_d_dim)
            up_len = up_end - up_x_pos
            down_len = down_end - down_x_pos
            stack_up[:, up_x_pos:up_end, :] = final_result_buffer[0:Overlap, :up_len, :]
            stack_down[:, down_x_pos:down_end, :] = final_result_buffer[Overlap:z_out, :down_len, :]

            # 5. 写出结果 (Write Output)
            # 保持相同的目录结构和文件名格式
            block_output_dir = os.path.join(output_path, block_folder_name)
            if not os.path.exists(block_output_dir):
                os.makedirs(block_output_dir, exist_ok=True)
            
            def write_single_frame(z_i):
                out_idx = number + z_i
                out_name = f"{Sample_name}_{out_idx:05d}_{gj}_CH1.tif"
                out_file = os.path.join(block_output_dir, out_name)
                if z_i < Overlap:
                    tiff.imwrite(out_file, stack_up[z_i, :, :], compression=tiff.COMPRESSION.LZW)
                else:
                    tiff.imwrite(out_file, stack_down[z_i - Overlap, :, :], compression=tiff.COMPRESSION.LZW)

            # 多线程并发写出
            with ThreadPoolExecutor(max_workers=4) as executor:
                list(executor.map(write_single_frame, range(z_out)))
                
            # 清理内存
            del final_result_buffer
            gc.collect()

        except Exception as e:
            print(f"[Rank {rank}] Error processing Sec {sec_number} Block {gj}: {e}")
            import traceback
            traceback.print_exc()
            
        finally:
            if lock_fd is not None: os.close(lock_fd)
            # 这里的锁文件不删除，表示该任务已完成，其他 Rank 不会再抢占

comm.Barrier()
if rank == 0:
    print("=== Fusion Process Completed Clear locker===")
    os.system(f"rm -rf {lock_dir}/*")