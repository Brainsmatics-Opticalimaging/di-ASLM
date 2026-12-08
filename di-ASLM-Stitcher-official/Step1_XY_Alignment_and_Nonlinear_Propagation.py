import SimpleITK as sitk
import ants
import numpy as np
import os
import re
import pandas as pd
import itertools
import time
import gc
import multiprocessing
import shutil
import sys
from mpi4py import MPI
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import normalized_root_mse as nrmse
import math
import json
import argparse
from concurrent.futures import ThreadPoolExecutor
import threading
import sqlite3
import glob
import tifffile as tiff
import ctypes

# Prefer bundled helpers next to this script, independent of the working directory.
HELPER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modules")
if os.path.isdir(HELPER_DIR):
    sys.path.insert(0, HELPER_DIR)
from node_semaphore import NodeSemaphore
from image_corrector import ImageCorrector
ANTS_NODE_LOCK_DIR = "NodeSemaphoreLocks"
SECTION_READY_SUBDIR = ".section_ready"

# MPI Tags
TAG_REQUEST = 10
TAG_TASK = 11
TAG_WAIT = 12
TAG_STOP = 13

def is_slurm_job():
    return 'SLURM_JOB_ID' in os.environ

# ==========================================
# 标记文件工具 (用于预处理→配准的流式衔接)
# ==========================================
def get_ready_dir(root_dir):
    """获取 .ready 标记文件的目录"""
    if Config.READY_DIR:
        return Config.READY_DIR
    return os.path.join(root_dir, SECTION_READY_SUBDIR)

def mark_section_ready(root_dir, section_id):
    """
    【预处理程序调用】标记某个 Section 的所有投影文件已写入完毕。
    使用"写临时文件 + rename"保证原子性，避免配准程序读到写了一半的标记。
    """
    ready_dir = get_ready_dir(root_dir)
    os.makedirs(ready_dir, exist_ok=True)
    ready_path = os.path.join(ready_dir, f"Sec{section_id:05d}.ready")
    tmp_path = ready_path + f".tmp.{os.getpid()}"
    with open(tmp_path, 'w') as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} section={section_id}\n")
    os.rename(tmp_path, ready_path)

def is_section_ready(root_dir, section_id):
    """检查某个 Section 的 .ready 标记是否存在"""
    ready_dir = get_ready_dir(root_dir)
    return os.path.exists(os.path.join(ready_dir, f"Sec{section_id:05d}.ready"))

def mark_pipeline_complete(root_dir):
    """【预处理程序调用】标记所有 Section 已全部处理完毕，配准程序可以退出轮询"""
    ready_dir = get_ready_dir(root_dir)
    os.makedirs(ready_dir, exist_ok=True)
    done_path = os.path.join(ready_dir, ".pipeline_complete")
    with open(done_path, 'w') as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} all sections done\n")

def is_pipeline_complete(root_dir):
    """检查预处理是否已全部完成"""
    ready_dir = get_ready_dir(root_dir)
    return os.path.exists(os.path.join(ready_dir, ".pipeline_complete"))

def count_ready_sections(root_dir):
    """统计已就绪的 Section 数量"""
    ready_dir = get_ready_dir(root_dir)
    if not os.path.exists(ready_dir):
        return 0
    return len([f for f in os.listdir(ready_dir) if f.endswith('.ready')])

# ==========================================
# 1. 配置与资源管理
class Config:
    # 定义输入和输出的路径
    # 这些只是兜底默认值;运行时 load_config_from_json() 会按 config.json
    # 覆盖。建议保留与 config.json 同步的占位符,方便阅读代码时一眼看出
    # 数据流(input 在 data/, output 在 results/),避免误导。
    ROOT_DIR = "data/raw/projection/"
    OUTPUT_DIR = "results/"
    # ROI 文件路径
    ROI_FILE_PATH = "data/roi/250606_ROI.txt"
    ROI_DATA = {}
    ROI_CHANGE_FILE_PATH = "data/roi/250606_ROI.txt.change"
    ROI_CHANGE_DATA = {}
    CANVAS_SIZE = []

    WORKER_NUM = 4
    ANTs_THREADS = 16

    RAW_HEIGHT = 240
    #RAW_ACTUAL_HEIGHT = 240
    JOB_ID = "250606"
    CH_ID = "CH1"
    
    #刚性形变参数
    offset_x = 108
    offset_y = -20
    
    # 是否保存裁剪后的中间结果 (Debug用)
    SAVE_CROPPED_IMAGES = False
    SAVE_PRE_DEBUG = False
    
    # 起始结束位置
    BEGIN_SECTION = 0
    END_SECTION = 9999999
    
    SLURM_JOB_STATUS = False
    
    USE_RM_STRIP = False
    BG_PER_SIDE = 5000
    BG_TOP_OFFSET = 0
    BG_BOT_OFFSET = 0
    
    # 耗时日志
    VERBOSE_TIMING = True
    
    # 内存优化参数
    WARP_WORKERS = 1     # 预生成衰减形变场的并行度 (1=最省内存, 2=稍快但峰值内存翻倍)
    LAYER_WORKERS = 1    # 逐层施加形变场的并行度 (1=最省内存, 2=稍快但峰值内存翻倍)
    
    # 是否保存衰减形变场到磁盘 (Debug检查用，默认False用纯内存施加)
    SAVE_SCALED_WARP = False
    DECAY_MODE = "sigmoid"
    EXP_DECAY_LAMBDA = 3.5
    
    # 流式模式配置
    STREAM_MODE = False
    READY_DIR = ""           # .ready 标记文件目录，默认为 ROOT_DIR/.section_ready
    POLL_INTERVAL = 30       # 轮询间隔(秒)
    EXPECTED_SECTIONS = -1   # 预期总 Section 数，-1表示由 .pipeline_complete 信号终止

    PARAM_STRATEGIES = [
        # --- 策略 A: 极速模式 (当前) ---
        # 适合: 图像差异极小，切片平整，主要为了快速过一遍流程
        {
            "id": "Speed_Opt_Grid8",
            "proxy_dim": 10240,
            "grid_spacing": 8,     # 稀疏网格，忽略微小形变
            "penalty_weight": 9.0, # 强约束，防止把图拉坏
            "step_length": 0.1,
            "reg_iterations": (100, 70, 50, 20) # 减少迭代次数
        },
        
        # --- 策略 A: 极速模式 (当前) ---
        # 适合: 图像差异极小，切片平整，主要为了快速过一遍流程
        # {
        #     "id": "Speed_Opt_Grid8",
        #     "proxy_dim": 10240,
        #     "grid_spacing": 4,     # 稀疏网格，忽略微小形变
        #     "penalty_weight": 5.0, # 强约束，防止把图拉坏
        #     "step_length": 0.1,
        #     "reg_iterations": (100, 70, 50, 20) # 减少迭代次数
        # },

        # --- 策略 B: 均衡模式 (推荐尝试) ---
        # 适合: 标准切片，有一些局部形变需要对齐
        # {
        #     "id": "Balanced_Grid4",
        #     "proxy_dim": 4096,
        #     "grid_spacing": 4,     # 标准网格密度
        #     "penalty_weight": 3.0, # 降低约束，允许更多局部形变
        #     "step_length": 0.15,   #稍微加快步长
        #     "reg_iterations": (100, 100, 70, 50)
        # },

        # --- 策略 C: 高精度模式 ---
        # 适合: 组织变形较大，需要精细对齐血管/细胞簇
        # {
        #     "id": "HighRes_Grid2",
        #     "proxy_dim": 10000,     # 提高计算分辨率
        #     "grid_spacing": 2,     # 极密网格
        #     "penalty_weight": 3.0, # 允许柔软变形
        #     "step_length": 0.1,
        #     "reg_iterations": (100, 100, 70, 70, 10) # 增加一级金字塔
        # },
    ]

def load_config_from_json(config_path):
    try:
        if not os.path.exists(config_path):
            return
        
        with open(config_path, 'r') as f:
            data = json.load(f)
            
        print(f"Loading config from {config_path}...")
        
        if 'common' in data:
            c = data['common']
            if 'roi_file_path' in c: Config.ROI_FILE_PATH = c['roi_file_path']
            if 'roi_change_file_path' in c: Config.ROI_CHANGE_FILE_PATH = c['roi_change_file_path']
            if 'begin_section' in c: Config.BEGIN_SECTION = c['begin_section']
            if 'end_section' in c: Config.END_SECTION = c['end_section']
            if 'job_id' in c: Config.JOB_ID = c['job_id']
            if 'ch_id' in c: Config.CH_ID = c['ch_id']
            # if 'dof' in c: Config.RAW_HEIGHT = c['dof'] # Prefer autopipeline section
            
        if 'autopipeline' in data:
            ap = data['autopipeline']
            if 'root_dir' in ap: Config.ROOT_DIR = ap['root_dir']
            if 'output_dir' in ap: Config.OUTPUT_DIR = ap['output_dir']
            if 'ants_threads' in ap: Config.ANTs_THREADS = ap['ants_threads']
            if 'worker_num' in ap: Config.WORKER_NUM = ap['worker_num']
            if 'raw_height' in ap: Config.RAW_HEIGHT = ap['raw_height']
            if 'job_id' in ap: Config.JOB_ID = ap['job_id']
            if 'ch_id' in ap: Config.CH_ID = ap['ch_id']
            if 'save_cropped_images' in ap: Config.SAVE_CROPPED_IMAGES = ap['save_cropped_images']
            if 'save_pre_debug' in ap: Config.SAVE_PRE_DEBUG = ap['save_pre_debug']
            if 'offset_x' in ap: Config.offset_x = ap['offset_x']
            if 'offset_y' in ap: Config.offset_y = ap['offset_y']
            if 'use_rm_strip' in ap: Config.USE_RM_STRIP = ap['use_rm_strip']
            if 'bg_per_side' in ap: Config.BG_PER_SIDE = ap['bg_per_side']
            if 'bg_top_offset' in ap: Config.BG_TOP_OFFSET = ap['bg_top_offset']
            if 'bg_bot_offset' in ap: Config.BG_BOT_OFFSET = ap['bg_bot_offset']
            if 'verbose_timing' in ap: Config.VERBOSE_TIMING = ap['verbose_timing']
            if 'warp_workers' in ap: Config.WARP_WORKERS = ap['warp_workers']
            if 'layer_workers' in ap: Config.LAYER_WORKERS = ap['layer_workers']
            if 'save_scaled_warp' in ap: Config.SAVE_SCALED_WARP = ap['save_scaled_warp']
            if 'decay_mode' in ap: Config.DECAY_MODE = ap['decay_mode']
            if 'exp_decay_lambda' in ap: Config.EXP_DECAY_LAMBDA = ap['exp_decay_lambda']
            if 'ready_dir' in ap: Config.READY_DIR = ap['ready_dir']
            if 'stream_mode' in ap: Config.STREAM_MODE = ap['stream_mode']
            if 'poll_interval' in ap: Config.POLL_INTERVAL = ap['poll_interval']
            if 'expected_sections' in ap: Config.EXPECTED_SECTIONS = ap['expected_sections']
            
    except Exception as e:
        print(f"Error loading config: {e}")

def preprocess_image(img):
    img_smooth = sitk.Median(img, [1, 1])
    img_float = sitk.Cast(img_smooth, sitk.sitkFloat32)
    stats = sitk.StatisticsImageFilter()
    stats.Execute(img_float)
    _min, _max = stats.GetMinimum(), stats.GetMaximum()
    if _max - _min < 1.0: return sitk.Cast(img, sitk.sitkUInt16)
    return sitk.Cast((img_float - _min) / (_max - _min) * 65535.0, sitk.sitkUInt16)

def calc_metrics(fixed, moving):
    """ 计算 SSIM, NCC, NMSE """
    f_arr = sitk.GetArrayViewFromImage(fixed).astype(np.float32)
    m_arr = sitk.GetArrayViewFromImage(moving).astype(np.float32)

    # 归一化
    if f_arr.max() > 0: f_arr /= f_arr.max()
    if m_arr.max() > 0: m_arr /= m_arr.max()

    # 1. SSIM
    try:
        val_ssim = ssim(f_arr, m_arr, data_range=1.0)
    except:
        val_ssim = 0.0

    # 2. NCC (新增记录)
    # 避免标准差为0时的除零警告 (如纯黑图像)
    if np.std(f_arr) == 0 or np.std(m_arr) == 0:
        val_ncc = 0.0
    else:
        val_ncc = np.corrcoef(f_arr.flatten(), m_arr.flatten())[0, 1]

    # 3. NMSE
    try:
        # 避免全黑图像导致的除零
        if np.mean(f_arr) == 0:
            val_nmse = 999.0
        else:
            val_nmse = nrmse(f_arr, m_arr)
    except:
        val_nmse = 999.0

    return {"SSIM": val_ssim, "NCC": val_ncc, "NMSE": val_nmse}

def sitk2ants(sitk_img):
    arr = sitk.GetArrayFromImage(sitk_img).T
    # ANTs 会读取 SITK 对象的 Origin/Spacing，所以必须在转 ANTs 前把 SITK 的 Origin 修正好
    return ants.from_numpy(arr.astype('float32'),
                           origin=sitk_img.GetOrigin(),
                           spacing=sitk_img.GetSpacing(),
                           direction=np.array(sitk_img.GetDirection()).reshape(2, 2))

def ants2sitk(ants_img, ref_sitk):
    arr = ants_img.numpy().T
    sitk_img = sitk.GetImageFromArray(arr)
    sitk_img.CopyInformation(ref_sitk)
    return sitk.Cast(sitk_img, sitk.sitkUInt16)

def ensure_safe_dimension(sitk_img, max_dim=2048):
    if max_dim is None: return sitk_img
    size = sitk_img.GetSize()
    if max(size) <= max_dim: return sitk_img
    scale = max_dim / max(size)
    new_size = [int(s * scale) for s in size]
    new_spacing = [s / scale for s in sitk_img.GetSpacing()]
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(new_size)
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetOutputOrigin(sitk_img.GetOrigin());
    resampler.SetOutputDirection(sitk_img.GetDirection())
    resampler.SetInterpolator(sitk.sitkLinear)
    return resampler.Execute(sitk_img)

def max_downsample(sitk_img, max_dim=2048):
    """最大值降采样 - 在每个块中取最大值，保留最强信号"""
    if max_dim is None: return sitk_img
    size = sitk_img.GetSize()  # (width, height)
    if max(size) <= max_dim: return sitk_img

    block_size = max(1, int(round(max(size) / max_dim)))

    arr = sitk.GetArrayFromImage(sitk_img)  # (rows, cols)
    h, w = arr.shape
    trim_h = (h // block_size) * block_size
    trim_w = (w // block_size) * block_size
    arr = arr[:trim_h, :trim_w]

    # max pooling via reshape
    arr = arr.reshape(trim_h // block_size, block_size,
                      trim_w // block_size, block_size)
    arr = arr.max(axis=(1, 3))

    result = sitk.GetImageFromArray(arr)
    orig_spacing = sitk_img.GetSpacing()
    result.SetSpacing([orig_spacing[0] * block_size, orig_spacing[1] * block_size])
    result.SetOrigin(sitk_img.GetOrigin())
    result.SetDirection(sitk_img.GetDirection())
    return result

def force_gc(label=None, rank=None):
    """强制回收内存并归还给OS
    
    解决glibc malloc碎片化问题：Python del + gc.collect() 只释放Python对象，
    但glibc的ptmalloc2不一定将内存页归还给OS，导致进程RSS持续膨胀。
    malloc_trim(0) 强制归还所有可释放的空闲内存页。
    """
    gc.collect()
    try:
        libc = ctypes.CDLL('libc.so.6')
        libc.malloc_trim(0)
    except (OSError, AttributeError):
        pass  # Windows or non-glibc system
    if Config.VERBOSE_TIMING and label:
        try:
            import psutil
            rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024**2)
            prefix = f"[Rank {rank}] " if rank is not None else ""
            print(f"{prefix}[GC] {label} -> RSS: {rss_mb:.0f} MB")
        except ImportError:
            pass

class TimingBlock:
    """耗时计时上下文管理器，受 VERBOSE_TIMING 控制"""
    def __init__(self, label, rank=None):
        self.label = label
        self.rank = rank
        self.start = None
    def __enter__(self):
        self.start = time.time()
        return self
    def __exit__(self, *args):
        if Config.VERBOSE_TIMING:
            elapsed = time.time() - self.start
            prefix = f"[Rank {self.rank}] " if self.rank is not None else ""
            print(f"{prefix}[Timer] {self.label}: {elapsed:.2f}s")
    @property
    def elapsed(self):
        return time.time() - self.start if self.start else 0.0

def write_sitk_lzw(img,path):
    writer = sitk.ImageFileWriter()
    writer.SetFileName(path)
    writer.SetUseCompression(True)
    writer.SetCompressor("LZW")
    writer.Execute(img)

# 输出当前层对应的衰减因子 z为层数0-159 fz为【0.1】递减值
def sigmoid_function(z):
    fz =((-(1 / (1 + math.exp(-(0.06 * (z - 120)))))) + 1)
    return fz

def linear_decay(z, z_total=240):
    """
    方案 A：线性衰减
    w(z) = max(0, 1 - z / z_total)
    """
    if z_total <= 0:
        return 0.0
    return max(0.0, 1.0 - z / z_total)

def exponential_decay(z, z_total=240, lam=3.5):
    """
    方案 B：指数衰减
    w(z) = exp(-lam * z / z_total)
    """
    if z_total <= 0:
        return 0.0
    return math.exp(-lam * z / z_total)

def cosine_decay(z, z_total=240):
    """
    方案 C：余弦衰减（推荐）
    w(z) = 0.5 * (1 + cos(pi * z / z_total))
    """
    if z_total <= 0:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * z / z_total))

def compute_decay_weight(z, z_total=240, mode='sigmoid', exp_lambda=3.5):
    """统一计算当前层的形变场衰减权重。"""
    mode = (mode or 'sigmoid').lower()
    if mode == 'sigmoid':
        return sigmoid_function(z)
    if mode == 'linear':
        return linear_decay(z, z_total=z_total)
    if mode == 'exponential':
        return exponential_decay(z, z_total=z_total, lam=exp_lambda)
    if mode == 'cosine':
        return cosine_decay(z, z_total=z_total)
    raise ValueError(f"Unsupported decay mode: {mode}")

def replace_transforms_data(transform_list, new_data_paths):
    replaced_list = []
    for tr_path in transform_list:
        if tr_path.endswith('.nii.gz'):
            replaced_list.append(new_data_paths)
        else:
            replaced_list.append(tr_path)
    return replaced_list

def read_roi_file(roipath):
    result = {}
    XMIN = 999999
    XMAX = 0
    YMIN = 999999
    YMAX = 0
    if not os.path.exists(roipath):
        print(f'Roi path not exists:{roipath}')
        exit(-1)
    def parse_roi_line(line):
        nonlocal XMIN, XMAX, YMIN, YMAX
        parts = line.strip().split()
        if len(parts) < 8:
            return None
        try:
            sec_id = int(parts[0])
            x_range = parts[2].split('-')
            y_range = parts[4].split('-')
            block_size = int(parts[6])
            y_start = int(y_range[0])
            y_end = int(y_range[1])
            x_start = int(x_range[0])
            x_end = int(x_range[1])
            XMIN = min(XMIN,x_start)
            XMAX = max(XMAX,x_end)
            YMIN = min(YMIN,y_start)
            YMAX = max(YMAX,y_end)
            return{
                'sec_id':sec_id,
                'x_start':x_start,
                'y_start':y_start,
                'x_end':x_end,
                'y_end':y_end,
                'block_size':block_size
            }
        except:
            raise
    with open(roipath,'r') as f:
        for line in f:
            info = parse_roi_line(line)
            result[info['sec_id']] = info
    return result,XMIN,XMAX,YMIN,YMAX

def worker_loop(comm, rank, config_dict):
    return

def master_loop(comm, size, config_dict):
    return

def find_data_pairs(root_dir, check_ready=False):
    pairs = []
    print(f"正在扫描: {root_dir}")
    transform_dir_name = "Transforms"
    
    # 正则表达式：匹配 Prefix_XXXXX_00130_1.tif
    # Group 1: Prefix (250650_XXXXX)
    # Group 2: Index (至少5位数字)
    # Group 3: View (1 或 2)
    pattern = re.compile(r'(.+)_(\d{5,})_([12])\.tif$')

    # 遍历 root_dir 下的一级子目录 (数字命名的文件夹)
    try:
        subdirs = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d)) and d.isdigit()],key=lambda x: int(x))
    except OSError:
        return []
    
    global_section_map = {}

    for subdir in subdirs:
        subdir_path = os.path.join(root_dir, subdir)
        
        files = [f for f in os.listdir(subdir_path) if f.endswith('.tif')]
        
        for f in files:
            match = pattern.match(f)
            if match:
                prefix = match.group(1)
                sec_idx = int(match.group(2))
                if sec_idx < Config.BEGIN_SECTION or sec_idx > Config.END_SECTION:
                    continue
                view_idx = match.group(3)
                
                if sec_idx not in global_section_map:
                    global_section_map[sec_idx] = {'1':{},'2':{},'prefix':prefix}
                    
                global_section_map[sec_idx][view_idx][subdir] = os.path.join(subdir_path,f)
                
    sorted_sections = sorted(global_section_map.keys())
    print(f'Found {len(sorted_sections)} sections across {len(subdirs)} subdirectories.')
    
    for i in range(0,len(sorted_sections) - 1):
        idx_fixed  = sorted_sections[i]
        idx_moving = sorted_sections[i+1]
        
        data_fixed = global_section_map[idx_fixed]
        data_moving = global_section_map[idx_moving]
        
        if data_fixed['2'] and data_moving['1']:
            # 流式模式：检查两个 Section 是否都已就绪
            if check_ready:
                if not (is_section_ready(root_dir, idx_fixed) and is_section_ready(root_dir, idx_moving)):
                    continue
            fixed_paths = [data_fixed['2'][k] for k in sorted(data_fixed['2'].keys(),key=lambda x: int(x))]
            moving_paths = [data_moving['1'][k] for k in sorted(data_moving['1'].keys(),key=lambda x: int(x))]
            
            pair_id = f"Global_{data_fixed['prefix']}_Sec{idx_fixed:05d}_to_Sec{idx_moving:05d}"
            
            pairs.append({
                'id': pair_id,
                'subdir': "Global_Stitch",
                'fixed': fixed_paths,
                'moving': moving_paths
            })
        else:
            pass
            
    return pairs

def stitch_with_offsets(file_paths, offset_x, offset_y, from_section_id, to_section_id, isupsec=True):
    """
    横向水平拼接2D图像条带，并根据ROI信息确定其在画布上的垂直位置。
    - 图像始终为2D。
    - 使用 X_POS 作为每个条带在Y方向上的拼接起点。
    - 使用 YMIN/YMAX 确定水平拼接的条带数量。
    """
    if not file_paths: return None
    
    # 检查ROI数据是否存在
    if from_section_id not in Config.ROI_CHANGE_DATA or to_section_id not in Config.ROI_CHANGE_DATA:
        print(f"[Warning] stitch_with_offsets: ROI data not found for sections {from_section_id} or {to_section_id}.")
        return None

    # --- 1. 计算画布尺寸、Y方向起始位置 (X_POS) 和水平条带数量 ---
    # Y方向的范围由所有切片中最大的X范围决定
    XMAX = max(Config.ROI_CHANGE_DATA[from_section_id]['x_end'], Config.ROI_CHANGE_DATA[to_section_id]['x_end'])
    XMIN = min(Config.ROI_CHANGE_DATA[from_section_id]['x_start'], Config.ROI_CHANGE_DATA[to_section_id]['x_start'])
    
    # 【新增】计算Y方向的重叠区域，以确定条带数量
    YMIN = max(Config.ROI_CHANGE_DATA[from_section_id]['y_start'], Config.ROI_CHANGE_DATA[to_section_id]['y_start'])
    YMAX = min(Config.ROI_CHANGE_DATA[from_section_id]['y_end'], Config.ROI_CHANGE_DATA[to_section_id]['y_end'])
    if isupsec:
        Y_START_INDEX = YMIN - Config.ROI_CHANGE_DATA[from_section_id]['y_start']
    else:
        Y_START_INDEX = YMIN - Config.ROI_CHANGE_DATA[to_section_id]['y_start']
    Y_COUNT = YMAX - YMIN + 1
    # 根据 isupsec 标志，确定当前拼接的是上层还是下层切片，从而获取正确的Y起始位置
    if isupsec:
        X_POS = Config.ROI_CHANGE_DATA[to_section_id]['x_start'] - XMIN
    else:
        X_POS = Config.ROI_CHANGE_DATA[from_section_id]['x_start'] - XMIN

    # 【修改】使用 YMAX/YMIN 计算理论上的图像数量
    num_imgs = YMAX - YMIN + 1
    if num_imgs <= 0:
        print(f"[Warning] stitch_with_offsets: Calculated number of images is {num_imgs}. No overlap in Y direction.")
        return None

    # 筛选出实际存在的文件
    valid_files = [f for f in file_paths if os.path.exists(f)]
    if not valid_files: return None

    # 读取第一张图像以获取条带尺寸
    try:
        img0 = tiff.imread(valid_files[0])
    except Exception as e:
        print(f"Error reading first image {valid_files[0]}: {e}")
        return None
        
    h, w = img0.shape # 2D图像
    stride_x = w - offset_x
    total_w = w + (num_imgs - 1) * stride_x
    canvas_h = XMAX - XMIN + 1 # 画布的垂直高度

    # 创建2D画布
    canvas = np.zeros((canvas_h, total_w), dtype=np.float32)

    # --- 2. 创建权重遮罩 (Feathering) ---
    ramp_up = np.arange(1, offset_x + 1, dtype=np.float32) / (offset_x + 1)
    ramp_down = np.arange(offset_x, 0, -1, dtype=np.float32) / (offset_x + 1)
    ramp_up = ramp_up[np.newaxis, :]
    ramp_down = ramp_down[np.newaxis, :]
    
    # --- 3. 多线程读取图像 ---
    def safe_read(p):
        try:
            if os.path.exists(p): return tiff.imread(p)
        except:
            pass
        return None

    with ThreadPoolExecutor(max_workers=8) as executor:
        # 只读取 YMIN 到 YMAX 范围内的文件
        images_map = list(executor.map(safe_read, file_paths[Y_START_INDEX : Y_COUNT + Y_START_INDEX]))

    # --- 4. 拼接图像 ---
    for i, img in enumerate(images_map):
        if img is None:
            continue

        curr_x = i * stride_x
        curr_y = X_POS + (offset_y if i % 2 == 1 else 0)
        
        img_float = img.astype(np.float32)

        # 应用羽化效果
        if i > 0: img_float[:, :offset_x] *= ramp_up
        if i < num_imgs - 1: img_float[:, -offset_x:] *= ramp_down

        # --- 5. 计算精确的粘贴坐标 ---
        canvas_y_start = max(0, curr_y)
        canvas_y_end = min(canvas_h, curr_y + h)
        img_y_start = max(0, -curr_y)
        img_y_end = img_y_start + (canvas_y_end - canvas_y_start)

        if canvas_y_start >= canvas_y_end or img_y_start >= img_y_end:
            continue

        canvas[canvas_y_start:canvas_y_end, curr_x:curr_x + w] += \
            img_float[img_y_start:img_y_end, :]

    return np.round(canvas).astype(img0.dtype)

def preprocess_image(img):
    img_smooth = sitk.Median(img, [1, 1])
    img_float = sitk.Cast(img_smooth, sitk.sitkFloat32)
    stats = sitk.StatisticsImageFilter()
    stats.Execute(img_float)
    _min, _max = stats.GetMinimum(), stats.GetMaximum()
    if _max - _min < 1.0: return sitk.Cast(img, sitk.sitkUInt16)
    return sitk.Cast((img_float - _min) / (_max - _min) * 65535.0, sitk.sitkUInt16)

def downsample_image(sitk_img, scale_fator):
    if scale_fator == 1.0:
        return sitk_img
    original_size = sitk_img.GetSize()
    original_spacing = sitk_img.GetSpacing()
    new_size = [int(s / scale_fator) for s in original_size]
    new_spacing = [s * scale_fator for s in original_spacing]
    
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(new_size)
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetOutputOrigin(sitk_img.GetOrigin())
    resampler.SetOutputDirection(sitk_img.GetDirection())
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0)
    
    return resampler.Execute(sitk_img)

def master_copy_preimages(config_dict,section_id,y_size):
    height = config_dict['RAW_HEIGHT']
    jobid = config_dict['JOB_ID']
    chid = config_dict['CH_ID']
    for k in range(1, height + 1):
        raw_idx = (section_id - 1) * height + k
        data_dir = config_dict['ROOT_DIR']
        if data_dir.endswith('/'):
            data_dir = os.path.dirname(data_dir)
        data_dir = os.path.dirname(data_dir)
        for m in range(y_size[0],y_size[1] + 1):
            data_y_dir = os.path.join(data_dir, f"{jobid}_{chid}_{m}")
            src_img_path = os.path.join(data_y_dir, f"{jobid}_{raw_idx:05d}_{m}_{chid}.tif")
            if os.path.exists(src_img_path):
                dst_img_path = os.path.join(config_dict['OUTPUT_DIR'], "Transforms", f"{jobid}_{chid}_{m}")
                if not os.path.exists(dst_img_path):
                    os.makedirs(dst_img_path,exist_ok=True)
                dst_img_path = os.path.join(dst_img_path,f"{jobid}_{raw_idx:05d}_{m}_{chid}.tif")
                if not os.path.exists(dst_img_path):
                    shutil.copy2(src_img_path,dst_img_path)

def update_lock_status(lock_path, status, rank=None):
    """更新锁文件状态，用于进度追踪"""
    if lock_path is None:
        return
    try:
        timestamp = time.strftime('%H:%M:%S')
        rank_str = f"Rank {rank}" if rank is not None else "Rank ?"
        with open(lock_path, 'w') as f:
            f.write(f"[{timestamp}] {rank_str}: {status}\n")
    except:
        pass

def process_global_stitch_internal(pair_info, param_combinations, config_dict, lock_path=None):
    """
    处理全局拼接配准任务 (Input is list of files)
    """
    settings = param_combinations[0]
    pair_id = pair_info['id']
    rank = config_dict.get('rank', 0)
    subdir_name = pair_info['subdir']
    
    # Parse Sec IDs: Global_Prefix_SecXXXXX_to_SecXXXXX
    parts = pair_id.split('_')
    # 假设 ID 格式为: Global_Prefix_Sec00052_to_Sec00053
    # 倒数第1部分: Sec00053, 倒数第3部分: Sec00052
    try:
        to_section_id = int(parts[-1].replace('Sec', ''))
        from_section_id = int(parts[-3].replace('Sec', ''))
    except:
        # Fallback parsing
        m = re.search(r'Sec(\d+)_to_Sec(\d+)', pair_id)
        if m:
            from_section_id = int(m.group(1))
            to_section_id = int(m.group(2))
        else:
            print(f"[Rank {rank}] Failed to parse IDs from {pair_id}")
            return []

    print(f'[Rank {rank}] [Global] Start {pair_id} ({from_section_id}->{to_section_id})')
    results = []
    
    # 1. Stitch Input (Max Projections)
    offset_x = 108 # Config?
    offset_y = -20
    
    try:
        # Stitch
        with TimingBlock(f"{pair_id} 拼接Fixed图像", rank):
            img_fixed_arr = stitch_with_offsets(pair_info['fixed'], offset_x, offset_y, from_section_id, to_section_id)
        with TimingBlock(f"{pair_id} 拼接Moving图像", rank):
            img_moving_arr = stitch_with_offsets(pair_info['moving'], offset_x, offset_y, from_section_id, to_section_id,False)
        mov_ymin = int(pair_info['moving'][0].split('/')[-2])
        mov_ymax = int(pair_info['moving'][-1].split('/')[-2])
        
        if img_fixed_arr is None or img_moving_arr is None:
            raise ValueError("Stitching returned None (files missing?)")
        
        if Config.USE_RM_STRIP:
            with TimingBlock(f"{pair_id} 去条纹", rank):
                corrector = ImageCorrector(bg_per_side=Config.BG_PER_SIDE,top_offset=Config.BG_TOP_OFFSET,bottom_offset=Config.BG_BOT_OFFSET)
                corrector.compute_correction_factor(img_fixed_arr)
                img_fixed_arr = corrector.apply_correction(img_fixed_arr)
                corrector = ImageCorrector(bg_per_side=Config.BG_PER_SIDE,top_offset=Config.BG_TOP_OFFSET,bottom_offset=Config.BG_BOT_OFFSET)
                corrector.compute_correction_factor(img_moving_arr)
                img_moving_arr = corrector.apply_correction(img_moving_arr)
            
        f_sitk = sitk.GetImageFromArray(img_fixed_arr)
        m_sitk = sitk.GetImageFromArray(img_moving_arr)
        
        # [Memory Optimization] Release large numpy arrays
        del img_fixed_arr, img_moving_arr
        force_gc("释放拼接numpy", rank)
        
        # ==============================================================
        # 【核心修正】: 强制重置物理原点 (Origin Fix)
        # 必须在转 ANTs 之前做这一步，确保两张图在物理空间完全重合
        # ==============================================================
        zero_origin = [0.0] * f_sitk.GetDimension()
        identity_direction = np.eye(f_sitk.GetDimension()).flatten()

        f_sitk.SetOrigin(zero_origin)
        f_sitk.SetDirection(identity_direction)

        m_sitk.SetOrigin(zero_origin)
        m_sitk.SetDirection(identity_direction)
        
        # Prep ANTs
        # Downsample for Registration (Same as test.py: 4096)
        with TimingBlock(f"{pair_id} 预处理+降采样", rank):
            f_prep = preprocess_image(f_sitk)
            m_prep = preprocess_image(m_sitk)
            current_proxy_dim = settings['proxy_dim']
            
            f_calc = max_downsample(f_prep, current_proxy_dim)
            m_calc = max_downsample(m_prep, current_proxy_dim)
        
        ants_f_calc = sitk2ants(f_calc)
        ants_m_calc = sitk2ants(m_calc)
        
        # NOTE: ants_f_full 和 ants_m_crop_full 延迟到需要时创建，节省内存

        # 2. Registration Loop
        # 只取第一个策略即可，或者遍历
        settings = param_combinations[0] # Use default strategy A
        
        exp_name = f"Global_SyN_Grid{settings['grid_spacing']}"
        save_dir = os.path.join(config_dict['OUTPUT_DIR'], exp_name, subdir_name, pair_id)
        transforms_dir = os.path.join(config_dict['OUTPUT_DIR'], "Transforms", subdir_name) # Global_Stitch/Transforms
        if not os.path.exists(save_dir): os.makedirs(save_dir,exist_ok=True)
        # if not os.path.exists(transforms_dir): os.makedirs(transforms_dir) 
        # Transforms通常按原始结构存，这里 Global_Stitch 可能需要特别处理
        
        sem = NodeSemaphore(
            lock_dir=config_dict['ANTs_LOCK_DIR'],
            ants_threads = config_dict['ANTs_THREADS'],
            timeout=None
        )
        # 线程锁，用于保护 ants.apply_transforms 串行执行
        apply_thread_lock = threading.Lock()
        
        with sem:
            print(f'[Rank {rank}] 获取配准信号量 开始配准{pair_id}')
            update_lock_status(lock_path, "正在配准", rank)
            with TimingBlock(f"{pair_id} SyN配准", rank) as tb_reg:
                tx_syn = ants.registration(
                    fixed=ants_f_calc,
                    moving=ants_m_calc,
                    type_of_transform='SyNOnly',
                    syn_metric='CC',
                    syn_sampling=settings['grid_spacing'],
                    flow_sigma=settings['penalty_weight'],
                    grad_step=settings['step_length'],
                    reg_iterations=settings.get('reg_iterations', (100, 70, 50, 20)),
                    verbose=False
                )
            reg_time = tb_reg.elapsed
        
        final_transform_list = tx_syn['fwdtransforms']
        
        # [Memory Optimization] Release registration intermediate objects
        # NOTE: f_prep 保留给后续 if not is_slurm_job() 块使用
        del m_prep, f_calc, m_calc, ants_f_calc, ants_m_calc, tx_syn
        force_gc("释放配准中间对象", rank)
        
        # Save Transforms
        ori_warped_field = []
        for tr_path in final_transform_list:
            if tr_path.endswith('.nii.gz'):
                ori_warped_field = ants.image_read(tr_path)
                shutil.copy(tr_path, os.path.join(save_dir, "Deformation_Warp.nii.gz"))
            elif tr_path.endswith('.mat'):
                shutil.copy(tr_path, os.path.join(save_dir, "Affine.mat"))

        # Save MaxProj Result (仅非SLURM模式，SLURM跳过以节省时间和内存)
        if not is_slurm_job():
            # [延迟创建] 只在需要预览时才创建这些大对象 (~25GB)
            ants_f_full = sitk2ants(f_prep)
            ants_m_crop_full = sitk2ants(m_sitk)
            
            with TimingBlock(f"{pair_id} 施加MaxProj形变", rank):
                warped_max = ants.apply_transforms(
                    fixed=ants_f_full,
                    moving=ants_m_crop_full,
                    transformlist=final_transform_list
                )

            # [Preview Saving] Save downsampled previews for quick check
            preview_dim = 1024
            try:
                #write_sitk_lzw(ensure_safe_dimension(f_sitk, preview_dim), 
                #               os.path.join(save_dir, "Preview_0_Fixed.tif"))
                #write_sitk_lzw(ensure_safe_dimension(m_sitk, preview_dim), 
                #               os.path.join(save_dir, "Preview_1_Moving_Raw.tif"))
                #
                #warped_sitk = ants2sitk(warped_max, f_sitk)
                #write_sitk_lzw(ensure_safe_dimension(warped_sitk, preview_dim), 
                #               os.path.join(save_dir, "Preview_2_Moving_Warped.tif"))
                
                with TimingBlock(f"{pair_id} 保存预览图", rank):
                    write_sitk_lzw(downsample_image(f_sitk, 3.0), 
                                   os.path.join(save_dir, "Preview_0_Fixed.tif"))
                    write_sitk_lzw(downsample_image(m_sitk, 3.0), 
                                   os.path.join(save_dir, "Preview_1_Moving.tif"))
                    warped_sitk = ants2sitk(warped_max, f_sitk)
                    # Save Full Result
                    write_sitk_lzw(downsample_image(warped_sitk, 3.0), os.path.join(save_dir, "Result_Global_Registered.tif"))
            except Exception as e:
                 print(f"[Rank {rank}] Preview Generation Failed: {e}")
                 pass
            
            # Cleanup preview objects
            del warped_max, ants_f_full, ants_m_crop_full
            if 'warped_sitk' in locals(): del warped_sitk
            force_gc("释放预览对象", rank)

        # [Memory Optimization] Release SITK objects
        del f_sitk, m_sitk, f_prep
        force_gc("释放SITK对象", rank)

        # --- Pre-calculate Stitching Offsets for Restoration (Moving Image) ---
        # Goal: Replicate logic in stitch_with_offsets(..., isupsec=False) to correctly position strips
        try:
            roi_from = Config.ROI_CHANGE_DATA[from_section_id]
            roi_to = Config.ROI_CHANGE_DATA[to_section_id]
            
            _common_xmin = min(roi_from['x_start'], roi_to['x_start'])
            _common_ymin = max(roi_from['y_start'], roi_to['y_start'])
            
            # Logic from stitch_with_offsets(isupsec=False):
            # X_POS = Config.ROI_CHANGE_DATA[from_section_id]['x_start'] - XMIN
            # Y_START_INDEX = YMIN - Config.ROI_CHANGE_DATA[to_section_id]['y_start']
            
            restoration_base_y = roi_from['x_start'] - _common_xmin  # Vertical position on canvas
            restoration_start_idx = _common_ymin - roi_to['y_start'] # Index offset for X-position
            
            _common_ymax = min(roi_from['y_end'],roi_to['y_end'])
            restoration_count = _common_ymax - _common_ymin + 1
        except Exception as e:
            print(f"[Rank {rank}] ROI Calc Error: {e}, defaulting to 0")
            restoration_base_y = 0
            restoration_start_idx = 0
            restoration_count = 99999

        # 3. Propagate to Z-Block (Extract & Restore)
        height = config_dict['RAW_HEIGHT']
        jobid = config_dict['JOB_ID']
        chid = config_dict['CH_ID']
        
        # Moving Paths Reference
        # pair_info['moving'] is list: [/path/to/52/xxx_81_1.tif, /path/to/53/xxx_81_1.tif ...]
        # sort by directory name just in case
        ref_moving_paths = sorted(pair_info['moving'], key=lambda p: int(os.path.basename(os.path.dirname(p))))
        
        # [内存优化] 只读取TIFF元信息获取尺寸，避免加载完整图像
        with tiff.TiffFile(ref_moving_paths[0]) as tif:
            h_orimg, w_strip = tif.pages[0].shape[:2]
        stride_x = w_strip - offset_x
        
        # ================================================================
        # [优化] 衰减形变场: 默认纯内存施加，可选保存到磁盘
        # 配置 save_scaled_warp: true 时保存到磁盘供检查
        # ================================================================
        _save_warp_to_disk = config_dict.get('SAVE_SCALED_WARP', Config.SAVE_SCALED_WARP)
        _decay_mode = config_dict.get('DECAY_MODE', Config.DECAY_MODE)
        _exp_decay_lambda = config_dict.get('EXP_DECAY_LAMBDA', Config.EXP_DECAY_LAMBDA)
        if _save_warp_to_disk:
            print(f'[Rank {rank}] save_scaled_warp=True, 衰减形变场将同时保存到磁盘')
        print(f'[Rank {rank}] 使用形变场衰减方案: {_decay_mode}')
        
        # 重新创建 ants_f_full 用于施加变形(因为前面为了节省内存可能已删除)
        # [内存优化] 拆解链式调用，逐步释放中间对象，避免峰值叠加
        with TimingBlock(f"{pair_id} 重建ants_f_full参考图", rank):
            _rebuild_arr = stitch_with_offsets(pair_info['fixed'], offset_x, offset_y, from_section_id, to_section_id)
            _rebuild_sitk = sitk.GetImageFromArray(_rebuild_arr)
            del _rebuild_arr
            _rebuild_prep = preprocess_image(_rebuild_sitk)
            del _rebuild_sitk
            ants_f_full = sitk2ants(_rebuild_prep)
            del _rebuild_prep
            force_gc("重建参考图完成", rank)
        
        print(f'Start parse to Origin imgs:{to_section_id} Section')
        
        # ================================================================
        # [优化] 多线程施加形变场，并行度=2，ants.apply_transforms 串行执行
        # ================================================================
        progress_lock = threading.Lock()
        remaining_layers = [height]  # 剩余未处理层数
        
        def process_layer(k):
            """处理单层的形变场施加"""
            nonlocal remaining_layers
            
            # 开始处理时更新状态（更及时）
            with progress_lock:
                remaining_layers[0] -= 1
                current_remaining = remaining_layers[0]
                update_lock_status(lock_path, f"正在施加形变场，剩余 {current_remaining} 层未处理", rank)
            
            # Generate paths for this layer
            raw_idx = (to_section_id - 1) * height + k
            
            # Construct paths for this slice across all subdirs
            layer_paths = []
            data_dir = config_dict['ROOT_DIR']
            if data_dir.endswith('/'):
                data_dir = os.path.dirname(data_dir)
            data_dir = os.path.dirname(data_dir)
            for m in range(mov_ymin, mov_ymax + 1):
                data_y_dir = os.path.join(data_dir, f"{jobid}_{chid}_{m}")
                src_img_path = os.path.join(data_y_dir, f"{jobid}_{raw_idx:05d}_{m}_{chid}.tif")
                if not os.path.exists(src_img_path):
                    print(f'Origin file cannot found:{src_img_path}')
                    return  # 不要 exit，返回让其他线程继续
                layer_paths.append(src_img_path)
            
            # [优化] 实时计算衰减形变场，纯内存施加
            sigmoid_val = compute_decay_weight(
                k,
                z_total=height,
                mode=_decay_mode,
                exp_lambda=_exp_decay_lambda
            )
            scaled_field = ori_warped_field * sigmoid_val
            
            # 可选: 保存到磁盘供检查
            if _save_warp_to_disk:
                warp_save_path = os.path.join(save_dir, f"Deformation_Warp_Scaled_{k:03d}.nii.gz")
                if not os.path.exists(warp_save_path):
                    ants.image_write(scaled_field, warp_save_path)
            
            # 从内存中的displacement field直接创建transform对象
            disp_tx = ants.transform_from_displacement_field(scaled_field)
            del scaled_field
            
            # Stitch Layer
            layer_img_arr = stitch_with_offsets(layer_paths, offset_x, offset_y, from_section_id, to_section_id, False)
            if layer_img_arr is None:
                return
                
            # Apply Warp - 纯内存施加，无文件I/O
            layer_img_sitk = sitk.GetImageFromArray(layer_img_arr)
            layer_img_sitk.SetOrigin(zero_origin)
            layer_img_sitk.SetDirection(identity_direction)
            layer_img_ants = sitk2ants(layer_img_sitk)
            
            # [内存优化] SLURM模式下不需要预览，提前释放SITK对象
            if is_slurm_job():
                del layer_img_sitk
            
            with apply_thread_lock:
                warped_layer = ants.apply_ants_transform_to_image(
                    disp_tx, layer_img_ants, ants_f_full, interpolation='linear'
                )
            
            # [内存优化] apply后立即释放
            del layer_img_ants, disp_tx

            # [SLURM优化] 仅非SLURM模式保存每层预览图
            if not is_slurm_job():
                try:
                    preview_dim_layer = 1024
                    layer_name = f"Layer_{k:03d}"
                    write_sitk_lzw(ensure_safe_dimension(layer_img_sitk, preview_dim_layer),
                                    os.path.join(save_dir, f"Preview_{layer_name}_Raw.tif"))
                    warped_layer_sitk = ants2sitk(warped_layer, layer_img_sitk)
                    write_sitk_lzw(ensure_safe_dimension(warped_layer_sitk, preview_dim_layer),
                                    os.path.join(save_dir, f"Preview_{layer_name}_Warped.tif"))
                    del warped_layer_sitk
                except Exception as e:
                    print(f"[Warn] Layer preview failed: {e}")
            
            # Restore (Slice back)
            warped_arr_T = warped_layer.numpy().T
            
            # [Fix BitDepth] Cast back to original dtype
            if layer_img_arr.dtype != warped_arr_T.dtype:
                if np.issubdtype(layer_img_arr.dtype, np.integer):
                    info = np.iinfo(layer_img_arr.dtype)
                    warped_arr_T = np.clip(warped_arr_T, info.min, info.max)
                warped_arr_T = warped_arr_T.astype(layer_img_arr.dtype)
                
            canvas_h, canvas_w = warped_arr_T.shape[:2]
            
            def save_strip_worker(args):
                i, path = args
                d_dir = os.path.dirname(path)
                subdir_num = os.path.basename(d_dir)
                target_dir = os.path.join(config_dict['OUTPUT_DIR'], "Transforms", subdir_num)
                os.makedirs(target_dir, exist_ok=True)
                
                if i < restoration_start_idx or i >= restoration_start_idx + restoration_count:
                    shutil.copy(path, os.path.join(target_dir, os.path.basename(path)))
                    return
                
                eff_i = i - restoration_start_idx
                curr_x = int(eff_i * stride_x)
                curr_y = int(restoration_base_y + (offset_y if i % 2 == 1 else 0))
                
                global_x_start = curr_x
                global_x_end = curr_x + w_strip
                global_y_start = curr_y
                global_y_end = curr_y + h_orimg
                
                c_x_start = max(0, global_x_start)
                c_x_end = min(canvas_w, global_x_end)
                c_y_start = max(0, global_y_start)
                c_y_end = min(canvas_h, global_y_end)
                
                l_x_start = c_x_start - global_x_start
                l_x_end = l_x_start + (c_x_end - c_x_start)
                l_y_start = c_y_start - global_y_start
                l_y_end = l_y_start + (c_y_end - c_y_start)
                
                strip_res = np.zeros((h_orimg, w_strip), dtype=warped_arr_T.dtype)
                
                if c_x_end > c_x_start and c_y_end > c_y_start:
                    warped_patch = warped_arr_T[c_y_start:c_y_end, c_x_start:c_x_end]
                    raw_patch = layer_img_arr[c_y_start:c_y_end, c_x_start:c_x_end]
                    combined_patch = np.where(warped_patch == 0, raw_patch, warped_patch)
                    strip_res[l_y_start:l_y_end, l_x_start:l_x_end] = combined_patch
                
                write_sitk_lzw(sitk.GetImageFromArray(strip_res),
                            os.path.join(target_dir, os.path.basename(path)))

            # 多线程保存条带
            with ThreadPoolExecutor(max_workers=8) as executor:
                try:
                    if Config.SLURM_JOB_STATUS:
                        list(executor.map(save_strip_worker, enumerate(layer_paths)))
                    else:
                        from tqdm import tqdm
                        list(tqdm(executor.map(save_strip_worker, enumerate(layer_paths)),
                                total=len(layer_paths),
                                desc=f"[Rank {rank}] Saving Layer {k}",
                                leave=False))
                except ImportError:
                    list(executor.map(save_strip_worker, enumerate(layer_paths)))
            
            # 内存清理
            del layer_img_arr, warped_layer, warped_arr_T
            # layer_img_sitk 和 layer_img_ants 已在上面提前释放
            if 'layer_img_sitk' in dir(): 
                try: del layer_img_sitk
                except: pass
            
            if k % 10 == 0:
                force_gc(f"Layer {k} 周期回收", rank)
        
        # 逐层施加形变场 (LAYER_WORKERS=1时最省内存，避免两层数据同时驻留)
        update_lock_status(lock_path, f"正在施加形变场，剩余 {height} 层未处理", rank)
        with TimingBlock(f"{pair_id} 逐层施加形变场({height}层)", rank):
            with ThreadPoolExecutor(max_workers=Config.LAYER_WORKERS) as layer_executor:
                list(layer_executor.map(process_layer, range(1, height + 1)))
        
        # [内存优化] 任务结束，强制归还所有内存
        del ants_f_full, ori_warped_field
        force_gc("任务完成总清理", rank)
        results.append({"ID": pair_id, "Status": "Success", "Reg_Time": reg_time})
        
    except Exception as e:
        print(f"[Rank {rank}] [Error] {pair_id}: {e}")
        import traceback
        traceback.print_exc()
        results.append({"ID": pair_id, "Error": str(e)})

    return results

if __name__ == "__main__":
    # MPI 初始化
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # 解析并加载 Config
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', default='', help='Path to config file')
    parser.add_argument('--mode', default='static', choices=['static', 'dynamic', 'stream'], help='Pipeline mode')
    parser.add_argument(
        '--decay_mode',
        default='',
        choices=['sigmoid', 'linear', 'exponential', 'cosine'],
        help='选择形变场衰减方案，默认使用脚本原始 sigmoid'
    )
    args, _ = parser.parse_known_args()
    
    if os.path.exists(args.config):
        load_config_from_json(args.config)
    if args.decay_mode:
        Config.DECAY_MODE = args.decay_mode
    Config.SLURM_JOB_STATUS = is_slurm_job()
    if rank == 0:
        print(f'Python Slurm status:{Config.SLURM_JOB_STATUS}')

    # 加载 ROI (所有 Rank 都需要，因为 process_single_pair_task 需ll要)
    YMIN_ROI = 9999
    YMAX_ROI = 0
    try:
        Config.ROI_DATA, XMIN, XMAX, _,_ = read_roi_file(Config.ROI_FILE_PATH)
        Config.CANVAS_SIZE = [XMIN, XMAX]
        Config.ROI_CHANGE_DATA, XMIN_ROI, XMAX_ROI, YMIN_ROI, YMAX_ROI = read_roi_file(Config.ROI_CHANGE_FILE_PATH)
        if XMIN_ROI != 999999 and XMAX_ROI != 0:
            Config.CANVAS_SIZE = [XMIN_ROI, XMAX_ROI]
    except Exception as e:
        if rank == 0: print(f"Error loading ROI: {e}")
        exit(-1)
        # Dynamic mode needs ROI? Yes.
        
    config_dict = {
        "ROOT_DIR": Config.ROOT_DIR,
        "OUTPUT_DIR": Config.OUTPUT_DIR, 
        "ANTs_THREADS": Config.ANTs_THREADS,
        "SAVE_CROPPED_IMAGES": Config.SAVE_CROPPED_IMAGES,
        "SAVE_PRE_DEBUG": Config.SAVE_PRE_DEBUG,
        "RAW_HEIGHT": Config.RAW_HEIGHT,
        "JOB_ID": Config.JOB_ID,
        "CH_ID": Config.CH_ID,
        "DECAY_MODE": Config.DECAY_MODE,
        "EXP_DECAY_LAMBDA": Config.EXP_DECAY_LAMBDA,
        "rank": rank
    }

    if args.mode == 'dynamic':
        if rank == 0:
            master_loop(comm, size, config_dict)
        else:
            worker_loop(comm, rank, config_dict)
    
    elif args.mode == 'stream':
        # ================================================================
        # Stream Mode: 轮询等待预处理结果，来一对处理一对
        # 预处理程序每完成一个 Section，调用 mark_section_ready() 写标记
        # 配准程序检测到一对的两个 Section 都就绪后，立刻开始处理
        # ================================================================
        if rank == 0:
            print(f"[Stream Mode] Polling interval: {Config.POLL_INTERVAL}s")
            print(f"[Stream Mode] Ready dir: {get_ready_dir(Config.ROOT_DIR)}")
        
        # 锁目录 (Rank 0 创建)
        lock_dir = os.path.join(Config.OUTPUT_DIR, "AntsLocks")
        sem_lock_dir = os.path.join(lock_dir, ANTS_NODE_LOCK_DIR)
        if rank == 0:
            os.makedirs(lock_dir, exist_ok=True)
            os.makedirs(sem_lock_dir, exist_ok=True)
        config_dict['ANTs_LOCK_DIR'] = sem_lock_dir
        comm.Barrier()
        
        processed_count = 0
        param_combinations = Config.PARAM_STRATEGIES
        pre_copy_done = False
        
        while True:
            # 扫描已就绪的数据对
            ready_pairs = find_data_pairs(Config.ROOT_DIR, check_ready=True)
            ready_pairs.sort(key=lambda x: x['id'])
            
            # Rank 0: 首次发现就绪对时做预拷贝
            if rank == 0 and not pre_copy_done and ready_pairs:
                print(f'[Rank 0] Start copy pre images.')
                master_copy_preimages(config_dict, Config.BEGIN_SECTION, [YMIN_ROI, YMAX_ROI])
                print(f'[Rank 0] Start copy pre images done.')
                pre_copy_done = True
            comm.Barrier()
            
            new_task_found = False
            for pair in ready_pairs:
                pair_id = pair['id']
                lock_path = os.path.join(lock_dir, pair_id + ".lock")
                done_path = os.path.join(lock_dir, pair_id + ".done")
                
                if os.path.exists(done_path):
                    continue
                
                # 尝试抢锁
                lock_fd = None
                try:
                    lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
                    if os.path.exists(done_path):
                        os.close(lock_fd)
                        continue
                except OSError:
                    continue
                
                new_task_found = True
                try:
                    with TimingBlock(f"{pair_id} 整体处理", rank):
                        _ = process_global_stitch_internal(pair, param_combinations, config_dict, lock_path=lock_path)
                    with open(done_path, 'w') as f:
                        f.write(f"Rank_{rank}_Success")
                    processed_count += 1
                except Exception as e:
                    print(f"[Rank {rank}] Failed {pair_id}: {e}")
                    with open(lock_path + ".failed", 'w') as f:
                        f.write(str(e))
                finally:
                    # [内存优化] 迭代间强制归还内存，防止RSS膨胀导致下一轮OOM
                    force_gc("迭代间清理(stream)", rank)
                    if lock_fd is not None:
                        os.close(lock_fd)
                    try:
                        if os.path.exists(lock_path):
                            os.unlink(lock_path)
                    except:
                        pass
            
            # 检查退出条件
            pipeline_done = is_pipeline_complete(Config.ROOT_DIR)
            if pipeline_done:
                # 预处理全部完成，做最后一轮扫描确认所有任务都处理完
                final_pairs = find_data_pairs(Config.ROOT_DIR, check_ready=True)
                all_done = all(
                    os.path.exists(os.path.join(lock_dir, p['id'] + ".done"))
                    for p in final_pairs
                )
                if all_done:
                    if rank == 0:
                        print(f"[Stream Mode] Pipeline complete. All {len(final_pairs)} pairs processed.")
                    break
            
            if Config.EXPECTED_SECTIONS > 0:
                ready_count = count_ready_sections(Config.ROOT_DIR)
                if ready_count >= Config.EXPECTED_SECTIONS:
                    # 所有预期 Section 就绪，同上做最终检查
                    final_pairs = find_data_pairs(Config.ROOT_DIR, check_ready=True)
                    all_done = all(
                        os.path.exists(os.path.join(lock_dir, p['id'] + ".done"))
                        for p in final_pairs
                    )
                    if all_done:
                        if rank == 0:
                            print(f"[Stream Mode] All {Config.EXPECTED_SECTIONS} sections ready and processed.")
                        break
            
            # 没有新任务，等待
            if not new_task_found:
                if rank == 0:
                    ready_n = count_ready_sections(Config.ROOT_DIR)
                    print(f"[Stream Mode] Waiting... ({ready_n} sections ready, {processed_count} pairs done)")
                time.sleep(Config.POLL_INTERVAL)
        
        print(f"[Rank {rank}] Stream mode exiting. Processed {processed_count} tasks.")
        comm.Barrier()
            
    else:
                # Static Decentralized Mode (File Lock for Task Grabbing)
        # 每个Rank独立扫描数据，并独立竞争任务锁
        print(f"[Rank {rank}] Scanning data independently...")
        with TimingBlock("扫描数据对", rank):
            all_pairs = find_data_pairs(Config.ROOT_DIR)
        
        # 确保任务列表顺序一致 [Critical]
        # find_data_pairs 内部已经排序，但这里再次强制通过 ID 排序以策万全
        all_pairs.sort(key=lambda x: x['id'])
        
        total_tasks = len(all_pairs)
        if rank == 0:
            print(f"Total tasks found: {total_tasks}")
            
        # 锁目录
        lock_dir = os.path.join(Config.OUTPUT_DIR, "AntsLocks")
        sem_lock_dir = os.path.join(lock_dir, ANTS_NODE_LOCK_DIR)
        if rank == 0:
            shutil.rmtree(lock_dir,ignore_errors=True)
            os.makedirs(lock_dir, exist_ok=True)
            shutil.rmtree(sem_lock_dir,ignore_errors=True)
            os.makedirs(sem_lock_dir, exist_ok=True)
        
        config_dict['ANTs_LOCK_DIR'] = sem_lock_dir
        # 等待目录创建完成
        comm.Barrier()
        
        print(f"[Rank {rank}] Start competing for tasks...")
        
        processed_count = 0
        param_combinations = Config.PARAM_STRATEGIES
        
        if rank == 0:
            with TimingBlock("预拷贝首Section原始图像", rank):
                master_copy_preimages(config_dict,Config.BEGIN_SECTION,[YMIN_ROI,YMAX_ROI])
        
        for pair in all_pairs:
            pair_id = pair['id']
            # 使用更平坦的锁文件结构，避免过多子目录
            lock_path = os.path.join(lock_dir, pair_id + ".lock")
            done_path = os.path.join(lock_dir, pair_id + ".done")
            
            # 1. Check Done
            if os.path.exists(done_path):
                continue
                
            # 2. Try Acquire Lock
            lock_fd = None
            try:
                # O_CREAT | O_EXCL 保证原子性创建，如果文件已存在则抛出 FileExistsError
                # O_RDWR 使得我们可以拥有一个文件描述符
                lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
                
                # [Optimization] 获取锁后再次检查 Done，防止获取锁的间隙被别人完成了(极小概率但存在)
                if os.path.exists(done_path):
                    os.close(lock_fd)
                    continue
                    
            except OSError:
                # 文件已存在 (被别人锁住 或 已完成)，跳过
                continue
            
            # 3. Process Task (Hold the lock by keeping file open/existing)
            # print(f"[Rank {rank}] Claimed {pair_id}")
            try:
                # 执行
                with TimingBlock(f"{pair_id} 整体处理", rank) as tb_task:
                    _ = process_global_stitch_internal(pair, param_combinations, config_dict, lock_path=lock_path)
                
                # 标记完成
                with open(done_path, 'w') as f:
                    f.write(f"Rank_{rank}_Success")
                
                processed_count += 1
                
            except Exception as e:
                print(f"[Rank {rank}] Failed {pair_id}: {e}")
                # 记录失败信息
                with open(lock_path + ".failed", 'w') as f:
                    f.write(str(e))
            finally:
                # [内存优化] 迭代间强制归还内存，防止RSS膨胀导致下一轮OOM
                force_gc("迭代间清理(static)", rank)
                if lock_fd is not None:
                    os.close(lock_fd)
                
                # 清理锁文件，便于可能的重试或清理 (但有了 done 文件，别人也不会再抢)
                try:
                    if os.path.exists(lock_path):
                        os.unlink(lock_path)
                except:
                    pass

        print(f"[Rank {rank}] Exiting pipeline. Processed {processed_count} tasks.")
        comm.Barrier()
