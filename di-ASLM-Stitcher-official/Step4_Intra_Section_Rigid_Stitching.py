#!/usr/bin/env python3
"""
将配准后的条带图像拼接成统一大小的全切片图像 (MPI并行版)

功能：
1. 读取config.json获取参数
2. 读取ROI文件确定全局画布大小
3. 读取Transforms目录中的配准结果
4. 将每个条带贴到对应位置（根据ROI信息）
5. 应用刚性配准参数（offset_x, offset_y）
6. 输出统一大小的图像

用法：
# 单进程运行
python stitch_registered.py -c config.json [-o output_dir] [--section SECTION_ID] [--layer LAYER_ID]

# MPI并行运行
mpirun -np 8 python stitch_registered.py -c config.json
"""

import os
import sys
import json
import argparse
import numpy as np
import tifffile as tiff
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# MPI 支持 (可选)
try:
    from mpi4py import MPI
    HAS_MPI = True
except ImportError:
    HAS_MPI = False
    MPI = None

# tqdm 支持 (可选，SLURM环境下禁用)
def _is_slurm():
    return 'SLURM_JOB_ID' in os.environ or 'SLURM_JOBID' in os.environ

if _is_slurm():
    def tqdm(iterable, **kwargs):
        return iterable
else:
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(iterable, **kwargs):
            return iterable


def read_roi_file(roipath):
    """读取ROI文件，返回ROI数据和全局范围"""
    result = {}
    XMIN = 999999
    XMAX = 0
    YMIN = 999999
    YMAX = 0
    
    if not os.path.exists(roipath):
        print(f'ROI文件不存在: {roipath}')
        return None, XMIN, XMAX, YMIN, YMAX
    
    with open(roipath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 8:
                continue
            try:
                sec_id = int(parts[0])
                x_range = parts[2].split('-')
                y_range = parts[4].split('-')
                block_size = int(parts[6])
                y_start = int(y_range[0])
                y_end = int(y_range[1])
                x_start = int(x_range[0])
                x_end = int(x_range[1])
                
                XMIN = min(XMIN, x_start)
                XMAX = max(XMAX, x_end)
                YMIN = min(YMIN, y_start)
                YMAX = max(YMAX, y_end)
                
                result[sec_id] = {
                    'sec_id': sec_id,
                    'x_start': x_start,
                    'y_start': y_start,
                    'x_end': x_end,
                    'y_end': y_end,
                    'block_size': block_size
                }
            except Exception as e:
                print(f"解析ROI行失败: {line.strip()}, 错误: {e}")
                continue
    
    return result, XMIN, XMAX, YMIN, YMAX


def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r') as f:
        return json.load(f)


def tiff_write_scanline(file_path, data):
    """
    使用 Scanline 方式写入 TIFF 文件 (对应 C++ PBitLab-TDat.cpp 中的 writeImage/TIFFWrite)
    
    TIFF tags 对应关系:
      TIFFTAG_SAMPLESPERPIXEL = 1
      TIFFTAG_BITSPERSAMPLE   = 根据 dtype 自动判断
      TIFFTAG_ORIENTATION     = ORIENTATION_LEFTTOP (top-left)
      TIFFTAG_PLANARCONFIG    = PLANARCONFIG_CONTIG
      TIFFTAG_PHOTOMETRIC     = PHOTOMETRIC_MINISBLACK
      TIFFTAG_ROWSPERSTRIP    = 1  (关键: 每strip一行, 即scanline模式)
      TIFFTAG_COMPRESSION     = COMPRESSION_LZW
    """
    height, width = data.shape
    tiff.imwrite(
        file_path,
        data,
        bigtiff=True,
        photometric='minisblack',
        planarconfig='contig',
        rowsperstrip=1,
        compression='lzw',
        # 对应 TIFFOpen("w8") 使用 BigTIFF
    )


def stitch_section_layer(
    input_dir,
    output_path,
    section_id,
    layer_idx,
    roi_data,
    global_xmin,
    global_xmax,
    global_ymin,
    global_ymax,
    job_id,
    ch_id,
    offset_x=108,
    offset_y=-20,
    raw_height=240
):
    """
    拼接单个section的单层图像
    
    参数:
        input_dir: Transforms目录路径
        output_path: 输出文件路径
        section_id: 切片ID
        layer_idx: 层索引 (1-240)
        roi_data: ROI数据字典
        global_xmin/xmax: 全局X范围
        global_ymin/ymax: 全局Y范围
        job_id: 作业ID
        ch_id: 通道ID
        offset_x: 水平重叠像素（默认108）
        offset_y: 垂直偏移（交替正负，默认-20）
        raw_height: 每个section的层数（默认240）
    """
    
    # 检查section是否在ROI中
    if section_id not in roi_data:
        print(f"[Warning] Section {section_id} 不在ROI中，跳过")
        return None
    
    roi = roi_data[section_id]
    
    # 计算全局画布尺寸
    # X方向（垂直高度）：所有切片的X并集
    canvas_h = global_xmax - global_xmin + 1
    
    # Y方向（水平宽度）：根据条带数量和重叠计算
    num_strips = global_ymax - global_ymin + 1
    
    # 读取第一张图获取条带尺寸
    first_strip_dir = os.path.join(input_dir, f"{job_id}_{ch_id}_{roi['y_start']}")
    raw_idx = (section_id - 1) * raw_height + layer_idx
    first_strip_path = os.path.join(first_strip_dir, f"{job_id}_{raw_idx:05d}_{roi['y_start']}_{ch_id}.tif")
    
    if not os.path.exists(first_strip_path):
        print(f"[Warning] 文件不存在: {first_strip_path}")
        return None
    
    try:
        img0 = tiff.imread(first_strip_path)
    except Exception as e:
        print(f"[Error] 读取图像失败: {first_strip_path}, 错误: {e}")
        return None
    
    strip_h, strip_w = img0.shape
    stride_x = strip_w - offset_x
    canvas_w = strip_w + (num_strips - 1) * stride_x
    
    # 创建画布
    canvas = np.zeros((canvas_h, canvas_w), dtype=img0.dtype)
    
    # 创建权重遮罩用于羽化融合
    ramp_up = np.arange(1, offset_x + 1, dtype=np.float32) / (offset_x + 1)
    ramp_down = np.arange(offset_x, 0, -1, dtype=np.float32) / (offset_x + 1)
    ramp_up = ramp_up[np.newaxis, :]
    ramp_down = ramp_down[np.newaxis, :]
    
    # 当前section的Y范围（条带编号）
    sec_y_start = roi['y_start']
    sec_y_end = roi['y_end']
    sec_x_pos = roi['x_start'] - global_xmin  # 在画布上的垂直起始位置
    
    # 收集所有条带路径
    strip_paths = []
    for y_idx in range(global_ymin, global_ymax + 1):
        strip_dir = os.path.join(input_dir, f"{job_id}_{ch_id}_{y_idx}")
        strip_path = os.path.join(strip_dir, f"{job_id}_{raw_idx:05d}_{y_idx}_{ch_id}.tif")
        strip_paths.append((y_idx, strip_path))
    
    # 多线程读取图像
    def safe_read(args):
        y_idx, path = args
        try:
            if os.path.exists(path):
                return y_idx, tiff.imread(path)
        except:
            pass
        return y_idx, None
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        images = list(executor.map(safe_read, strip_paths))
    
    # 拼接图像
    for i, (y_idx, img) in enumerate(images):
        if img is None:
            continue
        
        # 计算在画布上的水平位置
        strip_idx = y_idx - global_ymin  # 条带在全局的索引
        curr_x = strip_idx * stride_x
        
        # 计算垂直位置（根据条带所属的section）
        # 如果条带属于当前section，使用当前section的x_pos
        # 否则条带不属于当前section（理论上不应该出现）
        if sec_y_start <= y_idx <= sec_y_end:
            curr_y = sec_x_pos + (offset_y if (y_idx - sec_y_start) % 2 == 1 else 0)
        else:
            # 条带不属于当前section，跳过
            continue
        
        img_float = img.astype(np.float32)
        
        # 应用羽化（在重叠区域）
        if offset_x > 0:
            if strip_idx > 0:
                img_float[:, :offset_x] *= ramp_up
            if strip_idx < num_strips - 1:
                img_float[:, -offset_x:] *= ramp_down
        
        # 计算精确的粘贴坐标
        canvas_y_start = max(0, curr_y)
        canvas_y_end = min(canvas_h, curr_y + strip_h)
        img_y_start = max(0, -curr_y)
        img_y_end = img_y_start + (canvas_y_end - canvas_y_start)
        
        if canvas_y_start >= canvas_y_end or img_y_start >= img_y_end:
            continue
        
        # 累加到画布
        canvas[canvas_y_start:canvas_y_end, curr_x:curr_x + strip_w] += \
            img_float[img_y_start:img_y_end, :].astype(canvas.dtype)
    
    # 返回拼接后的画布数据，由调用方负责写入
    return canvas


def process_all_sections(config, roi_data, global_xmin, global_xmax, global_ymin, global_ymax, 
                         output_dir, section_filter=None, layer_filter=None, rank=0, size=1,
                         tdat_dir=None):
    """处理所有切片 (支持MPI并行)"""
    
    # 必须从 stitch.input_path 读取
    if 'stitch' not in config or 'input_path' not in config['stitch']:
        raise ValueError("config.json 中必须包含 stitch.input_path 配置")
    input_dir = config['stitch']['input_path']
    
    job_id = config['common']['job_id']
    ch_id = config['common']['ch_id']
    raw_height = config['autopipeline'].get('raw_height', 240)
    offset_x = config['autopipeline'].get('offset_x', 108)
    offset_y = config['autopipeline'].get('offset_y', -20)
    begin_section = config['common'].get('begin_section', 1)
    end_section = config['common'].get('end_section', 9999)
    
    # 过滤section范围
    sections = sorted([s for s in roi_data.keys() if begin_section <= s <= end_section])
    
    if section_filter is not None:
        sections = [s for s in sections if s == section_filter]
    
    if not sections:
        if rank == 0:
            print("没有找到需要处理的section")
        return
    
    # 构建所有任务列表 (section_id, layer_idx)
    all_tasks = []
    for sec_id in sections:
        layers = range(1, raw_height + 1) if layer_filter is None else [layer_filter]
        for layer_idx in layers:
            all_tasks.append((sec_id, layer_idx))
    
    total_tasks = len(all_tasks)
    
    if rank == 0:
        print(f"总任务数: {total_tasks} (sections={len(sections)}, layers/section={raw_height if layer_filter is None else 1})")
        print(f"全局画布: X=[{global_xmin}, {global_xmax}], Y=[{global_ymin}, {global_ymax}]")
        print(f"刚性配准参数: offset_x={offset_x}, offset_y={offset_y}")
        if size > 1:
            print(f"MPI并行: {size} 个进程")
    
    # MPI 静态任务分配：每个 rank 处理 tasks[rank::size]
    my_tasks = all_tasks[rank::size]
    
    if rank == 0:
        print(f"[Rank {rank}] 分配到 {len(my_tasks)} 个任务")
    
    processed = 0
    failed = 0
    
    # 使用 tqdm 显示进度（仅 rank 0 或单进程模式）
    task_iter = tqdm(my_tasks, desc=f"[Rank {rank}]") if (rank == 0 or size == 1) else my_tasks
    
    for sec_id, layer_idx in task_iter:
        raw_idx = (sec_id - 1) * raw_height + layer_idx
        output_path = os.path.join(output_dir, f"{job_id}_{raw_idx:05d}_{ch_id}.tif")
        
        tdat_path = None
        if tdat_dir:
            tdat_path = os.path.join(tdat_dir, f"{job_id}_{raw_idx:05d}_{ch_id}.tif")
        
        # 检查是否已存在且文件完整（断点续传）
        normal_exists = False
        tdat_exists = False
        if os.path.exists(output_path):
            try:
                test_img = tiff.imread(output_path)
                if test_img is not None and test_img.size > 0:
                    normal_exists = True
            except Exception:
                pass
        if tdat_path and os.path.exists(tdat_path):
            try:
                test_img = tiff.imread(tdat_path)
                if test_img is not None and test_img.size > 0:
                    tdat_exists = True
            except Exception:
                pass
        
        # 如果所有输出都已完成，跳过
        if normal_exists and (not tdat_dir or tdat_exists):
            processed += 1
            continue
        
        canvas = stitch_section_layer(
            input_dir=input_dir,
            output_path=output_path,
            section_id=sec_id,
            layer_idx=layer_idx,
            roi_data=roi_data,
            global_xmin=global_xmin,
            global_xmax=global_xmax,
            global_ymin=global_ymin,
            global_ymax=global_ymax,
            job_id=job_id,
            ch_id=ch_id,
            offset_x=offset_x,
            offset_y=offset_y,
            raw_height=raw_height
        )
        
        if canvas is None:
            failed += 1
            continue
        
        # 使用多线程同时写入普通结果和 Scanline 结果
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        write_futures = []
        with ThreadPoolExecutor(max_workers=2) as write_pool:
            if not normal_exists:
                write_futures.append(write_pool.submit(
                    tiff.imwrite, output_path, canvas, bigtiff=True, compression='lzw'
                ))
            if tdat_dir and not tdat_exists:
                os.makedirs(os.path.dirname(tdat_path), exist_ok=True)
                write_futures.append(write_pool.submit(
                    tiff_write_scanline, tdat_path, canvas
                ))
            for fut in as_completed(write_futures):
                fut.result()  # 抛出写入异常
        
        processed += 1
    
    # MPI 汇总结果
    if HAS_MPI and size > 1:
        comm = MPI.COMM_WORLD
        total_processed = comm.reduce(processed, op=MPI.SUM, root=0)
        total_failed = comm.reduce(failed, op=MPI.SUM, root=0)
        if rank == 0:
            print(f"\n完成! 成功: {total_processed}, 失败: {total_failed}")
    else:
        print(f"\n[Rank {rank}] 完成! 成功: {processed}, 失败: {failed}")


def test_stitch_two_images(img1_path, img2_path, output_path, offset_x=108, offset_y=-20):
    """
    测试两张相邻条带图像的拼接效果，同时输出使用参数和不使用参数的结果。

    参数:
        img1_path: 第一张图像路径（左侧条带）
        img2_path: 第二张图像路径（右侧条带）
        output_path: 输出路径（会生成 _no_offset 和 _with_offset 两个文件）
        offset_x: 水平重叠像素
        offset_y: 垂直偏移像素
    """
    img1 = tiff.imread(img1_path)
    img2 = tiff.imread(img2_path)

    if img1.ndim != 2 or img2.ndim != 2:
        print(f"[Error] 仅支持2D灰度图像, img1.ndim={img1.ndim}, img2.ndim={img2.ndim}")
        return

    h1, w1 = img1.shape
    h2, w2 = img2.shape
    print(f"图像1: {img1_path}, shape=({h1}, {w1}), dtype={img1.dtype}")
    print(f"图像2: {img2_path}, shape=({h2}, {w2}), dtype={img2.dtype}")
    print(f"参数: offset_x={offset_x}, offset_y={offset_y}")

    base, ext = os.path.splitext(output_path)
    out_no_offset = base + "_no_offset" + ext
    out_with_offset = base + "_with_offset" + ext
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    # ===== 1. 不使用参数：直接水平拼接，无重叠无偏移 =====
    canvas_h_no = max(h1, h2)
    canvas_w_no = w1 + w2
    canvas_no = np.zeros((canvas_h_no, canvas_w_no), dtype=img1.dtype)
    canvas_no[:h1, :w1] = img1
    canvas_no[:h2, w1:w1 + w2] = img2
    tiff.imwrite(out_no_offset, canvas_no, bigtiff=True, compression='lzw')
    print(f"[无参数] 直接拼接结果: {out_no_offset}, shape=({canvas_h_no}, {canvas_w_no})")

    # ===== 2. 使用参数：带重叠羽化 + 垂直偏移 =====
    stride = w1 - offset_x  # 第二张图水平起始位置
    canvas_h = max(h1, h2 + abs(offset_y))
    canvas_w = w1 + w2 - offset_x  # stride + w2
    canvas_with = np.zeros((canvas_h, canvas_w), dtype=np.float32)

    # 羽化权重
    if offset_x > 0:
        ramp_down = np.arange(offset_x, 0, -1, dtype=np.float32) / (offset_x + 1)
        ramp_up = np.arange(1, offset_x + 1, dtype=np.float32) / (offset_x + 1)
    else:
        ramp_down = np.array([], dtype=np.float32)
        ramp_up = np.array([], dtype=np.float32)

    # 放置图像1 (y偏移=0)
    img1_f = img1.astype(np.float32)
    if offset_x > 0:
        img1_f[:, -offset_x:] *= ramp_down[np.newaxis, :]
    canvas_with[:h1, :w1] += img1_f

    # 放置图像2 (应用offset_y垂直偏移)
    img2_f = img2.astype(np.float32)
    if offset_x > 0:
        img2_f[:, :offset_x] *= ramp_up[np.newaxis, :]

    # 第二张图的垂直起始位置
    y2_start = max(0, offset_y)
    y2_end = min(canvas_h, offset_y + h2)
    img_y_start = max(0, -offset_y)
    img_y_end = img_y_start + (y2_end - y2_start)

    canvas_with[y2_start:y2_end, stride:stride + w2] += img2_f[img_y_start:img_y_end, :]

    # 转换回原始类型
    canvas_result = np.clip(canvas_with, 0, np.iinfo(img1.dtype).max if np.issubdtype(img1.dtype, np.integer) else np.finfo(img1.dtype).max)
    canvas_result = canvas_result.astype(img1.dtype)
    tiff.imwrite(out_with_offset, canvas_result, bigtiff=True, compression='lzw')
    print(f"[有参数] 重叠羽化拼接结果: {out_with_offset}, shape=({canvas_h}, {canvas_w})")
    print(f"  重叠区域宽度: {offset_x}px, 垂直偏移: {offset_y}px")
    print("完成!")


def main():
    # MPI 初始化
    if HAS_MPI:
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
    else:
        rank = 0
        size = 1
    
    parser = argparse.ArgumentParser(description='将配准后的条带图像拼接成统一大小的全切片图像 (MPI并行)')
    parser.add_argument('-c', '--config', required=False, default=None, help='config.json路径')
    parser.add_argument('-o', '--output', default=None, help='输出目录 (默认: config中fusion.output_path/Stitched)')
    parser.add_argument('--section', type=int, default=None, help='只处理指定的section ID')
    parser.add_argument('--layer', type=int, default=None, help='只处理指定的层 (1-240)')
    parser.add_argument('--dry-run', action='store_true', help='仅显示参数，不执行处理')
    
    # 测试模式参数
    parser.add_argument('--test', action='store_true', help='测试模式：拼接两张图像对比效果')
    parser.add_argument('--img1', type=str, default=None, help='[测试] 第一张图像路径（左侧条带）')
    parser.add_argument('--img2', type=str, default=None, help='[测试] 第二张图像路径（右侧条带）')
    parser.add_argument('--test-output', type=str, default=None, help='[测试] 输出图像路径')
    parser.add_argument('--offset-x', type=int, default=108, help='[测试] 水平重叠像素 (默认: 108)')
    parser.add_argument('--offset-y', type=int, default=-20, help='[测试] 垂直偏移像素 (默认: -20)')
    
    args = parser.parse_args()
    
    # 测试模式
    if args.test:
        if not args.img1 or not args.img2 or not args.test_output:
            parser.error("测试模式需要指定 --img1, --img2 和 --test-output")
        test_stitch_two_images(args.img1, args.img2, args.test_output, args.offset_x, args.offset_y)
        return
    
    # 加载配置
    if not args.config:
        parser.error("非测试模式下必须指定 -c/--config")
    if not os.path.exists(args.config):
        if rank == 0:
            print(f"配置文件不存在: {args.config}")
        sys.exit(1)
    
    config = load_config(args.config)
    
    # 读取ROI文件
    roi_path = config['common'].get('roi_change_file_path') or config['common'].get('roi_file_path')
    if not roi_path:
        if rank == 0:
            print("配置中未指定ROI文件路径")
        sys.exit(1)
    
    if rank == 0:
        print(f"读取ROI文件: {roi_path}")
    roi_data, global_xmin, global_xmax, global_ymin, global_ymax = read_roi_file(roi_path)
    
    if roi_data is None:
        sys.exit(1)
    
    if rank == 0:
        print(f"找到 {len(roi_data)} 个section的ROI信息")
        print(f"全局范围: X=[{global_xmin}, {global_xmax}], Y=[{global_ymin}, {global_ymax}]")
    
    # 确定输出目录
    output_dir = args.output
    if output_dir is None:
        # 必须从 stitch.output_path 读取
        if 'stitch' not in config or 'output_path' not in config['stitch']:
            raise ValueError("config.json 中必须包含 stitch.output_path 配置")
        output_dir = config['stitch']['output_path']
    
    # 检查 Tdat_path 配置
    tdat_dir = config.get('stitch', {}).get('Tdat_path', None)
    
    if rank == 0:
        print(f"输出目录: {output_dir}")
        if tdat_dir:
            print(f"Tdat Scanline 输出目录: {tdat_dir}")
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        if tdat_dir:
            os.makedirs(tdat_dir, exist_ok=True)
    
    # MPI 同步，确保目录创建完成
    if HAS_MPI and size > 1:
        comm.Barrier()
    
    if args.dry_run:
        if rank == 0:
            print("\n[Dry Run] 参数检查完成，未执行实际处理")
        return
    
    # 处理
    process_all_sections(
        config=config,
        roi_data=roi_data,
        global_xmin=global_xmin,
        global_xmax=global_xmax,
        global_ymin=global_ymin,
        global_ymax=global_ymax,
        output_dir=output_dir,
        section_filter=args.section,
        layer_filter=args.layer,
        rank=rank,
        size=size,
        tdat_dir=tdat_dir
    )
    
    # MPI 最终同步
    if HAS_MPI and size > 1:
        comm.Barrier()
        if rank == 0:
            print("所有进程完成!")


if __name__ == '__main__':
    main()
