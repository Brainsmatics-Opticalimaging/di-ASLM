import os
import shutil
import json
import argparse
from concurrent.futures import ThreadPoolExecutor
import time
import sys
from mpi4py import MPI
import hashlib

def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def copy_worker(task):
    """
    Task worker for copying a single file.
    task: (src_path, dst_path)
    """
    src_path, dst_path = task
    try:
        # Create destination directory if it doesn't exist
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        # Copy file and preserve metadata (timestamps)
        shutil.copy2(src_path, dst_path)
        return True, None
    except Exception as e:
        return False, f"Failed: {src_path} -> {dst_path} | Error: {e}"

def main():
    # Initialize MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    
    parser = argparse.ArgumentParser(description="Copy Fusion files back to Transforms directory (Overwrite) with MPI parallelization.")
    parser.add_argument('-c', '--config', default='config.json', help='Path to config file')
    parser.add_argument('-w', '--workers', type=int, default=16, help='Number of parallel threads per MPI process')
    parser.add_argument('--dry-run', action='store_true', help='Print what would be done without copying')
    
    args = parser.parse_args()

    if rank == 0:
        print(f"=" * 60)
        print(f"MPI Parallel File Copy (Fusion -> Transforms)")
        print(f"=" * 60)
        print(f"MPI Processes: {size}")
        print(f"Threads per process: {args.workers}")
        print(f"Total parallel capacity: {size * args.workers}")
        print(f"=" * 60)

    if not os.path.exists(args.config):
        if rank == 0:
            print(f"[Error] Config file not found: {args.config}")
        sys.exit(1)

    if rank == 0:
        print(f"Loading config: {args.config}")
    try:
        config = load_config(args.config)
    except Exception as e:
        if rank == 0:
            print(f"[Error] Failed to parse config json: {e}")
        sys.exit(1)

    # Extract paths
    # Note: User wants to copy FROM Fusion (output_path) TO Transforms (input_path)
    try:
        fusion_conf = config['fusion']
        autopipeline_conf = config['autopipeline']
        auto_conf = config['autopipeline']
        common = config['common']
        
        # The 'output_path' of fusion step is our SOURCE for this copy operation
        src_root = fusion_conf['output_path'] 
        # The 'input_path' of fusion step (Transforms) is our DESTINATION
        dst_root = fusion_conf['input_path']

        if 'job_id' in autopipeline_conf:
            job_id = str(autopipeline_conf['job_id'])
        elif 'job_id' in common:
            job_id = str(common['job_id'])
        else:
            print('Cannot find job_id in config.json')
            exit(-1)
            
        if 'ch_id' in autopipeline_conf:
            ch_id = str(autopipeline_conf['ch_id'])
        elif 'job_id' in common:
            ch_id = str(common['ch_id'])
        else:
            print('Cannot find ch_id in config.json')
            exit(-1)
    except KeyError as e:
        if rank == 0:
            print(f"[Error] Config missing required key: {e}")
            print("Ensure keys exist: fusion->[input_path, output_path], autopipeline->[job_id, ch_id].")
        sys.exit(1)

    # Only rank 0 checks source directory existence
    if rank == 0:
        if not os.path.exists(src_root):
            print(f"[Error] Source directory does not exist: {src_root}")
            comm.Abort(1)

    # Normalized paths (all ranks need these)
    src_root = os.path.normpath(src_root)
    dst_root = os.path.normpath(dst_root)

    folder_prefix = f"{job_id}_{ch_id}_"
    
    if rank == 0:
        print(f"Source (Fusion):     {src_root}")
        print(f"Target (Transforms): {dst_root}")
        print(f"Mapping Pattern:     '{folder_prefix}XXXXX' -> 'Transforms/XXXXX'")
        print("-" * 60)
        print(f"[Info] Each rank will scan and select its own tasks (distributed scanning)")

    # All ranks scan the file system and select their own tasks
    # This avoids memory/communication overhead from broadcasting large task lists
    my_tasks = []
    my_total_size = 0

    # Walk through the source directory (all ranks do this independently)
    for root, dirs, files in os.walk(src_root):
        # Calculate relative path of current directory from src_root
        rel_dir = os.path.relpath(root, src_root)
        
        if rel_dir == '.' or 'lock' in rel_dir:
            continue
            
        # Split path to check top-level folder name
        parts = rel_dir.split(os.sep)
        top_folder = parts[0]
        
        # Check if top folder matches the prefix pattern
        if top_folder.startswith(folder_prefix):
            # Extract the raw number part
            target_folder_name = top_folder[len(folder_prefix):]
            
            # Reconstruct the destination relative path
            new_parts = list(parts)
            new_parts[0] = target_folder_name
            dest_rel_dir = os.path.join(*new_parts)
            
            for filename in files:
                src_file_path = os.path.join(root, filename)
                
                # Use deterministic hash to assign file to a specific rank
                # CRITICAL: Must use deterministic hash (not Python's hash())
                # because Python's hash() is randomized per process!
                hash_str = f"{src_file_path}:{filename}"
                file_hash = int(hashlib.md5(hash_str.encode()).hexdigest(), 16) % size
                
                # Only this rank processes this file
                if file_hash == rank:
                    # Final destination: dst_root/00130/filename
                    dst_file_path = os.path.join(dst_root, top_folder, filename)
                    if os.path.exists(dst_file_path) != True:
                        dst_file_path = os.path.join(dst_root, dest_rel_dir, filename)
                    if os.path.exists(dst_file_path) != True:
                        print(f'[Rank {rank}] Cannot find dst file path:{dst_file_path}')
                        comm.Abort(1)
                    
                    my_tasks.append((src_file_path, dst_file_path))
                    my_total_size += os.path.getsize(src_file_path)
    
    # Each rank has selected its own tasks
    my_file_count = len(my_tasks)
    
    # Gather statistics from all ranks for reporting
    all_file_counts = comm.gather(my_file_count, root=0)
    all_sizes = comm.gather(my_total_size, root=0)
    
    if rank == 0:
        total_files = sum(all_file_counts)
        total_size = sum(all_sizes)
        print(f"\n[Scanning Complete]")
        print(f"Total files found: {total_files}")
        print(f"Total size: {total_size / (1024*1024):.2f} MB")
        print(f"\n[Task Distribution]")
        for r in range(size):
            print(f"  Rank {r}: {all_file_counts[r]} files ({all_sizes[r] / (1024*1024):.2f} MB)")
        print("-" * 60)
        
        if total_files == 0:
            print("[Rank 0] No files found in source directory.")
    
    # Check if any files found
    total_file_count = comm.bcast(sum(all_file_counts) if rank == 0 else None, root=0)
    
    if total_file_count == 0:
        sys.exit(0)

    if args.dry_run:
        # In dry-run mode, each rank prints some of its tasks
        for r in range(size):
            if rank == r:
                print(f"\n[Rank {r}] Dry Run - First 10 of my {my_file_count} tasks:")
                for s, d in my_tasks[:10]:
                    print(f"  {s} -> {d}")
                if my_file_count > 10:
                    print(f"  ... and {my_file_count - 10} more.")
            comm.Barrier()  # Ensure ordered printing
        sys.exit(0)

    # Start copying
    print(f"[Rank {rank}] Processing {my_file_count} files ({my_total_size / (1024*1024):.2f} MB) with {args.workers} threads...")
    start_time = time.time()
    
    success_cnt = 0
    fail_cnt = 0
    
    # Use ThreadPoolExecutor for I/O bound tasks (per MPI process)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        # Submit all tasks for this rank
        futures = {executor.submit(copy_worker, t): t for t in my_tasks}
        
        # Process results as they complete
        completed = 0
        for future in futures:
            success, err_msg = future.result()
            completed += 1
            
            if success:
                success_cnt += 1
            else:
                fail_cnt += 1
                print(f"\n[Rank {rank}] {err_msg}")
            
            # Simple progress bar for this rank
            if completed % 50 == 0 or completed == my_file_count:
                percent = (completed / my_file_count) * 100 if my_file_count > 0 else 100
                elapsed = time.time() - start_time
                speed = completed / elapsed if elapsed > 0 else 0
                print(f"[Rank {rank}] Progress: {completed}/{my_file_count} ({percent:.1f}%) | Speed: {speed:.1f} files/s")

    my_duration = time.time() - start_time
    
    # Gather results from all ranks
    all_success = comm.gather(success_cnt, root=0)
    all_fail = comm.gather(fail_cnt, root=0)
    all_duration = comm.gather(my_duration, root=0)
    all_task_counts = comm.gather(my_file_count, root=0)
    all_task_sizes = comm.gather(my_total_size, root=0)
    
    # Wait for all ranks to finish
    comm.Barrier()
    
    # Rank 0 prints summary
    if rank == 0:
        total_success = sum(all_success)
        total_fail = sum(all_fail)
        max_duration = max(all_duration)
        total_files = sum(all_task_counts)
        total_size = sum(all_task_sizes)
        
        print(f"\n{'=' * 60}")
        print(f"Copy Completed")
        print(f"{'=' * 60}")
        print(f"Total files processed: {total_files}")
        print(f"Total size: {total_size / (1024*1024):.2f} MB")
        print(f"Total time: {max_duration:.2f}s")
        print(f"Overall speed: {total_files / max_duration:.1f} files/s")
        print(f"Overall throughput: {(total_size / (1024*1024)) / max_duration:.2f} MB/s")
        print(f"\n[Results]")
        print(f"Success: {total_success}")
        print(f"Failed: {total_fail}")
        print(f"\n[Per-Rank Statistics]")
        for r in range(size):
            rank_speed = all_task_counts[r] / all_duration[r] if all_duration[r] > 0 else 0
            print(f"  Rank {r}: {all_task_counts[r]} files ({all_task_sizes[r] / (1024*1024):.2f} MB), "
                  f"{all_success[r]} success, {all_fail[r]} fail, "
                  f"{all_duration[r]:.2f}s, {rank_speed:.1f} files/s")
        print(f"{'=' * 60}")

if __name__ == "__main__":
    main()
