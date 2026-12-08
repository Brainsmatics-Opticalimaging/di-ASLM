"""
节点级信号量控制器 - 用于限制同一节点上的并发进程数量

包含两个类：
1. NodeSemaphore: 自动计算并发数（基于CPU核心数和ANTs线程数）
2. SimpleSemaphore: 手动指定并发数（更灵活的通用场景）

使用场景：
- SLURM批处理任务中，多个MPI进程在同一节点运行
- 需要防止节点过载，控制并发任务数量
- 跨进程的资源协调和限制

实现原理：
- 基于文件系统的信号量（适用于跨MPI进程通信）
- 原子文件操作保证并发安全
- 自动清理僵尸锁
"""

import os
import time
import socket
import psutil
import fcntl
import struct
import errno
from contextlib import contextmanager


class NodeSemaphore:
    """
    节点级信号量，限制同一节点上的并发任务数量
    
    参数:
    -------
    lock_dir : str
        锁文件存储目录（建议使用共享文件系统如 /tmp 或 /dev/shm）
    max_workers : int, optional
        最大并发数。如果为 None，则自动计算为 (CPU核心数 / ants_threads)
    ants_threads : int, optional
        每个ANTs配准任务使用的线程数（默认16）
    timeout : float, optional
        获取信号量的超时时间（秒），None 表示无限等待
    stale_timeout : int, optional
        锁文件过期时间（秒），超过此时间的锁视为僵尸锁并清理（默认3600秒）
    
    使用示例:
    ---------
    >>> from node_semaphore import NodeSemaphore
    >>> 
    >>> # 方式1: 使用 with 语句（推荐）
    >>> sem = NodeSemaphore(lock_dir="/tmp/ants_locks", ants_threads=16)
    >>> with sem:
    >>>     # 在此代码块内执行ANTs配准
    >>>     tx = ants.registration(fixed, moving, ...)
    >>> 
    >>> # 方式2: 手动管理
    >>> sem.acquire()
    >>> try:
    >>>     tx = ants.registration(fixed, moving, ...)
    >>> finally:
    >>>     sem.release()
    """
    
    def __init__(self, lock_dir, max_workers=None, ants_threads=16, 
                 timeout=None, stale_timeout=3600):
        self.lock_dir = lock_dir
        self.ants_threads = ants_threads
        self.timeout = timeout
        self.stale_timeout = stale_timeout
        
        # 确定最大并发数
        if max_workers is None:
            cpu_count = psutil.cpu_count(logical=True)
            self.max_workers = max(1, cpu_count // ants_threads)
        else:
            self.max_workers = max_workers
        
        # 获取节点唯一标识（主机名）
        self.hostname = socket.gethostname()
        
        # 信号量文件路径
        self.semaphore_dir = os.path.join(lock_dir, f"semaphore_{self.hostname}")
        os.makedirs(self.semaphore_dir, exist_ok=True)
        
        # 当前进程的锁文件（用于释放）
        self.my_lock_file = None
        self.my_lock_fd = None
        
    def _get_active_locks(self):
        """获取当前活跃的锁文件列表，自动清理过期锁"""
        active_locks = []
        current_time = time.time()
        
        if not os.path.exists(self.semaphore_dir):
            return active_locks
            
        for fname in os.listdir(self.semaphore_dir):
            if not fname.endswith('.lock'):
                continue
                
            lock_path = os.path.join(self.semaphore_dir, fname)
            try:
                # 检查锁文件修改时间
                mtime = os.path.getmtime(lock_path)
                age = current_time - mtime
                
                # 如果锁文件太旧，尝试清理
                if age > self.stale_timeout:
                    # 读取锁文件内容，检查进程是否还存在
                    try:
                        with open(lock_path, 'r') as f:
                            pid = int(f.read().strip())
                        
                        # 检查进程是否存在
                        if not psutil.pid_exists(pid):
                            # 僵尸锁，删除
                            os.unlink(lock_path)
                            continue
                    except:
                        # 无法读取或解析，视为僵尸锁
                        try:
                            os.unlink(lock_path)
                        except:
                            pass
                        continue
                
                active_locks.append(lock_path)
            except OSError:
                # 文件可能已被删除
                continue
                
        return active_locks
    
    def _create_lock_file(self):
        """
        原子创建锁文件
        
        返回:
        ------
        success : bool
            是否成功创建（True = 获取信号量成功）
        """
        # 生成唯一的锁文件名
        pid = os.getpid()
        lock_filename = f"worker_{pid}_{int(time.time()*1000000)}.lock"
        lock_path = os.path.join(self.semaphore_dir, lock_filename)
        
        try:
            # 原子创建文件（O_CREAT | O_EXCL）
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
            
            # 写入进程ID（用于僵尸锁检测）
            os.write(fd, str(pid).encode())
            os.fsync(fd)  # 强制写入磁盘
            
            self.my_lock_file = lock_path
            self.my_lock_fd = fd
            return True
            
        except OSError as e:
            if e.errno == errno.EEXIST:
                # 文件已存在（不应该发生，因为有时间戳）
                return False
            raise
    
    def acquire(self):
        """
        获取信号量（阻塞直到成功或超时）
        
        抛出:
        ------
        TimeoutError : 如果设置了 timeout 且超时
        """
        start_time = time.time()
        attempt = 0
        
        while True:
            attempt += 1
            
            # 检查当前活跃锁数量
            active_locks = self._get_active_locks()
            current_workers = len(active_locks)
            
            # 如果有空位，尝试获取
            if current_workers < self.max_workers:
                if self._create_lock_file():
                    # 成功获取
                    elapsed = time.time() - start_time
                    print(f"[Semaphore] 获取信号量成功 "
                          f"(尝试{attempt}次, 耗时{elapsed:.2f}s, "
                          f"当前并发: {current_workers+1}/{self.max_workers})")
                    return
            
            # 检查超时
            if self.timeout is not None:
                elapsed = time.time() - start_time
                if elapsed >= self.timeout:
                    raise TimeoutError(
                        f"获取信号量超时 ({self.timeout}s), "
                        f"当前并发: {current_workers}/{self.max_workers}"
                    )
            
            # 等待一段时间后重试
            # 使用短暂的随机延迟避免惊群效应
            import random
            wait_time = 0.1 + random.random() * 0.4  # 0.1-0.5秒
            time.sleep(wait_time)
    
    def release(self):
        """释放信号量"""
        if self.my_lock_file and os.path.exists(self.my_lock_file):
            try:
                if self.my_lock_fd is not None:
                    os.close(self.my_lock_fd)
                    self.my_lock_fd = None
                os.unlink(self.my_lock_file)
                print(f"[Semaphore] 释放信号量")
            except Exception as e:
                print(f"[Semaphore] 警告: 释放锁文件失败: {e}")
            finally:
                self.my_lock_file = None
    
    def __enter__(self):
        """支持 with 语句"""
        self.acquire()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """支持 with 语句"""
        self.release()
        return False
    
    def __del__(self):
        """析构函数，确保锁被释放"""
        if self.my_lock_file:
            self.release()
    
    @staticmethod
    def cleanup_all(lock_dir, hostname=None):
        """
        清理指定节点的所有锁文件（用于维护）
        
        参数:
        ------
        lock_dir : str
            锁文件目录
        hostname : str, optional
            主机名，None 表示当前主机
        """
        if hostname is None:
            hostname = socket.gethostname()
        
        semaphore_dir = os.path.join(lock_dir, f"semaphore_{hostname}")
        if os.path.exists(semaphore_dir):
            import shutil
            shutil.rmtree(semaphore_dir)
            print(f"[Semaphore] 已清理节点 {hostname} 的所有锁")


# ============================================
# SimpleSemaphore - 手动指定并发数
# ============================================

class SimpleSemaphore:
    """
    简化版信号量 - 手动指定最大并发数
    
    与 NodeSemaphore 的区别：
    - NodeSemaphore: 自动计算并发数 = CPU核心数 / ANTs线程数（适合ANTs配准）
    - SimpleSemaphore: 手动指定并发数（适合任意并行任务）
    
    参数:
    -------
    lock_dir : str
        锁文件存储目录（建议使用共享文件系统如 /tmp 或 /dev/shm）
    max_workers : int
        最大并发数（必须指定）
    name : str, optional
        信号量名称（用于区分不同类型的任务），默认为 "simple"
    timeout : float, optional
        获取信号量的超时时间（秒），None 表示无限等待
    stale_timeout : int, optional
        锁文件过期时间（秒），超过此时间的锁视为僵尸锁并清理（默认3600秒）
    
    使用示例:
    ---------
    >>> from node_semaphore import SimpleSemaphore
    >>> 
    >>> # 限制同时运行最多4个任务
    >>> sem = SimpleSemaphore(lock_dir="/tmp/my_locks", max_workers=4)
    >>> 
    >>> # 方式1: 使用 with 语句（推荐）
    >>> with sem:
    >>>     # 在此代码块内执行任务
    >>>     process_data()
    >>> 
    >>> # 方式2: 手动管理
    >>> sem.acquire()
    >>> try:
    >>>     process_data()
    >>> finally:
    >>>     sem.release()
    
    多种任务类型示例:
    ---------
    >>> # 不同类型的任务可以使用不同的信号量
    >>> io_sem = SimpleSemaphore("/tmp/locks", max_workers=10, name="io_task")
    >>> cpu_sem = SimpleSemaphore("/tmp/locks", max_workers=4, name="cpu_task")
    >>> 
    >>> with io_sem:
    >>>     # IO密集型任务，允许更高并发
    >>>     download_files()
    >>> 
    >>> with cpu_sem:
    >>>     # CPU密集型任务，限制并发数
    >>>     compute_heavy()
    """
    
    def __init__(self, lock_dir, max_workers, name="simple", 
                 timeout=None, stale_timeout=3600):
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        
        self.lock_dir = lock_dir
        self.max_workers = max_workers
        self.name = name
        self.timeout = timeout
        self.stale_timeout = stale_timeout
        
        # 获取节点唯一标识（主机名）
        self.hostname = socket.gethostname()
        
        # 信号量文件路径（包含任务名称以区分不同类型）
        self.semaphore_dir = os.path.join(
            lock_dir, 
            f"semaphore_{self.hostname}_{self.name}"
        )
        os.makedirs(self.semaphore_dir, exist_ok=True)
        
        # 当前进程的锁文件（用于释放）
        self.my_lock_file = None
        self.my_lock_fd = None
        
    def _get_active_locks(self):
        """获取当前活跃的锁文件列表，自动清理过期锁"""
        active_locks = []
        current_time = time.time()
        
        if not os.path.exists(self.semaphore_dir):
            return active_locks
            
        for fname in os.listdir(self.semaphore_dir):
            if not fname.endswith('.lock'):
                continue
                
            lock_path = os.path.join(self.semaphore_dir, fname)
            try:
                # 检查锁文件修改时间
                mtime = os.path.getmtime(lock_path)
                age = current_time - mtime
                
                # 如果锁文件太旧，尝试清理
                if age > self.stale_timeout:
                    # 读取锁文件内容，检查进程是否还存在
                    try:
                        with open(lock_path, 'r') as f:
                            pid = int(f.read().strip())
                        
                        # 检查进程是否存在
                        if not psutil.pid_exists(pid):
                            # 僵尸锁，删除
                            os.unlink(lock_path)
                            continue
                    except:
                        # 无法读取或解析，视为僵尸锁
                        try:
                            os.unlink(lock_path)
                        except:
                            pass
                        continue
                
                active_locks.append(lock_path)
            except OSError:
                # 文件可能已被删除
                continue
                
        return active_locks
    
    def _create_lock_file(self):
        """
        原子创建锁文件
        
        返回:
        ------
        success : bool
            是否成功创建（True = 获取信号量成功）
        """
        # 生成唯一的锁文件名
        pid = os.getpid()
        lock_filename = f"worker_{pid}_{int(time.time()*1000000)}.lock"
        lock_path = os.path.join(self.semaphore_dir, lock_filename)
        
        try:
            # 原子创建文件（O_CREAT | O_EXCL）
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
            
            # 写入进程ID（用于僵尸锁检测）
            os.write(fd, str(pid).encode())
            os.fsync(fd)  # 强制写入磁盘
            
            self.my_lock_file = lock_path
            self.my_lock_fd = fd
            return True
            
        except OSError as e:
            if e.errno == errno.EEXIST:
                # 文件已存在（不应该发生，因为有时间戳）
                return False
            raise
    
    def acquire(self):
        """
        获取信号量（阻塞直到成功或超时）
        
        抛出:
        ------
        TimeoutError : 如果设置了 timeout 且超时
        """
        start_time = time.time()
        attempt = 0
        
        while True:
            attempt += 1
            
            # 检查当前活跃锁数量
            active_locks = self._get_active_locks()
            current_workers = len(active_locks)
            
            # 如果有空位，尝试获取
            if current_workers < self.max_workers:
                if self._create_lock_file():
                    # 成功获取
                    elapsed = time.time() - start_time
                    print(f"[SimpleSemaphore:{self.name}] 获取信号量成功 "
                          f"(尝试{attempt}次, 耗时{elapsed:.2f}s, "
                          f"当前并发: {current_workers+1}/{self.max_workers})")
                    return
            
            # 检查超时
            if self.timeout is not None:
                elapsed = time.time() - start_time
                if elapsed >= self.timeout:
                    raise TimeoutError(
                        f"获取信号量超时 ({self.timeout}s), "
                        f"当前并发: {current_workers}/{self.max_workers}"
                    )
            
            # 等待一段时间后重试
            # 使用短暂的随机延迟避免惊群效应
            import random
            wait_time = 0.1 + random.random() * 0.4  # 0.1-0.5秒
            time.sleep(wait_time)
    
    def release(self):
        """释放信号量"""
        if self.my_lock_file and os.path.exists(self.my_lock_file):
            try:
                if self.my_lock_fd is not None:
                    os.close(self.my_lock_fd)
                    self.my_lock_fd = None
                os.unlink(self.my_lock_file)
                print(f"[SimpleSemaphore:{self.name}] 释放信号量")
            except Exception as e:
                print(f"[SimpleSemaphore:{self.name}] 警告: 释放锁文件失败: {e}")
            finally:
                self.my_lock_file = None
    
    def __enter__(self):
        """支持 with 语句"""
        self.acquire()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """支持 with 语句"""
        self.release()
        return False
    
    def __del__(self):
        """析构函数，确保锁被释放"""
        if self.my_lock_file:
            self.release()
    
    def get_status(self):
        """
        获取当前信号量状态
        
        返回:
        ------
        dict : 包含状态信息的字典
        """
        active_locks = self._get_active_locks()
        return {
            'name': self.name,
            'hostname': self.hostname,
            'max_workers': self.max_workers,
            'current_workers': len(active_locks),
            'available_slots': self.max_workers - len(active_locks),
            'active_locks': [os.path.basename(lock) for lock in active_locks]
        }
    
    @staticmethod
    def cleanup_all(lock_dir, hostname=None, name=None):
        """
        清理指定节点和任务类型的所有锁文件（用于维护）
        
        参数:
        ------
        lock_dir : str
            锁文件目录
        hostname : str, optional
            主机名，None 表示当前主机
        name : str, optional
            任务名称，None 表示清理所有类型
        """
        if hostname is None:
            hostname = socket.gethostname()
        
        if name is not None:
            # 清理特定类型
            semaphore_dir = os.path.join(lock_dir, f"semaphore_{hostname}_{name}")
            if os.path.exists(semaphore_dir):
                import shutil
                shutil.rmtree(semaphore_dir)
                print(f"[SimpleSemaphore] 已清理节点 {hostname} 的 '{name}' 类型锁")
        else:
            # 清理所有SimpleSemaphore类型的锁
            import glob
            import shutil
            pattern = os.path.join(lock_dir, f"semaphore_{hostname}_*")
            for dir_path in glob.glob(pattern):
                if os.path.isdir(dir_path):
                    shutil.rmtree(dir_path)
                    print(f"[SimpleSemaphore] 已清理: {os.path.basename(dir_path)}")


# ============================================
# 便捷函数
# ============================================

@contextmanager
def node_registration_limit(lock_dir, ants_threads=16, max_workers=None, timeout=None):
    """
    便捷的上下文管理器，用于限制节点配准并发
    
    使用示例:
    ---------
    >>> from node_semaphore import node_registration_limit
    >>> 
    >>> with node_registration_limit("/tmp/ants_locks", ants_threads=16):
    >>>     tx = ants.registration(fixed, moving, ...)
    """
    sem = NodeSemaphore(
        lock_dir=lock_dir,
        max_workers=max_workers,
        ants_threads=ants_threads,
        timeout=timeout
    )
    try:
        sem.acquire()
        yield sem
    finally:
        sem.release()


@contextmanager
def parallel_limit(lock_dir, max_workers, name="task", timeout=None):
    """
    便捷的上下文管理器，用于限制并发任务数量
    
    使用示例:
    ---------
    >>> from node_semaphore import parallel_limit
    >>> 
    >>> # 限制最多同时运行4个任务
    >>> with parallel_limit("/tmp/locks", max_workers=4, name="my_task"):
    >>>     process_data()
    """
    sem = SimpleSemaphore(
        lock_dir=lock_dir,
        max_workers=max_workers,
        name=name,
        timeout=timeout
    )
    try:
        sem.acquire()
        yield sem
    finally:
        sem.release()


# ============================================
# 命令行工具（用于调试/维护）
# ============================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="节点信号量工具")
    
    # 通用参数
    parser.add_argument('--lock-dir', default='/tmp/ants_locks',
                       help='锁文件目录')
    parser.add_argument('--type', choices=['node', 'simple'], default='node',
                       help='信号量类型: node=NodeSemaphore, simple=SimpleSemaphore')
    
    # 操作参数
    parser.add_argument('--cleanup', action='store_true', 
                       help='清理当前节点的所有锁')
    parser.add_argument('--status', action='store_true',
                       help='查看当前节点的信号量状态')
    parser.add_argument('--test', action='store_true',
                       help='测试信号量功能')
    
    # NodeSemaphore 特定参数
    parser.add_argument('--ants-threads', type=int, default=16,
                       help='ANTs线程数 (仅用于 NodeSemaphore)')
    
    # SimpleSemaphore 特定参数
    parser.add_argument('--max-workers', type=int, default=4,
                       help='最大并发数 (仅用于 SimpleSemaphore)')
    parser.add_argument('--name', type=str, default='simple',
                       help='任务名称 (仅用于 SimpleSemaphore)')
    
    args = parser.parse_args()
    
    if args.cleanup:
        if args.type == 'node':
            NodeSemaphore.cleanup_all(args.lock_dir)
        else:
            SimpleSemaphore.cleanup_all(args.lock_dir, name=args.name)
    
    elif args.status:
        if args.type == 'node':
            sem = NodeSemaphore(args.lock_dir, ants_threads=args.ants_threads)
            active = sem._get_active_locks()
            print("=" * 50)
            print("NodeSemaphore 状态")
            print("=" * 50)
            print(f"节点: {sem.hostname}")
            print(f"CPU核心数: {psutil.cpu_count(logical=True)}")
            print(f"ANTs线程数: {sem.ants_threads}")
            print(f"最大并发数: {sem.max_workers}")
            print(f"当前活跃任务: {len(active)}")
            for lock in active:
                print(f"  - {os.path.basename(lock)}")
            print("=" * 50)
        else:
            sem = SimpleSemaphore(args.lock_dir, max_workers=args.max_workers, name=args.name)
            status = sem.get_status()
            print("=" * 50)
            print("SimpleSemaphore 状态")
            print("=" * 50)
            print(f"节点: {status['hostname']}")
            print(f"任务名称: {status['name']}")
            print(f"最大并发数: {status['max_workers']}")
            print(f"当前活跃任务: {status['current_workers']}")
            print(f"可用槽位: {status['available_slots']}")
            for lock in status['active_locks']:
                print(f"  - {lock}")
            print("=" * 50)
    
    elif args.test:
        if args.type == 'node':
            print("测试 NodeSemaphore 信号量...")
            sem = NodeSemaphore(args.lock_dir, ants_threads=args.ants_threads)
            print(f"ANTs线程数: {sem.ants_threads}")
            print(f"最大并发数: {sem.max_workers}")
            with sem:
                print("成功获取信号量，模拟配准任务（睡眠5秒）...")
                time.sleep(5)
            print("测试完成")
        else:
            print("测试 SimpleSemaphore 信号量...")
            sem = SimpleSemaphore(args.lock_dir, max_workers=args.max_workers, name=args.name)
            print(f"任务名称: {sem.name}")
            print(f"最大并发数: {sem.max_workers}")
            with sem:
                print("成功获取信号量，模拟任务（睡眠5秒）...")
                time.sleep(5)
            print("测试完成")
    
    else:
        parser.print_help()
        print("\n使用示例:")
        print("  # 查看 NodeSemaphore 状态")
        print("  python node_semaphore.py --type node --status")
        print("\n  # 查看 SimpleSemaphore 状态")
        print("  python node_semaphore.py --type simple --status --max-workers 4 --name my_task")
        print("\n  # 测试 SimpleSemaphore")
        print("  python node_semaphore.py --type simple --test --max-workers 4")
        print("\n  # 清理锁文件")
        print("  python node_semaphore.py --type simple --cleanup --name my_task")

