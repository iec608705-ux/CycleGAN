#!/usr/bin/env python3
"""
High-performance, multi-GPU training system for CycleGAN using decentralized,
asynchronous federated learning approach with Stochastic Weight Averaging (SWA).

This script implements:
- 4 independent workers (batch_size=1 each) on separate GPUs
- Central CPU aggregator performing periodic SWA every 100 iterations
- FP16 weight transfers for minimized PCIe communication
- TTUR (Two-Time Scale Update Rule) for adversarial stability
- Automatic Mixed Precision (AMP) for Tensor Core utilization
- Shared memory inter-process communication
- Telemetry for compute-to-communication ratio profiling
"""

import os
import sys
import time
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from collections import OrderedDict
import csv
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from options.train_options import TrainOptions
from models.cycle_gan_model import CycleGANModel
from data import create_dataset


def average_weights(weights_list):
    """
    Average weights from multiple workers.
    
    Args:
        weights_list: List of weight dictionaries from workers
        
    Returns:
        Averaged weight dictionary
    """
    if not weights_list:
        return None
    
    # Initialize averaged weights with first worker's weights
    avg_weights = {}
    num_workers = len(weights_list)
    
    # Get network names from first worker
    network_names = list(weights_list[0].keys())
    
    for net_name in network_names:
        avg_weights[net_name] = {}
        # Get keys from first worker's state dict
        param_keys = list(weights_list[0][net_name].keys())
        
        for key in param_keys:
            # Stack all tensors for this key and average
            stacked = torch.stack([
                w[net_name][key].float() for w in weights_list
            ])
            # Average and convert back to FP16
            avg_weights[net_name][key] = torch.mean(stacked, dim=0).half()
    
    return avg_weights


def worker_process(rank, world_size, weight_queue, sync_counter, stop_flag, log_queue, opt):
    """
    Worker process that trains on a single GPU with batch_size=1.
    
    Args:
        rank: GPU ID (0-3)
        world_size: Total number of workers (4)
        weight_queue: Queue for sending/receiving weights from aggregator
        sync_counter: Shared counter for synchronization tracking
        stop_flag: Flag to signal stopping
        log_queue: Queue for logging metrics
        opt: Training options
    """
    # Pin worker to specific GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = str(rank)
    device = torch.device(f'cuda:0')
    
    print(f"[Worker {rank}] Starting on GPU {rank}")
    
    # Set options for this worker
    opt.gpu_ids = [0]  # After CUDA_VISIBLE_DEVICES, GPU appears as 0
    opt.device = device
    opt.batch_size = 1  # Strict batch size of 1 for texture fidelity
    opt.num_threads = 32  # Use 32 threads per worker for DataLoader (128 total across 4 workers)
    
    # Create dataset
    dataset = create_dataset(opt)
    dataset_size = len(dataset)
    print(f"[Worker {rank}] Created dataset with {dataset_size} images")
    
    dataloader = DataLoader(
        dataset,
        batch_size=opt.batch_size,
        shuffle=True,
        num_workers=opt.num_threads,
        drop_last=True
    )
    
    # Create model
    model = CycleGANModel(opt)
    model.setup(opt)
    
    # Apply TTUR: Set discriminator learning rate to 1/4 of generator's
    # Generator LR stays at 0.0002, Discriminator LR becomes 0.00005
    for param_group in model.optimizer_D.param_groups:
        param_group['lr'] = 0.00005
    
    print(f"[Worker {rank}] TTUR applied: D_LR=0.00005, G_LR={opt.lr}")
    
    # Enable AMP scaler
    scaler = torch.cuda.amp.GradScaler()
    
    # Training state
    total_iters = 0
    epoch = 0
    sync_wait_times = []
    images_processed = 0
    start_time = time.time()
    
    while not stop_flag.value:
        epoch += 1
        epoch_start = time.time()
        
        for i, data in enumerate(dataloader):
            if stop_flag.value:
                break
                
            total_iters += opt.batch_size
            images_processed += opt.batch_size
            
            # Standard training step with AMP
            model.set_input(data)
            
            with torch.cuda.amp.autocast():
                model.optimize_parameters()
            
            # Synchronization every 100 iterations
            if (i + 1) % 100 == 0:
                sync_start = time.time()
                
                # Get current weights (FP16 CPU tensors)
                current_weights = model.get_networks_weights()
                
                # Send weights to aggregator
                weight_queue.put((rank, current_weights))
                
                # Wait for averaged weights from aggregator
                try:
                    _, avg_weights = weight_queue.get(timeout=60)
                    
                    # Load averaged weights
                    model.set_networks_weights(avg_weights)
                    
                except Exception as e:
                    print(f"[Worker {rank}] Error during sync: {e}")
                
                sync_end = time.time()
                sync_latency = sync_end - sync_start
                sync_wait_times.append(sync_latency)
                
                # Calculate throughput
                elapsed = time.time() - start_time
                images_per_sec = images_processed / elapsed if elapsed > 0 else 0
                total_throughput = images_per_sec * world_size  # Total across all GPUs
                
                # Log metrics
                log_data = {
                    'worker': rank,
                    'iteration': i + 1,
                    'epoch': epoch,
                    'sync_latency_ms': sync_latency * 1000,
                    'images_per_sec_total': total_throughput,
                    'timestamp': datetime.now().isoformat()
                }
                log_queue.put(log_data)
                
                print(f"[Worker {rank}] Iteration {i+1}: Sync latency={sync_latency*1000:.2f}ms, "
                      f"Total throughput={total_throughput:.2f} img/s")
        
        epoch_end = time.time()
        print(f"[Worker {rank}] Epoch {epoch} completed in {epoch_end - epoch_start:.2f}s")
        
        # Save checkpoint only from master worker (rank 0) every 30 epochs
        if rank == 0 and epoch % 30 == 0:
            print(f"[Worker {rank}] Saving checkpoint at epoch {epoch}")
            model.save_networks(str(epoch))
    
    print(f"[Worker {rank}] Finished training")


def aggregator_process(world_size, weight_queue, sync_counter, stop_flag, log_queue, opt):
    """
    CPU aggregator process that performs Stochastic Weight Averaging.
    
    Args:
        world_size: Total number of workers
        weight_queue: Queue for receiving/sending weights
        sync_counter: Shared counter for synchronization
        stop_flag: Flag to signal stopping
        log_queue: Queue for logging metrics
        opt: Training options
    """
    print("[Aggregator] Starting CPU aggregator")
    
    accumulated_weights = []
    iteration_count = 0
    
    while not stop_flag.value or not weight_queue.empty():
        try:
            # Collect weights from all workers
            worker_weights = []
            for _ in range(world_size):
                try:
                    rank, weights = weight_queue.get(timeout=5)
                    worker_weights.append((rank, weights))
                except:
                    if stop_flag.value:
                        break
                    continue
            
            if not worker_weights:
                continue
            
            iteration_count += 1
            
            # Sort by rank to ensure consistent ordering
            worker_weights.sort(key=lambda x: x[0])
            weights_only = [w[1] for w in worker_weights]
            
            # Perform SWA: Average all weights
            avg_start = time.time()
            averaged_weights = average_weights(weights_only)
            avg_time = time.time() - avg_start
            
            # Broadcast averaged weights back to all workers
            for rank, _ in worker_weights:
                weight_queue.put(('agg', averaged_weights))
            
            # Log aggregation metrics
            log_data = {
                'aggregator': True,
                'iteration': iteration_count,
                'avg_time_ms': avg_time * 1000,
                'num_workers': len(worker_weights),
                'timestamp': datetime.now().isoformat()
            }
            log_queue.put(log_data)
            
            print(f"[Aggregator] Iteration {iteration_count}: Averaged {len(worker_weights)} workers "
                  f"in {avg_time*1000:.2f}ms")
            
        except Exception as e:
            if not stop_flag.value:
                print(f"[Aggregator] Error: {e}")
    
    print("[Aggregator] Finished aggregation")


def setup_logging(log_dir):
    """Setup CSV logging for telemetry."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / 'training_metrics.csv'
    
    # Write header
    with open(log_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['type', 'worker', 'iteration', 'epoch', 'sync_latency_ms', 
                        'images_per_sec_total', 'avg_time_ms', 'num_workers', 'timestamp'])
    
    return log_file


def write_log(log_file, log_data):
    """Write a log entry to CSV."""
    with open(log_file, 'a', newline='') as f:
        writer = csv.writer(f)
        row = [
            log_data.get('type', 'worker' if 'worker' in log_data else 'aggregator'),
            log_data.get('worker', ''),
            log_data.get('iteration', ''),
            log_data.get('epoch', ''),
            log_data.get('sync_latency_ms', ''),
            log_data.get('images_per_sec_total', ''),
            log_data.get('avg_time_ms', ''),
            log_data.get('num_workers', ''),
            log_data.get('timestamp', '')
        ]
        writer.writerow(row)


def main():
    """Main function to spawn workers and aggregator."""
    # Parse options
    opt = TrainOptions().parse()
    
    # Set world size for 4 GPUs
    world_size = 4
    
    # Verify GPU availability
    if not torch.cuda.is_available():
        print("Error: CUDA is not available. This script requires 4 GPUs.")
        return
    
    num_gpus = torch.cuda.device_count()
    if num_gpus < world_size:
        print(f"Warning: Only {num_gpus} GPUs available, but {world_size} requested.")
        world_size = num_gpus
    
    print(f"Starting federated training with {world_size} GPUs")
    
    # Setup logging
    log_dir = Path(opt.checkpoints_dir) / opt.name / 'logs'
    log_file = setup_logging(log_dir)
    
    # Create shared resources
    mp.set_start_method('spawn', force=True)
    
    # Queue for weight exchange
    manager = mp.Manager()
    weight_queue = manager.Queue(maxsize=world_size * 2)  # Buffer to prevent blocking
    
    # Shared counter and stop flag
    sync_counter = mp.Value('i', 0)
    stop_flag = mp.Value('b', False)
    
    # Log queue
    log_queue = manager.Queue()
    
    # Start aggregator process
    aggregator = mp.Process(
        target=aggregator_process,
        args=(world_size, weight_queue, sync_counter, stop_flag, log_queue, opt)
    )
    aggregator.start()
    
    # Start worker processes
    workers = []
    for rank in range(world_size):
        p = mp.Process(
            target=worker_process,
            args=(rank, world_size, weight_queue, sync_counter, stop_flag, log_queue, opt)
        )
        p.start()
        workers.append(p)
    
    # Logger process to write logs
    def logger_thread():
        while True:
            try:
                log_data = log_queue.get(timeout=1)
                write_log(log_file, log_data)
            except:
                if stop_flag.value and log_queue.empty():
                    break
    
    import threading
    logger = threading.Thread(target=logger_thread, daemon=True)
    logger.start()
    
    # Wait for workers to finish (or implement early stopping logic)
    # For now, we'll run indefinitely until interrupted
    try:
        for p in workers:
            p.join()
    except KeyboardInterrupt:
        print("\nInterrupted by user, stopping...")
        stop_flag.value = True
    
    # Signal stop and wait for processes
    stop_flag.value = True
    
    for p in workers:
        p.join(timeout=10)
    
    aggregator.join(timeout=10)
    
    # Final save
    print("Training complete. Final metrics saved to:", log_file)
    
    # Print summary statistics
    print("\n=== Training Summary ===")
    print(f"Total GPUs used: {world_size}")
    print(f"Batch size per GPU: 1")
    print(f"Effective batch size: {world_size} (via SWA)")
    print(f"TTUR: D_LR=0.00005, G_LR=0.0002")
    print(f"Sync interval: Every 100 iterations")
    print(f"Checkpoint interval: Every 30 epochs (master only)")
    print(f"Log file: {log_file}")


if __name__ == '__main__':
    main()
