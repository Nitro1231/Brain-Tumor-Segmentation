#!/usr/bin/env python3
"""
gpu_load.py

Generate approximate n% utilization on a specific CUDA GPU using PyTorch.

Usage examples:
  nohup python gpu_load.py --gpu 0 --util 30 --duration 10800 > gpu_load.log 2>&1 &
  python gpu_load.py --gpu 0 --util 50 --duration 6000
  python gpu_load.py --gpu 1 --util 95 --duration 300 --period 0.2 --matrix-size 4096
"""

import argparse
import time
import torch


def parse_args():
    parser = argparse.ArgumentParser(description="GPU utilization load generator")
    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="CUDA device index to use (default: 0)",
    )
    parser.add_argument(
        "--util",
        type=float,
        required=True,
        help="Target GPU utilization percentage (0-100)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=60.0,
        help="Total duration to run in seconds (default: 60)",
    )
    parser.add_argument(
        "--period",
        type=float,
        default=0.5,
        help=(
            "Control loop period in seconds. Smaller = more responsive but more CPU "
            "overhead (default: 0.5)"
        ),
    )
    parser.add_argument(
        "--matrix-size",
        type=int,
        default=4096,
        help=(
            "Size N for NxN matmul used as workload. Larger means heavier load "
            "(default: 4096)"
        ),
    )

    return parser.parse_args()


def create_tensors(device, n):
    """
    Allocate large tensors on the GPU once, to avoid repeated allocations.
    """
    a = torch.randn((n, n), device=device, dtype=torch.float32)
    b = torch.randn((n, n), device=device, dtype=torch.float32)
    return a, b


def busy_for(device, a, b, busy_seconds):
    """
    Keep the GPU busy for at least busy_seconds (wall-clock) by doing
    matmul + synchronize in a loop.
    """
    start = time.time()
    while True:
        c = a @ b
        # Force the CPU to wait until the GPU finishes this kernel
        torch.cuda.synchronize(device)

        if time.time() - start >= busy_seconds:
            break


def run_load(gpu_idx, target_util, duration, period, matrix_size):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Check your CUDA/PyTorch installation.")

    if target_util < 0 or target_util > 100:
        raise ValueError("Target utilization (--util) must be between 0 and 100.")

    device = torch.device(f"cuda:{gpu_idx}")
    torch.cuda.set_device(device)

    print(f"Using device: {gpu_idx} ({torch.cuda.get_device_name(device)})")
    print(f"Target utilization: {target_util:.1f}%")
    print(f"Duration: {duration:.1f}s | Period: {period:.3f}s | Matrix size: {matrix_size}x{matrix_size}")

    # Pre-allocate workload tensors
    a, b = create_tensors(device, matrix_size)

    # Warm up GPU a bit so clocks ramp up
    print("Warming up GPU...")
    for _ in range(5):
        _ = a @ b
    torch.cuda.synchronize(device)
    print("Warmup complete. Starting load...\n")

    if target_util == 0:
        print("Requested 0%% utilization; idling for the duration.")
        time.sleep(duration)
        return

    end_time = time.time() + duration

    if target_util == 100:
        # Just run at full throttle until duration ends
        while time.time() < end_time:
            _ = a @ b
            torch.cuda.synchronize(device)
        print("Finished 100% load.")
        return

    # Duty cycle for intermediate utilizations
    duty_cycle = target_util / 100.0
    busy_time_per_period = period * duty_cycle

    while time.time() < end_time:
        cycle_start = time.time()

        # Busy phase
        busy_for(device, a, b, busy_time_per_period)

        # Idle phase (sleep for the remainder of the period, if any)
        elapsed = time.time() - cycle_start
        sleep_time = period - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    print("Finished duty-cycled load.")


if __name__ == "__main__":
    args = parse_args()
    run_load(
        gpu_idx=args.gpu,
        target_util=args.util,
        duration=args.duration,
        period=args.period,
        matrix_size=args.matrix_size,
    )
