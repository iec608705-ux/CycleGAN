"""Utility functions for CycleGAN project"""

from __future__ import print_function
import torch
import numpy as np
from PIL import Image
from pathlib import Path
import torch.distributed as dist
import os


# ─────────────────────────────────────────────
# Convert tensor → image
# ─────────────────────────────────────────────
def tensor2im(input_image, imtype=np.uint8):
    """
    Converts a Tensor into a numpy image array.
    Assumes input tensor is in range [-1, 1]
    """

    if isinstance(input_image, torch.Tensor):
        image_tensor = input_image.detach()
        image_numpy = image_tensor.cpu().float().numpy()

        # Handle batch dimension
        if image_numpy.ndim == 4:
            image_numpy = image_numpy[0]

        # Handle grayscale → RGB
        if image_numpy.shape[0] == 1:
            image_numpy = np.tile(image_numpy, (3, 1, 1))

        # Convert from CHW → HWC and scale [-1,1] → [0,255]
        image_numpy = np.clip(image_numpy, -1, 1)
        image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0

    elif isinstance(input_image, np.ndarray):
        image_numpy = input_image

    else:
        return input_image

    return image_numpy.astype(imtype)


# ─────────────────────────────────────────────
# Diagnose gradients
# ─────────────────────────────────────────────
def diagnose_network(net, name="network"):
    """
    Print mean of average absolute gradients
    """
    mean = 0.0
    count = 0

    for param in net.parameters():
        if param.grad is not None:
            mean += torch.mean(torch.abs(param.grad))
            count += 1

    if count > 0:
        mean = mean / count

    print(f"{name} gradient mean: {mean}")


# ─────────────────────────────────────────────
# DDP Initialization
# ─────────────────────────────────────────────
def init_ddp():
    """
    Initialize distributed training if available
    """

    is_ddp = "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1

    if is_ddp:
        if not dist.is_initialized():
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            dist.init_process_group(backend=backend)

        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)

    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.set_device(0)

    print(f"Initialized with device: {device}")
    return device


# ─────────────────────────────────────────────
# Cleanup DDP
# ─────────────────────────────────────────────
def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


# ─────────────────────────────────────────────
# Save image
# ─────────────────────────────────────────────
def save_image(image_numpy, image_path, aspect_ratio=1.0):
    """
    Save numpy image to disk
    """

    # Ensure directory exists
    os.makedirs(os.path.dirname(image_path), exist_ok=True)

    image_pil = Image.fromarray(image_numpy)
    h, w, _ = image_numpy.shape

    if aspect_ratio > 1.0:
        image_pil = image_pil.resize((h, int(w * aspect_ratio)), Image.BICUBIC)
    elif aspect_ratio < 1.0:
        image_pil = image_pil.resize((int(h / aspect_ratio), w), Image.BICUBIC)

    image_pil.save(image_path)


# ─────────────────────────────────────────────
# Debug numpy
# ─────────────────────────────────────────────
def print_numpy(x, val=True, shp=False):
    """
    Print stats of numpy array
    """

    x = x.astype(np.float64)

    if shp:
        print("shape:", x.shape)

    if val:
        x = x.flatten()
        print(
            "mean = %.3f, min = %.3f, max = %.3f, median = %.3f, std = %.3f"
            % (np.mean(x), np.min(x), np.max(x), np.median(x), np.std(x))
        )


# ─────────────────────────────────────────────
# Directory helpers
# ─────────────────────────────────────────────
def mkdirs(paths):
    """
    Create multiple directories
    """
    if isinstance(paths, list):
        for path in paths:
            mkdir(path)
    else:
        mkdir(paths)


def mkdir(path):
    """
    Create single directory
    """
    Path(path).mkdir(parents=True, exist_ok=True)