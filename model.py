"""YOLOv8 classification model loading."""

import torch
from ultralytics import YOLO


def get_device():
    """Return GPU device 0 when CUDA is available, otherwise CPU."""
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()} | device: {device}")
    return device


def load_model(config):
    """Load the pretrained YOLOv8 classification model from config."""
    return YOLO(config["model"]["name"])


def load_best_model(weights_path):
    """Load the trained best.pt weights for evaluation/inference."""
    return YOLO(str(weights_path))
