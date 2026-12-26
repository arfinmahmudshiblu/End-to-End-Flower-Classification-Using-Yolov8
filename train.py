import argparse
import random
from pathlib import Path

import numpy as np
import torch

from dataset import load_config, prepare_dataset
from evaluate import run_evaluation
from model import get_best_weights_path, load_yolo_model, resolve_device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_training(config_path: str = "config.yaml", force_data: bool = False, run_eval: bool = False) -> None:
    cfg = load_config(config_path)
    seed = int(cfg["data"].get("seed", 42))
    set_seed(seed)

    # 1. Prepare dataset
    yolo_data_dir, class_names = prepare_dataset(cfg, force=force_data)
    print(f"[train] Classes ({len(class_names)}): {class_names}")

    # 2. Load YOLOv8 classification model
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    device = resolve_device(model_cfg.get("device", "auto"))
    model = load_yolo_model(model_cfg["weights"])

    print(f"[train] Starting training with {model_cfg['weights']} on device={device}...")
    project_dir = str(Path(train_cfg["project"]).resolve())
    model.train(
        data=str(yolo_data_dir.resolve()),
        epochs=int(train_cfg["epochs"]),
        imgsz=int(model_cfg["imgsz"]),
        batch=int(train_cfg["batch_size"]),
        patience=int(train_cfg.get("patience", 10)),
        lr0=float(train_cfg.get("lr0", 0.01)),
        workers=int(train_cfg.get("workers", 4)),
        device=device,
        project=project_dir,
        name=str(train_cfg["name"]),
        exist_ok=bool(train_cfg.get("exist_ok", True)),
        seed=seed,
        verbose=True,
    )

    trainer_best = getattr(getattr(model, "trainer", None), "best", None)
    best_weights = Path(trainer_best) if trainer_best else get_best_weights_path(cfg)
    print(f"\n[train] Training complete. Best weights saved to: {best_weights.resolve()}")

    if run_eval:
        run_evaluation(config_path=config_path, weights_path=str(best_weights))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv8 Flower Classification model.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--force-data", action="store_true", help="Re-extract and rebuild dataset")
    parser.add_argument("--eval", action="store_true", help="Run evaluation immediately after training")
    args = parser.parse_args()

    run_training(config_path=args.config, force_data=args.force_data, run_eval=args.eval)
