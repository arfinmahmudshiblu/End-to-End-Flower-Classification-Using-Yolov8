# End-to-End Flower Classification using YOLOv8

A complete end-to-end image classification project that classifies flower images as **daisy** or **dandelion** using the Ultralytics **YOLOv8 classification model (`yolov8n-cls`)**. The pipeline covers dataset preparation, exploratory data analysis (EDA), model training, evaluation with a confusion matrix and classification report, sample predictions, and model export to ONNX for deployment.

**Notebook:** `Flower_Classification.ipynb` (Google Colab, Tesla T4 GPU)

---

## Short Report

### 1. Topic Chosen and Why

I chose **flower image classification with YOLOv8**.

Image classification is one of the most practical applications of deep learning, and flowers are a good subject because different species can look visually similar, so the model has to learn real visual features (petal shape, colour, centre structure) instead of simple patterns. I used **YOLOv8's classification variant (`yolov8n-cls`)** because:

- It is a modern, pretrained model, so **transfer learning** gives strong accuracy even with a modest dataset.
- The Ultralytics framework handles training, validation, prediction and export in a clean, consistent API.
- The nano model (`yolov8n-cls`, about 1.44 million parameters) is small and fast, so it trains quickly on a free Colab T4 GPU and is easy to deploy.

This topic also let me practise a **complete end-to-end pipeline** — not only training a model, but preparing data, checking it with EDA, evaluating properly, and exporting the final model.

### 2. Dataset Description

The dataset was provided as `Flowers_Classification_dataset.zip`, containing flower images organised in class folders, already split into `train`, `val` and `test` sets.

- **Classes (2):** daisy, dandelion
- **Total images:** 6,921

| Class | Train | Validation | Test | Total |
| --- | --- | --- | --- | --- |
| Daisy | 2,645 | 163 | 77 | 2,885 |
| Dandelion | 3,730 | 201 | 105 | 4,036 |
| **Total** | **6,375** | **364** | **182** | **6,921** |

Notes on the dataset:

- The classes are **imbalanced**: dandelion has about 40% more images than daisy (4,036 vs 2,885), so per-class precision and recall were checked separately instead of relying on overall accuracy alone.
- The test set is small (182 images), so test metrics should be read as an estimate, not an exact measure.
- EDA (class distribution bar chart and sample images per class) was done before training to confirm the folders, counts and image quality.

### 3. How I Implemented It

The notebook is organised as a 9-step end-to-end pipeline:

1. **Environment setup** — checks for and installs the required packages (`ultralytics`, `scikit-learn`, `seaborn`, `pandas`, `matplotlib`, `pillow`), sets a fixed random seed (42) for reproducibility, and selects the GPU device automatically.
2. **Dataset extraction** — unzips `Flowers_Classification_dataset.zip` and detects the real dataset root, ignoring macOS `__MACOSX` folders and unwrapping a single top-level directory if present.
3. **Automatic dataset structuring** — builds the folder structure YOLOv8 classification expects (`dataset_yolo_cls/train|val|test/<class>/`). The code detects whether the data is already split or unsplit; if unsplit, it creates a stratified 70% train / 15% validation / 15% test split per class. In this run the dataset was already split, so the structure was normalised and copied.
4. **EDA** — plots the image count per class and split, and displays one sample training image per class with its size.
5. **Model training** — loads the pretrained `yolov8n-cls.pt` weights and fine-tunes them on the flower dataset.
6. **Training curves** — reads `results.csv` and plots training/validation loss and top-1/top-5 accuracy per epoch.
7. **Evaluation** — loads the best weights (`best.pt`), evaluates on the **test split**, and produces a per-class classification report and confusion matrix with scikit-learn.
8. **Sample predictions** — visualises random test predictions with true label, predicted label and confidence, and provides a `predict_flower()` helper for single-image inference with top-k probabilities.
9. **Model export** — exports the trained model to **ONNX** format (`best.onnx`, 5.5 MB) so it can be deployed outside PyTorch.

**Training configuration:**

| Setting | Value |
| --- | --- |
| Model | `yolov8n-cls.pt` (pretrained, \~1.44M parameters) |
| Epochs | 25 (early stopping patience 10) |
| Image size | 224 × 224 |
| Batch size | 32 |
| Seed | 42 |
| Hardware | Tesla T4 GPU (Google Colab) |
| Frameworks | Ultralytics YOLOv8, PyTorch, scikit-learn, pandas, seaborn, matplotlib |

### 4. Results

The best model was evaluated on the held-out **test split (182 images)**:

- **Top-1 accuracy: 0.9560 (95.6%)**
- **Top-5 accuracy: 1.0000** (expected with only 2 classes)

**Classification report (test split):**

| Class | Precision | Recall | F1-score | Support |
| --- | --- | --- | --- | --- |
| Daisy | 0.9600 | 0.9351 | 0.9474 | 77 |
| Dandelion | 0.9533 | 0.9714 | 0.9623 | 105 |
| **Accuracy** |  |  | **0.9560** | **182** |
| Macro average | 0.9566 | 0.9532 | 0.9548 | 182 |
| Weighted average | 0.9561 | 0.9560 | 0.9560 | 182 |

**Findings:**

- The model classified **174 of 182 test images correctly** (95.6% accuracy).
- Performance is balanced across both classes: F1-scores of 0.9474 (daisy) and 0.9623 (dandelion), so the class imbalance did not seriously hurt the minority class.
- Daisy recall (0.9351) is the weakest number: a few daisies were predicted as dandelions, which is understandable because the two flowers can look similar in colour and shape.
- Inference is fast: about **2.1 ms per image** on the T4 GPU, and the exported ONNX model is only 5.5 MB, so the model is practical for deployment.

### 5. Problems Faced and How I Solved Them

| Problem | Solution |
| --- | --- |
| **Unknown dataset structure** — the zip could contain split folders (`train/val/test`) or plain class folders, possibly wrapped in an extra top-level directory with `__MACOSX` junk folders. | Wrote automatic detection: unwrap a single top-level folder, ignore `__MACOSX`, detect pre-split vs unsplit data, and build a clean `dataset_yolo_cls` structure either way (with a stratified 70/15/15 split if unsplit). |
| **Missing library** — `ultralytics` was not installed in the Colab environment. | The setup cell checks which required packages are missing and installs only those, so the notebook runs from a fresh runtime without manual steps. |
| **Class imbalance** — dandelion images (4,036) outnumber daisy images (2,885), so overall accuracy alone could hide weak performance on daisies. | Checked per-class precision, recall and F1-score plus a confusion matrix on the test split, instead of trusting accuracy alone. |
| **Nested output folders** — Ultralytics saved results under a nested path (`runs/classify/runs/classify/flower_yolov8`), so the expected `results.csv` and `best.pt` paths did not exist. | Added fallback path handling that checks both the expected and nested locations before loading results and best weights. |
| **Harmless thread error during evaluation** — a `ConnectionResetError` appeared from PyTorch's pin-memory thread while evaluating. | Verified it did not affect the results: evaluation completed and printed the top-1/top-5 accuracy correctly, so it was treated as a non-fatal runtime warning. |
| **ONNX export dependencies** — the `onnx`, `onnxruntime` and `onnxslim` packages were missing at export time. | Ultralytics' auto-update installed them automatically, and the export then completed successfully (`best.onnx`, 5.5 MB). |
| **Reproducibility** — random shuffling and training could give different results each run. | Fixed the random seed (42) across Python, NumPy and PyTorch, and passed the same seed to the YOLOv8 trainer. |

---

## Overview

| Item | Detail |
| --- | --- |
| Task | Binary flower image classification (daisy vs dandelion) |
| Model | YOLOv8n-cls (Ultralytics, pretrained) |
| Dataset | `Flowers_Classification_dataset.zip` — 6,921 images, 2 classes |
| Test accuracy | **95.6%** (182 test images) |
| Hardware | Tesla T4 GPU (Google Colab) |
| Export | ONNX (`best.onnx`, 5.5 MB) |

## How to Run

1. Open `Flower_Classification.ipynb` in Google Colab and select a **T4 GPU** runtime.
2. Upload `Flowers_Classification_dataset.zip` to the Colab session (or mount Google Drive and adjust the path).
3. Run all cells in order: setup → dataset extraction → structuring → EDA → training → curves → evaluation → sample predictions → ONNX export.

```bash
pip install -r requirements.txt

# Option 1: Train + Evaluate together
python train.py --eval

# Option 2: Step by step
python dataset.py
python train.py
python evaluate.py

# Single image prediction
python evaluate.py --image path/to/flower.jpg
```

## Limitations

- Only 2 flower classes (daisy and dandelion); a real flower classifier would need many more species.
- The test set is small (182 images), so the 95.6% accuracy is an estimate with some uncertainty.
- The classes are imbalanced, and daisy recall (0.9351) shows some daisies are still confused with dandelions.

## Next Steps

- Add more flower classes and more test images for a more reliable evaluation
- Try larger models (`yolov8s-cls`, `yolov8m-cls`) and compare accuracy vs speed
- Use class weighting or balanced sampling to improve daisy recall
- Build a small demo app around the exported ONNX model

## Author

**Arfin Mahmud** — Aspiring Data Scientist, MSc in Statistics (University of Chittagong)
[LinkedIn](https://www.linkedin.com/in/arfin-mahmud-data/) · [GitHub](https://github.com/arfinmahmudshiblu) · [Kaggle](https://www.kaggle.com/arfin1403)