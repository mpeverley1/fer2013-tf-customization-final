# FER-2013 Facial Emotion Recognition Report

## 1. Dataset & Preprocessing
- **Dataset:** Kaggle FER-2013 (7 emotion classes: `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`).
- **Splits & Pipeline:** 80/20 stratified/seeded train/validation split (`seed=42`) plus held-out test set. Images normalized to `[0, 1]` and per-image standardized (`48x48x1`) for custom CNNs, or resized to `224x224x3` (`[0, 255]`) for Keras Applications backbones.

## 2. Architecture & Design Rationale
- **BaselineCNN:** `Conv2D -> BatchNorm -> ReLU -> GlobalAveragePooling2D -> Dense(7)` logits.
- **AugmentedCNN:** Identical backbone with train-only `RandomFlip`, `RandomRotation`, and `RandomZoom` to isolate data augmentation effects.
- **TransferLearning:** Pretrained ImageNet backbone (`MobileNetV2`) comparing frozen feature extraction (`lr=1e-3`) vs. fine-tuned upper layers (`lr=1e-5`).
- **CustomNet:** Replaces `ReLU` with `Swish` / custom-gradient `HardSwish`, adds channel-preserving `ResidualConv` + `SqueezeExcite2D` attention blocks, and optional `DepthwiseSeparableConv`.

## 3. Model Comparison Results

| Model | Parameters | Test Loss | Top-1 Acc | Top-5 Acc | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BaselineCNN | ... | ... | ... | ... | ... |
| AugmentedCNN | ... | ... | ... | ... | ... |
| TransferLearning (MobileNetV2) | ... | ... | ... | ... | ... |
| CustomNet | ... | ... | ... | ... | ... |

![Confusion Matrix](assets/confusion_matrix.png)

## 4. Controlled Ablation Studies
1. **Activation (`ReLU` vs. `Swish` vs. `HardSwish`):** ...
2. **Loss (`Cross-Entropy` vs. `Label Smoothing` vs. `Focal Loss`):** ...
3. **Layer (`With vs. Without ResidualConv + SE`):** ...

## 5. Key Takeaways & Error Analysis
- Summarize which model achieved the best **Macro F1**, how minority classes (such as `disgust`) responded to class-imbalance losses, and common confusion pairs (e.g., `fear` vs. `sad`).
