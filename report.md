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


# Final Report
Activation  |  ReLU is the standard choice for the baseline CNN. Starting with the custom activations I had for the prior assignment, the Swish was updated to eps and tf.exp(self.log_beta) per homework criteria which would help with unit-test checks. HardSwish needed to be inside a keras layer so that it plugged cleanly into the new multi-layer models.
Layers  |  Similarly from module 7, ResidualConv was updated to be channel-preserving to have deeper feature refinements. SqueezeExcite2D was updated to reweigh the feature channels for the areas that have more facial movements.
Losses  |  LabelSmoothingCE would work well in handling the noise and maybe vague labels of the captured images of the FER-2013 dataset. With 7 classes changed to one-hot labels, this makes one label be equal to 1, then softened so that it would be less overconfident in predicting extremes. FocalLossMulticlass helps with increasing the weights of harder faces rather than the easy face expressions. In this way, the easy discernable faces will not drown out the rarer ones.
Hyperparameters  |  Originally, I had used 64, then opted on 128 to make the update frequency of each epoch to be 180 cycles for quicker runs understanding the tradeoffs that a model can reach higher accuracy with smaller batches. It is different though for the transfer learning CNN; with its size at 224x224x3, I had to keep the batch size low for it to not exceed Codespaces' RAM limits. I had changed it to a 32 batch size, but found 16 worked better to fit within limits.
Rationale  |  Part of the rationale included thinking about what would make the models run more efficiently, especially the transfer learning model. In this case, adding a feature extraction to precompute the images before training would help in its efficiency. This prevented running of the same weights or going through the same convolutional math at each epoch.

Having Copilot and AI allowed more flexibility and quicker understanding that cut down searching for materials, but needs to have more articulate prompting.

In comparison to module 7's assignment, module 8 had brought its own complexities that made it unmanageable to process. Namely, the route of using Codespaces brought new changes in the week's assignment about committing changes and setting up the inner files and folder structures. A practical recommendation if using Codespaces is to change the machine type from the default 2-core (8GB RAM) to 4-core (16 GB RAM) or whichever one is the higher choice to avoid the kernel from crashing as it done more than a couple of times. The machine type change worked to completed all of the processing also without warning signs, keeping in mind that there are only a certain amount of free provided core-hours per month.
