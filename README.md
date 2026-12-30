# Colorectal Histopathology Classification

Deep learning research project using ResNet-50 for colorectal histopathology image classification.

> Academic research only. Not intended for clinical diagnosis.

## Classes
- Normal
- Nonneoplastic
- Neoplastic
- Carcinoma

## Dataset
- Dataset: VIM-Polyp
- Total images: 1903
- Labelled images: 1899
- Missing labels: 4
- Unique patients: 198

## Patient-level split
| Split | Images | Patients |
|---|---:|---:|
| Train | 1176 | 118 |
| Validation | 349 | 41 |
| Test | 374 | 39 |

Patient-level splitting used StratifiedGroupKFold.

## Experiments
| Model | Validation Accuracy | Validation Macro F1 |
|---|---:|---:|
| Baseline ResNet-50 | 52.72% | 0.4328 |
| Lunit Baseline | 45.27% | 0.4332 |
| Layer 3/4 Fine-tuning | 61.03% | 0.5351 |
| 448px Fine-tuning | 62.75% | 0.5388 |
| Lunit Fine-tuning | 54.73% | 0.5116 |
| Regular Fine-tuning | 59.89% | 0.5265 |

## Final Test Results
- Selected model: 448px fine-tuned ResNet-50
- Accuracy: 63.90%
- Macro F1: 0.5900
- Test images: 374

## Interpretability
Grad-CAM was implemented using ResNet-50 layer4[-1].
Visualizations include original images, heatmaps, overlays, and correct and incorrect predictions.

## Environment
- Python 3.13.18
- PyTorch 2.14.1
- Torchvision 0.29.1
- NVIDIA Tesla T4 GPU
- CUDA 13.0

## Limitations
- Relatively small dataset.
- Only 15 carcinoma images in the test set.
- Performance varies across classes and magnifications.
- Independent external validation is required.

## Disclaimer

This project is for academic research and educational purposes only. It is not intended for clinical diagnosis, screening, or treatment decisions.
