# Tomato Leaf Disease Classification

Comparison of handcrafted HOG features and ResNet18 transfer learning for tomato leaf disease classification.

## Overview

This project addresses the classification of tomato leaf diseases using two different Computer Vision approaches:

1. a **handcrafted feature pipeline** based on Histogram of Oriented Gradients (HOG) and a Linear Support Vector Machine;
2. a **deep learning pipeline** based on an ImageNet-pretrained ResNet18 with transfer learning and limited fine-tuning.

The objective is to compare manually designed gradient-based features with learned deep representations on the same classification task and under the same train/validation/test split.

Four classes from the PlantVillage dataset are considered:

- `Tomato_Bacterial_spot`
- `Tomato_Early_blight`
- `Tomato_Late_blight`
- `Tomato_healthy`

---

## Dataset Setup

The dataset used in this project is **PlantVillage**, manually downloaded as a ZIP archive from the following Kaggle mirror:

https://www.kaggle.com/datasets/arjuntejaswi/plant-village

The Kaggle API and `kagglehub` are not required.

After extracting the archive, only the four tomato leaf classes used in the project must be retained:

- `Tomato_Bacterial_spot`
- `Tomato_Early_blight`
- `Tomato_Late_blight`
- `Tomato_healthy`

They must be placed inside:

```text
data/raw/
```

The expected local dataset structure is:

```text
data/
├── raw/
│   ├── Tomato_Bacterial_spot/
│   ├── Tomato_Early_blight/
│   ├── Tomato_Late_blight/
│   └── Tomato_healthy/
│
└── metadata/
    ├── leaf-map.json
    └── split_manifest.csv
```

The original Kaggle image counts for the four selected classes are:

| Class | Images |
|---|---:|
| Tomato_Bacterial_spot | 2127 |
| Tomato_Early_blight | 1000 |
| Tomato_Late_blight | 1909 |
| Tomato_healthy | 1591 |
| **Total** | **6627** |

### Leaf metadata

PlantVillage contains multiple images that may originate from the same physical leaf. To avoid data leakage across train, validation, and test sets, the project uses the official PlantVillage `leaf-map.json` metadata.

The file must be downloaded manually from the official PlantVillage repository:

https://github.com/spMohanty/PlantVillage-Dataset

and placed at:

```text
data/metadata/leaf-map.json
```

The metadata coverage obtained for the selected Kaggle images is:

| Class | Mapped images |
|---|---:|
| Tomato_Bacterial_spot | 2127 / 2127 |
| Tomato_Early_blight | 999 / 1000 |
| Tomato_Late_blight | 920 / 1909 |
| Tomato_healthy | 999 / 1591 |

Overall, **5045 / 6627 images (76.1%)** could be reliably associated with official leaf metadata.

Images without a reliable leaf-group identifier are excluded from the experimental dataset.

The Kaggle filenames contain a UUID prefix followed by the original PlantVillage filename. The notebook normalizes this original filename and matches it against the official leaf map

### Dataset balancing

After metadata filtering, the dataset contained:

| Class | Images | Leaf groups |
|---|---:|---:|
| Tomato_Bacterial_spot | 2127 | 532 |
| Tomato_Early_blight | 999 | 250 |
| Tomato_Late_blight | 920 | 230 |
| Tomato_healthy | 999 | 250 |

Since `Tomato_Bacterial_spot` was strongly overrepresented, random under-sampling was applied only to this class.

Under-sampling is performed at the **leaf-group level**, rather than at the individual-image level. Therefore, all images belonging to the same physical leaf are either retained or removed together.

The procedure uses:

```text
RANDOM_STATE = 42
```

The resulting experimental dataset contains:

| Class | Images | Leaf groups |
|---|---:|---:|
| Tomato_Bacterial_spot | 999 | 250 |
| Tomato_Early_blight | 999 | 250 |
| Tomato_Late_blight | 920 | 230 |
| Tomato_healthy | 999 | 250 |
| **Total** | **3917** | **980** |

### Train / validation / test split

The experimental dataset is split using entire **leaf groups** as the splitting unit.

This prevents images originating from the same physical leaf from appearing in different subsets.

Leaf groups were split separately within each class to preserve approximately the same class distribution across training, validation, and test sets.

The target proportions are approximately:

- 70% training;
- 15% validation;
- 15% test.

The split also uses:

```text
RANDOM_STATE = 42
```

The final distribution is:

| Split | Images | Approx. percentage |
|---|---:|---:|
| Train | 2741 | 69.98% |
| Validation | 580 | 14.81% |
| Test | 596 | 15.22% |
| **Total** | **3917** | **100%** |

At leaf-group level, the proportions are approximately 70% / 15% / 15%.

The per-class distribution is:

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Tomato_Bacterial_spot | 699 | 148 | 152 |
| Tomato_Early_blight | 699 | 148 | 152 |
| Tomato_Late_blight | 644 | 136 | 140 |
| Tomato_healthy | 699 | 148 | 152 |

The following constraints are checked automatically:

- no image is left without a split assignment;
- no leaf group appears in more than one split;
- Train ∩ Validation = 0 leaf groups;
- Train ∩ Test = 0 leaf groups;
- Validation ∩ Test = 0 leaf groups;
- no duplicated filepath is present;
- no required metadata value is missing;
- every retained leaf group remains intact.

### Split manifest

The file:

```text
data/metadata/split_manifest.csv
```

must **not** be downloaded manually.

It is generated automatically by running:

```text
notebooks/01_data_exploration.ipynb
```

The manifest contains:

- `filepath`
- `class_name`
- `leaf_id`
- `leaf_group`
- `split`

It represents the **definitive experimental partition** of the project and acts as the single source of truth for all subsequent notebooks.

Both the HOG + SVM and ResNet18 pipelines use exactly the same train, validation, and test subsets.

### Reproducing the dataset preparation

To reproduce the dataset setup:

1. Download PlantVillage manually from the Kaggle mirror.
2. Extract only the four selected tomato class folders into `data/raw/`.
3. Download the official `leaf-map.json` file from the PlantVillage GitHub repository.
4. Place it in `data/metadata/`.
5. Run `notebooks/01_data_exploration.ipynb`.
6. Verify that `data/metadata/split_manifest.csv` is generated.
7. Use the generated manifest for all subsequent notebooks.

The `data/` directory is excluded from version control through `.gitignore`.

Therefore, the raw images, `leaf-map.json`, and generated `split_manifest.csv` are not included in the GitHub repository and must be prepared locally.

---

## Dataset Characteristics

The final experimental images are technically uniform:

- image size: `256 × 256`;
- color mode: `RGB`;
- image format: `JPEG`.

Visual inspection during the exploratory analysis shows recognizable disease-specific patterns, while backgrounds and acquisition conditions are highly uniform.

This facilitates classification on PlantVillage but also represents a potential limitation when generalizing to real-world images with different backgrounds, illumination conditions, orientations, and occlusions.

---

## Methodology

### Handcrafted Pipeline — HOG + Linear SVM

The handcrafted branch extracts **Histogram of Oriented Gradients (HOG)** descriptors from grayscale images.

Three predefined HOG configurations are compared. The comparison considers 128×128 images with 8×8 HOG cells, and 256×256 images with either 16×16 or 8×8 cells.

For each candidate, the HOG features are standardized using statistics learned exclusively from the training set, and a **Linear SVM** with the same hyperparameters is trained on the corresponding training features.

The three trained pipelines are evaluated on the validation set using **Macro-F1 as the primary selection metric**. The best-performing configuration achieves a validation Macro-F1 of **0.7010** and is then evaluated once on the held-out test set.

This approach provides a traditional Computer Vision baseline based on manually designed local gradient orientation and spatial information.

### Deep Learning Pipeline — ResNet18

The deep learning branch uses an **ImageNet-pretrained ResNet18** and follows a two-stage transfer learning strategy.

#### Phase 1 — Frozen Feature Extraction

The pretrained ResNet18 backbone is kept frozen while a new classification head is trained for the four tomato leaf classes.

The best Phase 1 checkpoint achieves a validation Macro-F1 of **0.9309**.

#### Phase 2 — Limited Fine-Tuning

Starting from the best Phase 1 checkpoint, only the final residual block (`layer4.1`) and the classification head are made trainable.

Fine-tuning is performed using a lower learning rate to adapt the highest-level pretrained representations while preserving the earlier, more general visual features.

The selected Phase 2 checkpoint achieves a validation Macro-F1 of **0.9688**.

---

## Final Results

Both final models are evaluated on the same previously untouched test set.

| Model | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 |
|---|---:|---:|---:|---:|
| HOG + Linear SVM | 0.7483 | 0.7417 | 0.7458 | 0.7411 |
| Fine-tuned ResNet18 | **0.9765** | **0.9777** | **0.9757** | **0.9763** |

The fine-tuned ResNet18 improves test Macro-F1 by **0.2352** compared with the handcrafted baseline.

### Per-Class F1-Score

| Class | HOG + Linear SVM | Fine-tuned ResNet18 |
|---|---:|---:|
| Bacterial Spot | 0.8294 | **0.9900** |
| Early Blight | 0.5898 | **0.9554** |
| Late Blight | 0.6591 | **0.9597** |
| Healthy | 0.8862 | **1.0000** |

The largest improvements occur for **Early Blight** and **Late Blight**, which represent the most difficult classes for the handcrafted representation.

The HOG + Linear SVM model produces **67 mutual misclassifications** between Early Blight and Late Blight:

- 33 Early Blight samples are classified as Late Blight;
- 34 Late Blight samples are classified as Early Blight.

The fine-tuned ResNet18 reduces these errors to **11**:

- 2 Early Blight samples are classified as Late Blight;
- 9 Late Blight samples are classified as Early Blight.

These results indicate that the learned deep representation captures discriminative visual information that is not sufficiently represented by the grayscale gradient-based HOG descriptor.

---

## Repository Structure

The expected project structure is:

```text
tomato-leaf-disease-classification/
├── data/                           # Local only, excluded by .gitignore
│   ├── raw/
│   │   ├── Tomato_Bacterial_spot/
│   │   ├── Tomato_Early_blight/
│   │   ├── Tomato_Late_blight/
│   │   └── Tomato_healthy/
│   └── metadata/
│       ├── leaf-map.json
│       └── split_manifest.csv
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_hog_svm.ipynb
│   ├── 03_cnn_transfer_learning.ipynb
│   └── 04_model_comparison.ipynb
│
├── report/
│   └── technical_report.pdf
│
├── requirements.txt
├── README.md
└── .gitignore
```

The notebooks follow the complete experimental workflow:

1. **`01_data_exploration.ipynb`**  
   Dataset inspection, metadata matching, filtering, balancing, leakage-safe splitting, exploratory data analysis, and manifest generation.

2. **`02_hog_svm.ipynb`**  
   Handcrafted HOG feature extraction, Linear SVM training, validation-based model selection, and final test evaluation.

3. **`03_cnn_transfer_learning.ipynb`**  
   ResNet18 transfer learning, frozen feature extraction, limited fine-tuning, and final test evaluation.

4. **`04_model_comparison.ipynb`**  
   Final comparison between the handcrafted and deep learning approaches using aggregate metrics, per-class performance, and error analysis.

---

## Installation

The project was developed using **Python 3.11**.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

The provided `requirements.txt` reproduces the development environment, including the PyTorch build with **CUDA 12.8** support used for CNN training.

The deep learning code automatically selects CUDA when a compatible GPU is available and falls back to CPU otherwise.

---

## Running the Project

After preparing the dataset and installing the dependencies, open the project in VS Code or another Jupyter-compatible environment.

Run the notebooks in numerical order:

```text
01_data_exploration.ipynb
        ↓
02_hog_svm.ipynb
        ↓
03_cnn_transfer_learning.ipynb
        ↓
04_model_comparison.ipynb
```

The first notebook generates the definitive split manifest.

The handcrafted and deep learning branches then reuse the same frozen experimental partition to guarantee a fair comparison.

---

## Reproducibility

A fixed random seed (`42`) is used throughout the project where applicable.

Particular attention is given to preventing data leakage:

- train, validation, and test splits are defined at the physical leaf-group level;
- images belonging to the same leaf are never distributed across different splits;
- under-sampling is performed using complete leaf groups;
- the same frozen split is used by both classification pipelines;
- model-selection decisions are based exclusively on validation performance;
- the test set is used only after the final model configurations have been selected.

The primary model-selection metric is **validation Macro-F1**, with Accuracy used as a secondary metric.

---

## Conclusion

The handcrafted HOG + Linear SVM pipeline provides a meaningful traditional Computer Vision baseline and demonstrates that manually designed gradient-based features contain useful discriminative information for tomato leaf classification.

However, its main limitation is the distinction between visually similar disease classes, particularly Early Blight and Late Blight.

Transfer learning with an ImageNet-pretrained ResNet18 produces substantially stronger results. Limited fine-tuning of the final residual block further adapts the learned representation to the target domain, resulting in a final test Macro-F1 of **0.9763**.

Overall, the comparison demonstrates the advantage of learned hierarchical deep features over the adopted handcrafted gradient-based representation for tomato leaf disease classification.