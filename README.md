# MedMesh — Lung CT Nodule Classification (CSET211)

A Statistical Machine Learning course project exploring binary classification of 3D lung nodule volumes using radiomic features and a 3D convolutional neural network.

## Methods in this repository

- Dataset: NoduleMNIST3D via the `medmnist` package (downloaded by the notebook when run)
- Radiomic feature pipeline: 12 intensity and shape descriptors
- Classical models: Logistic Regression and Random Forest
- Deep learning model: 3D CNN implemented with PyTorch
- Evaluation: classification report, accuracy, macro F1, ROC-AUC, confusion matrix, ROC curves, and feature importance
- Model export: Random Forest and feature scaler saved as Joblib artifacts

## Repository contents

```text
MedMesh_ML_Project/
├── notebooks/
│   └── MedMesh_NoduleMNIST3D_ML_Pipeline.ipynb
├── src/
│   └── train_pipeline.py
├── data/README.md
├── models/README.md
├── results/README.md
├── requirements.txt
└── .gitignore
```

## Run in Google Colab

1. Upload `notebooks/MedMesh_NoduleMNIST3D_ML_Pipeline.ipynb` to Google Colab, or open it from your public GitHub repository.
2. Set Runtime → Change runtime type → GPU (recommended for the 3D CNN; CPU is also supported but may be slower).
3. Run the notebook from the first cell in order.
4. The notebook downloads NoduleMNIST3D through MedMNIST and trains/evaluates the models.
5. Download the generated `medmesh_exported_models/` folder if you need the exported Random Forest and scaler.

## Run locally

Python 3.10–3.12 is recommended. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
# Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/train_pipeline.py
```

The script and notebook may download the dataset on first run. An internet connection is required for that initial download. GPU acceleration is optional.

## Important project notes

- The notebook's class names and clinical framing are for academic demonstration. This is **not a medical device** and must not be used to diagnose, screen, or guide treatment.
- Use the actual outputs from your own run in the report and presentation. Do not state metrics before running the pipeline.
- Review the feature engineering assumptions before interpreting radiomic features clinically. In particular, the current notebook uses a simplified voxel-volume assumption and an approximate shape/surface calculation; these are educational features, not validated clinical radiomics.
- The 3D CNN currently uses a short 3-epoch demonstration training loop. Results can vary and may not represent a tuned model.
- The dataset is downloaded by MedMNIST; see its official documentation and dataset citation for terms, provenance, and appropriate use.

## Reproducibility

The notebook sets NumPy and PyTorch random seeds to 42. Hardware, package versions, and training behavior can still affect results.

## Dataset and references

- MedMNIST: https://medmnist.com/
- MedMNIST repository and documentation: https://github.com/MedMNIST/MedMNIST
- NoduleMNIST3D is part of the MedMNIST collection. Cite the MedMNIST paper/documentation and the dataset source as required by your instructor.

## Academic project

Course: Statistical Machine Learning (CSET211)  
Project: MedMesh — Lung CT Nodule Classification  

Add your name, roll number, section, and instructor details here before submission.
