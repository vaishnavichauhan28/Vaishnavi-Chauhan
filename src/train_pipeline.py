"""MedMesh NoduleMNIST3D ML pipeline exported from the project notebook.
Run from the repository root: python src/train_pipeline.py
"""


# --- Notebook code cell 2 ---
# Install dependencies first: pip install -r requirements.txt

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import joblib

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Scikit-Learn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score
)

# MedMNIST
import medmnist
from medmnist import NoduleMNIST3D

# Configure aesthetic plots
sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11

# Set seeds for reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

print(f"PyTorch Version: {torch.__version__}")
print(f"MedMNIST Version: {medmnist.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Active Device: {device}")


# --- Notebook code cell 4 ---
print("Downloading and loading NoduleMNIST3D splits...")

train_dataset = NoduleMNIST3D(split='train', download=True)
val_dataset = NoduleMNIST3D(split='val', download=True)
test_dataset = NoduleMNIST3D(split='test', download=True)

# Extract 3D volumes (NumPy arrays)
X_train_raw = train_dataset.imgs.astype(np.float32) # Shape: (N, 28, 28, 28)
y_train = train_dataset.labels.squeeze()

X_val_raw = val_dataset.imgs.astype(np.float32)
y_val = val_dataset.labels.squeeze()

X_test_raw = test_dataset.imgs.astype(np.float32)
y_test = test_dataset.labels.squeeze()

print(f"Train samples: {X_train_raw.shape[0]} | Voxel dimensions: {X_train_raw.shape[1:]}")
print(f"Validation samples: {X_val_raw.shape[0]}")
print(f"Test samples: {X_test_raw.shape[0]}")

# Class distributions
print("\nClass Distribution:")
for name, y in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
    b_count = int(np.sum(y == 0))
    m_count = int(np.sum(y == 1))
    print(f"  {name:5s} -> Benign (0): {b_count:4d} ({b_count/len(y)*100:.1f}%) | Malignant (1): {m_count:4d} ({m_count/len(y)*100:.1f}%)")


# --- Notebook code cell 6 ---
def plot_sample_nodules(samples_indices, labels):
    fig, axes = plt.subplots(len(samples_indices), 3, figsize=(11, 3.5 * len(samples_indices)))
    if len(samples_indices) == 1:
        axes = np.expand_dims(axes, 0)
        
    for i, idx in enumerate(samples_indices):
        vol = X_train_raw[idx]
        lbl = "Malignant (Class 1)" if labels[idx] == 1 else "Benign (Class 0)"
        center = 14
        
        # Axial (XY)
        axes[i, 0].imshow(vol[:, :, center], cmap='gray')
        axes[i, 0].set_title(f"Sample #{idx} - Axial (Z={center})\n{lbl}")
        axes[i, 0].axis('off')
        
        # Coronal (XZ)
        axes[i, 1].imshow(vol[:, center, :], cmap='gray')
        axes[i, 1].set_title(f"Coronal (Y={center})")
        axes[i, 1].axis('off')
        
        # Sagittal (YZ)
        axes[i, 2].imshow(vol[center, :, :], cmap='gray')
        axes[i, 2].set_title(f"Sagittal (X={center})")
        axes[i, 2].axis('off')
        
    plt.tight_layout()
    plt.show()

# Visualize 1 benign and 1 malignant sample
sample_benign = int(np.where(y_train == 0)[0][0])
sample_malignant = int(np.where(y_train == 1)[0][0])
plot_sample_nodules([sample_benign, sample_malignant], y_train)


# --- Notebook code cell 8 ---
FEATURE_NAMES = [
    "mean_intensity",
    "std_intensity",
    "skewness",
    "kurtosis",
    "energy",
    "entropy",
    "volume_mm3",
    "max_hu",
    "min_hu",
    "sphericity",
    "compactness",
    "elongation"
]

def extract_nodule_features(volume_3d):
    """
    Extracts the 12 intensity & shape features from a 28x28x28 numpy array.
    """
    flat = volume_3d.flatten().astype(np.float64)
    
    # 1. Mean Intensity
    mean_val = float(np.mean(flat))
    
    # 2. Standard Deviation
    std_val = float(np.std(flat))
    if std_val < 1e-6:
        std_val = 1e-6
        
    # 3. Skewness
    skew_val = float(stats.skew(flat))
    if np.isnan(skew_val):
        skew_val = 0.0
        
    # 4. Kurtosis
    kurt_val = float(stats.kurtosis(flat))
    if np.isnan(kurt_val):
        kurt_val = 0.0
        
    # 5. Energy
    energy_val = float(np.sum(flat ** 2) / (len(flat) + 1e-6))
    
    # 6. Shannon Entropy
    hist, _ = np.histogram(flat, bins=32, density=True)
    hist = hist[hist > 0]
    entropy_val = float(-np.sum(hist * np.log2(hist + 1e-9)))
    
    # 7. Volume (Active voxel count above background threshold)
    threshold = np.mean(flat) + 0.15 * std_val
    active_mask = volume_3d > threshold
    active_count = int(np.sum(active_mask))
    volume_mm3 = float(active_count * 1.0) # 1mm isotropic resolution
    if volume_mm3 < 10:
        volume_mm3 = 10.0
        
    # 8. Maximum Intensity
    max_val = float(np.max(flat))
    
    # 9. Minimum Intensity
    min_val = float(np.min(flat))
    
    # 10. Sphericity Index
    radius = (3.0 * volume_mm3 / (4.0 * math.pi)) ** (1.0 / 3.0)
    sphere_surface = 4.0 * math.pi * (radius ** 2)
    approx_surface = sphere_surface * (1.15 + 0.2 * abs(skew_val))
    sphericity_val = float(min(1.0, sphere_surface / (approx_surface + 1e-6)))
    
    # 11. Compactness
    compactness_val = float((volume_mm3 ** (2.0 / 3.0)) / (approx_surface + 1e-6))
    
    # 12. Spatial Elongation
    if active_count > 15:
        coords = np.argwhere(active_mask)
        cov = np.cov(coords, rowvar=False)
        eigenvals = np.linalg.eigvalsh(cov)
        eigenvals = np.sort(eigenvals)[::-1]
        elongation_val = float(math.sqrt(max(1e-4, eigenvals[0]) / max(1e-4, eigenvals[-1])))
    else:
        elongation_val = 1.35
        
    return [
        mean_val,
        std_val,
        skew_val,
        kurt_val,
        energy_val,
        entropy_val,
        volume_mm3,
        max_val,
        min_val,
        sphericity_val,
        compactness_val,
        elongation_val
    ]

print("Extracting features across all splits...")

def batch_extract(X_array):
    features = [extract_nodule_features(X_array[i]) for i in range(len(X_array))]
    return np.array(features, dtype=np.float32)

X_train_feats = batch_extract(X_train_raw)
X_val_feats = batch_extract(X_val_raw)
X_test_feats = batch_extract(X_test_raw)

df_train = pd.DataFrame(X_train_feats, columns=FEATURE_NAMES)
df_train['label'] = y_train

print(f"Extracted feature matrix: {X_train_feats.shape}")
df_train.head()


# --- Notebook code cell 10 ---
# Descriptive statistics by class
print("=== FEATURE MEANS BY CLASS ===")
summary = df_train.groupby('label').mean().T
summary.columns = ['Benign Mean', 'Malignant Mean']
summary['Difference (%)'] = ((summary['Malignant Mean'] - summary['Benign Mean']) / summary['Benign Mean']) * 100
print(summary.round(3))

# Correlation Heatmap
plt.figure(figsize=(10, 8))
corr = df_train[FEATURE_NAMES].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, square=True)
plt.title("Correlation Matrix of 12 Radiomic Features", fontsize=14, pad=12)
plt.show()

# Boxplots of top predictive features
top_features = ['mean_intensity', 'volume_mm3', 'sphericity', 'entropy']
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, feat in zip(axes, top_features):
    sns.boxplot(data=df_train, x='label', y=feat, ax=ax, palette=['#14b8a6', '#ef4444'])
    ax.set_xticklabels(['Benign (0)', 'Malignant (1)'])
    ax.set_title(feat.replace('_', ' ').title(), fontweight='bold')
plt.tight_layout()
plt.show()


# --- Notebook code cell 12 ---
# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_feats)
X_val_scaled = scaler.transform(X_val_feats)
X_test_scaled = scaler.transform(X_test_feats)

# Train Logistic Regression
lr_model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=SEED)
lr_model.fit(X_train_scaled, y_train)

# Predictions
y_val_pred_lr = lr_model.predict(X_val_scaled)
y_val_prob_lr = lr_model.predict_proba(X_val_scaled)[:, 1]

y_test_pred_lr = lr_model.predict(X_test_scaled)
y_test_prob_lr = lr_model.predict_proba(X_test_scaled)[:, 1]

print("=== LOGISTIC REGRESSION (TEST SET) ===")
print(classification_report(y_test, y_test_pred_lr, target_names=['Benign', 'Malignant']))
print(f"Test Accuracy: {accuracy_score(y_test, y_test_pred_lr):.4f}")
print(f"Test Macro F1: {f1_score(y_test, y_test_pred_lr, average='macro'):.4f}")
print(f"Test ROC-AUC : {roc_auc_score(y_test, y_test_prob_lr):.4f}")


# --- Notebook code cell 14 ---
rf_model = RandomForestClassifier(
    n_estimators=150,
    max_depth=8,
    min_samples_split=4,
    class_weight='balanced_subsample',
    oob_score=True,
    random_state=SEED,
    n_jobs=-1
)
rf_model.fit(X_train_feats, y_train)

# Predictions
y_val_pred_rf = rf_model.predict(X_val_feats)
y_val_prob_rf = rf_model.predict_proba(X_val_feats)[:, 1]

y_test_pred_rf = rf_model.predict(X_test_feats)
y_test_prob_rf = rf_model.predict_proba(X_test_feats)[:, 1]

print("=== RANDOM FOREST CLASSIFIER (TEST SET) ===")
print(classification_report(y_test, y_test_pred_rf, target_names=['Benign', 'Malignant']))
print(f"Test Accuracy: {accuracy_score(y_test, y_test_pred_rf):.4f}")
print(f"Test Macro F1: {f1_score(y_test, y_test_pred_rf, average='macro'):.4f}")
print(f"Test ROC-AUC : {roc_auc_score(y_test, y_test_prob_rf):.4f}")


# --- Notebook code cell 16 ---
class NoduleCNN3D(nn.Module):
    def __init__(self):
        super(NoduleCNN3D, self).__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d(2), # 14x14x14
            
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(2), # 7x7x7
            
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((2, 2, 2)) # 2x2x2
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(64 * 8, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )
        
    def forward(self, x):
        feat = self.features(x)
        feat = feat.view(feat.size(0), -1)
        return self.classifier(feat)

# Prepare PyTorch Tensors
X_train_t = torch.tensor(X_train_raw).unsqueeze(1) # (N, 1, 28, 28, 28)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_test_t = torch.tensor(X_test_raw).unsqueeze(1)
y_test_t = torch.tensor(y_test, dtype=torch.long)

train_loader = DataLoader(list(zip(X_train_t, y_train_t)), batch_size=32, shuffle=True)
test_loader = DataLoader(list(zip(X_test_t, y_test_t)), batch_size=32, shuffle=False)

cnn3d = NoduleCNN3D().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(cnn3d.parameters(), lr=1e-3, weight_decay=1e-4)

# Quick training loop (3 epochs demo)
print("Training 3D CNN baseline...")
cnn3d.train()
for epoch in range(3):
    total_loss = 0.0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        out = cnn3d(batch_x)
        loss = criterion(out, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/3 - Loss: {total_loss / len(train_loader):.4f}")

# Evaluation
cnn3d.eval()
cnn_probs = []
with torch.no_grad():
    for batch_x, _ in test_loader:
        out = cnn3d(batch_x.to(device))
        prob = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
        cnn_probs.extend(prob)

cnn_probs = np.array(cnn_probs)
cnn_preds = (cnn_probs >= 0.5).astype(int)
print(f"3D CNN Test Accuracy: {accuracy_score(y_test, cnn_preds):.4f}")
print(f"3D CNN Test ROC-AUC : {roc_auc_score(y_test, cnn_probs):.4f}")


# --- Notebook code cell 18 ---
comparison_data = [
    {
        "Model": "Logistic Regression (12 Features)",
        "Accuracy": accuracy_score(y_test, y_test_pred_lr),
        "Precision": precision_score(y_test, y_test_pred_lr),
        "Recall": recall_score(y_test, y_test_pred_lr),
        "Macro F1": f1_score(y_test, y_test_pred_lr, average='macro'),
        "ROC-AUC": roc_auc_score(y_test, y_test_prob_lr)
    },
    {
        "Model": "Random Forest (12 Features - MedMesh)",
        "Accuracy": accuracy_score(y_test, y_test_pred_rf),
        "Precision": precision_score(y_test, y_test_pred_rf),
        "Recall": recall_score(y_test, y_test_pred_rf),
        "Macro F1": f1_score(y_test, y_test_pred_rf, average='macro'),
        "ROC-AUC": roc_auc_score(y_test, y_test_prob_rf)
    },
    {
        "Model": "3D CNN (Volumetric)",
        "Accuracy": accuracy_score(y_test, cnn_preds),
        "Precision": precision_score(y_test, cnn_preds),
        "Recall": recall_score(y_test, cnn_preds),
        "Macro F1": f1_score(y_test, cnn_preds, average='macro'),
        "ROC-AUC": roc_auc_score(y_test, cnn_probs)
    }
]

df_comp = pd.DataFrame(comparison_data)
print(df_comp.to_markdown(index=False))


# --- Notebook code cell 20 ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Confusion Matrix (Random Forest)
cm = confusion_matrix(y_test, y_test_pred_rf)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0], cbar=False,
            xticklabels=['Benign', 'Malignant'], yticklabels=['Benign', 'Malignant'])
axes[0].set_title("Random Forest Confusion Matrix (Test Set)", fontweight='bold')
axes[0].set_xlabel("Predicted Diagnosis")
axes[0].set_ylabel("True Ground-Truth Diagnosis")

# ROC Curve Comparison
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_test_prob_rf)
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_test_prob_lr)
fpr_cnn, tpr_cnn, _ = roc_curve(y_test, cnn_probs)

axes[1].plot(fpr_rf, tpr_rf, color='#14b8a6', lw=2.5, label=f"Random Forest (AUC = {roc_auc_score(y_test, y_test_prob_rf):.3f})")
axes[1].plot(fpr_lr, tpr_lr, color='#3b82f6', lw=2, linestyle='--', label=f"Logistic Regression (AUC = {roc_auc_score(y_test, y_test_prob_lr):.3f})")
axes[1].plot(fpr_cnn, tpr_cnn, color='#8b5cf6', lw=2, linestyle=':', label=f"3D CNN (AUC = {roc_auc_score(y_test, cnn_probs):.3f})")
axes[1].plot([0, 1], [0, 1], color='#64748b', linestyle=':')
axes[1].set_title("ROC-AUC Comparison Curves", fontweight='bold')
axes[1].set_xlabel("False Positive Rate (1 - Specificity)")
axes[1].set_ylabel("True Positive Rate (Sensitivity)")
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.show()


# --- Notebook code cell 22 ---
# Feature Importance Bar Chart
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
sns.barplot(
    x=[importances[i] for i in indices],
    y=[FEATURE_NAMES[i] for i in indices],
    palette="viridis"
)
plt.title("Random Forest Gini Feature Importance (12 Radiomic Features)", fontsize=13, pad=12, fontweight='bold')
plt.xlabel("Relative Importance Weight")
plt.ylabel("Extracted Feature")
plt.tight_layout()
plt.show()

# Print ranked weights
print("Ranked Feature Importance:")
for rank, idx in enumerate(indices):
    print(f"  {rank+1:2d}. {FEATURE_NAMES[idx]:20s} -> {importances[idx]*100:.2f}%")


# --- Notebook code cell 24 ---
output_dir = "medmesh_exported_models"
os.makedirs(output_dir, exist_ok=True)

# Save Random Forest model & Scaler
rf_path = os.path.join(output_dir, "nodule_random_forest.joblib")
scaler_path = os.path.join(output_dir, "feature_scaler.joblib")

joblib.dump(rf_model, rf_path)
joblib.dump(scaler, scaler_path)

print(f"Saved Random Forest Model: {rf_path} ({os.path.getsize(rf_path) / 1024:.1f} KB)")
print(f"Saved Feature Scaler      : {scaler_path}")
print("\nMedMesh Integration Complete! Drop these artifacts into `backend/app/models/weights/` to load directly into the backend.")
