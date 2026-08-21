# 🔬 Experiment Setup & Run Guide
## Paper: Explainable ML for Credit Card Fraud Detection

---

## 📁 Files You Need

| File | Description |
|------|-------------|
| `fraud_detection_experiment.py` | Main experiment script |
| `requirements.txt` | Python package dependencies |
| `creditcard.csv` | Dataset (Kaggle ULB) — place in same folder |

---

## 💻 Recommended Environment

- **Python**: 3.9, 3.10, or 3.11
- **IDE**: VS Code, PyCharm, or Jupyter (run as script)
- **RAM**: 8 GB minimum (16 GB recommended)
- **OS**: Windows / Linux / macOS

---

## ⚙️ Step-by-Step Setup

### Option A — VS Code / PyCharm (Recommended)

```bash
# 1. Create a virtual environment
python -m venv fraud_env

# 2. Activate it
# Windows:
fraud_env\Scripts\activate
# Mac/Linux:
source fraud_env/bin/activate

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Place creditcard.csv in the same folder as the .py file

# 5. Run the experiment
python fraud_detection_experiment.py
```

### Option B — Jupyter Notebook

```bash
pip install -r requirements.txt
pip install jupyter

# Start Jupyter
jupyter notebook

# Then copy-paste sections of fraud_detection_experiment.py
# into notebook cells and run cell by cell.
```

### Option C — Google Colab (No setup needed)

```python
# Cell 1: Upload files
from google.colab import files
files.upload()  # Upload creditcard.csv

# Cell 2: Install packages
!pip install shap lime imbalanced-learn xgboost lightgbm

# Cell 3: Run script
exec(open('fraud_detection_experiment.py').read())
```

---

## 📂 Dataset Path

In `fraud_detection_experiment.py`, line ~60:
```python
DATA_PATH = "creditcard.csv"   # ← Update this if CSV is in a different folder
```
Example for a subfolder:
```python
DATA_PATH = "data/creditcard.csv"
```

---

## ⏱️ Expected Runtime

| Step | Time (approx.) |
|------|---------------|
| Data loading & EDA | < 30 sec |
| SMOTE / SMOTE-ENN resampling | 1–3 min |
| Training all models (3 × 4 = 12) | 3–8 min |
| SHAP analysis | 3–6 min |
| LIME analysis (3 instances) | 1–3 min |
| **Total** | **~10–20 min** |

---

## 📊 Output Structure

All results are saved in the `results/` folder (auto-created):

```
results/
├── figures/
│   ├── fig1_eda_overview.png           ← Figure 1 (paper)
│   ├── fig2_roc_pr_curves.png          ← Figure 2
│   ├── fig3_confusion_matrices.png     ← Figure 3
│   └── fig9_shap_lime_agreement.png    ← Figure 9
├── tables/
│   ├── table2_performance_results.csv  ← Table 2 (paper)
│   ├── table3_shap_feature_importance.csv
│   ├── table4_lime_feature_importance.csv
│   ├── table5_shap_lime_agreement.csv
│   └── table6_cv_results.csv
├── shap/
│   ├── fig4_shap_summary.png
│   ├── fig5_shap_bar.png
│   ├── fig6_shap_local_fraud_1.png
│   ├── fig6_shap_local_fraud_2.png
│   ├── fig6_shap_local_fraud_3.png
│   └── fig7_shap_dependence.png
└── lime/
    ├── fig8_lime_local_fraud_1.png
    ├── fig8_lime_local_fraud_2.png
    ├── fig8_lime_local_fraud_3.png
    ├── lime_fraud_1.html               ← Interactive LIME report
    ├── lime_fraud_2.html
    └── lime_fraud_3.html
```

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: shap` | Run `pip install shap` |
| `ModuleNotFoundError: lime` | Run `pip install lime` |
| Memory error during SMOTE-ENN | Reduce dataset: `df = df.sample(50000)` before processing |
| SHAP `TypeError` with XGBoost | Upgrade: `pip install --upgrade shap xgboost` |
| LightGBM warning spam | Already suppressed with `verbosity=-1` |

---

## 📝 Notes for the Paper

- All random seeds are set to `42` for reproducibility.
- The test set is **never touched** during resampling (correct methodology).
- 5-fold **stratified** cross-validation is used on the training partition only.
- SHAP uses `TreeExplainer` with interventional perturbation (most accurate for tree models).
- LIME uses `LimeTabularExplainer` with 15 features per explanation.
