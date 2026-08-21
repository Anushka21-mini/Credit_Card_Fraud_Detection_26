"""
=============================================================================
Explainable Machine Learning for Credit Card Fraud Detection:
A Comparative Analysis of SHAP and LIME with Class Imbalance Handling
=============================================================================
Paper Experiment Code — Full Pipeline
Authors: [Your Name]
Dataset: Kaggle Credit Card Fraud Detection (ULB)
=============================================================================

SECTIONS:
  1. Imports & Setup
  2. Data Loading & EDA
  3. Preprocessing & Splitting
  4. Class Imbalance Handling (SMOTE, SMOTE-ENN, Class-Weight)
  5. Model Training (LR, RF, XGBoost, LightGBM)
  6. Evaluation (Accuracy, Precision, Recall, F1, AUC-ROC, AUC-PR)
  7. SHAP Explainability (Global + Local)
  8. LIME Explainability (Local)
  9. XAI Agreement Analysis (SHAP vs LIME)
 10. Results Saving (CSV tables + PNG figures)
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# 1. IMPORTS & SETUP
# ─────────────────────────────────────────────────────────────────────────────
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy.stats import spearmanr

# Sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve,
    f1_score, precision_score, recall_score, accuracy_score
)

# Imbalance handling
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN

# Gradient boosting
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# XAI
import shap
import lime
import lime.lime_tabular

warnings.filterwarnings("ignore")
np.random.seed(42)

# ── Output directory ──────────────────────────────────────────────────────────
OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/figures", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/tables", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/shap", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/lime", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA LOADING & EDA
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("STEP 1: Loading Dataset")
print("=" * 70)

# !! UPDATE THIS PATH TO YOUR creditcard.csv LOCATION !!
DATA_PATH = "creditcard.csv"

df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"\nClass Distribution:\n{df['Class'].value_counts()}")
print(f"Fraud Rate: {df['Class'].mean()*100:.4f}%")

# ── EDA Plots ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Class distribution
counts = df['Class'].value_counts()
axes[0].bar(['Legitimate (0)', 'Fraudulent (1)'], counts.values,
            color=['#2196F3', '#F44336'], edgecolor='black')
axes[0].set_title('Class Distribution', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Count')
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 500, f'{v:,}', ha='center', fontsize=10)

# Transaction Amount distribution
axes[1].hist(df[df['Class'] == 0]['Amount'], bins=100, alpha=0.6,
             label='Legitimate', color='#2196F3', density=True)
axes[1].hist(df[df['Class'] == 1]['Amount'], bins=100, alpha=0.6,
             label='Fraudulent', color='#F44336', density=True)
axes[1].set_title('Transaction Amount Distribution', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Amount (EUR)')
axes[1].set_ylabel('Density')
axes[1].legend()
axes[1].set_xlim(0, 5000)

# Transaction Time distribution
axes[2].hist(df[df['Class'] == 0]['Time'] / 3600, bins=100, alpha=0.6,
             label='Legitimate', color='#2196F3', density=True)
axes[2].hist(df[df['Class'] == 1]['Time'] / 3600, bins=100, alpha=0.6,
             label='Fraudulent', color='#F44336', density=True)
axes[2].set_title('Transaction Time Distribution', fontsize=13, fontweight='bold')
axes[2].set_xlabel('Time (hours)')
axes[2].set_ylabel('Density')
axes[2].legend()

plt.suptitle('Credit Card Fraud Dataset — EDA Overview', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/fig1_eda_overview.png", dpi=300, bbox_inches='tight')
plt.close()
print("✔ EDA figure saved.")

# ─────────────────────────────────────────────────────────────────────────────
# 3. PREPROCESSING & SPLITTING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 2: Preprocessing & Train/Test Split")
print("=" * 70)

# Scale Time and Amount (V1-V28 are already PCA-scaled)
scaler = StandardScaler()
df['Amount_Scaled'] = scaler.fit_transform(df[['Amount']])
df['Time_Scaled']   = scaler.fit_transform(df[['Time']])

FEATURE_COLS = [c for c in df.columns if c.startswith('V')] + ['Amount_Scaled', 'Time_Scaled']
TARGET_COL   = 'Class'

X = df[FEATURE_COLS].values
y = df[TARGET_COL].values

# 80/20 stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Train fraud: {y_train.sum()} ({y_train.mean()*100:.3f}%)")
print(f"Test  fraud: {y_test.sum()}  ({y_test.mean()*100:.3f}%)")

# ─────────────────────────────────────────────────────────────────────────────
# 4. CLASS IMBALANCE HANDLING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 3: Class Imbalance Handling")
print("=" * 70)

# SMOTE
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print(f"After SMOTE     — Train: {X_train_smote.shape}, Fraud: {y_train_smote.sum()}")

# SMOTE-ENN
smoteenn = SMOTEENN(random_state=42)
X_train_smoteenn, y_train_smoteenn = smoteenn.fit_resample(X_train, y_train)
print(f"After SMOTE-ENN — Train: {X_train_smoteenn.shape}, Fraud: {y_train_smoteenn.sum()}")

# Class-weight (no resampling — handled in model parameter)
print(f"Class-weight    — Using original train set with class_weight='balanced'")

IMBALANCE_SETS = {
    "SMOTE":        (X_train_smote,    y_train_smote),
    "SMOTE-ENN":    (X_train_smoteenn, y_train_smoteenn),
    "Class-Weight": (X_train,          y_train),
}

# ─────────────────────────────────────────────────────────────────────────────
# 5. MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────
def get_models(class_weight=False):
    cw = "balanced" if class_weight else None
    scale_pos = y_train.sum() / (len(y_train) - y_train.sum())  # for XGBoost
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42, class_weight=cw, solver='lbfgs'
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, class_weight=cw, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100, random_state=42, eval_metric='logloss',
            use_label_encoder=False,
            scale_pos_weight=scale_pos if class_weight else 1,
            verbosity=0
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=100, random_state=42,
            class_weight=cw, verbosity=-1
        ),
    }

# ─────────────────────────────────────────────────────────────────────────────
# 6. TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 4: Training & Evaluation")
print("=" * 70)

results_rows = []
trained_models = {}   # {(imbalance_method, model_name): fitted_model}

for imb_name, (X_tr, y_tr) in IMBALANCE_SETS.items():
    use_cw = (imb_name == "Class-Weight")
    models  = get_models(class_weight=use_cw)
    print(f"\n── {imb_name} ──")

    for model_name, model in models.items():
        model.fit(X_tr, y_tr)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        roc_auc = roc_auc_score(y_test, y_proba)
        pr_auc  = average_precision_score(y_test, y_proba)
        f1      = f1_score(y_test, y_pred)
        prec    = precision_score(y_test, y_pred)
        rec     = recall_score(y_test, y_pred)
        acc     = accuracy_score(y_test, y_pred)

        row = {
            "Imbalance Method": imb_name,
            "Model":            model_name,
            "Accuracy":         round(acc,  4),
            "Precision":        round(prec, 4),
            "Recall":           round(rec,  4),
            "F1-Score":         round(f1,   4),
            "ROC-AUC":          round(roc_auc, 4),
            "PR-AUC":           round(pr_auc,  4),
        }
        results_rows.append(row)
        trained_models[(imb_name, model_name)] = model

        print(f"  {model_name:<22}  F1={f1:.4f}  ROC-AUC={roc_auc:.4f}  PR-AUC={pr_auc:.4f}")

# Save results table
results_df = pd.DataFrame(results_rows)
results_df.to_csv(f"{OUTPUT_DIR}/tables/table2_performance_results.csv", index=False)
print(f"\n✔ Performance table saved.")
print(results_df.to_string(index=False))

# ── ROC & PR Curves for best configuration (XGBoost + SMOTE) ─────────────────
print("\nPlotting ROC & PR curves for all models under SMOTE...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

model_colors = {
    "Logistic Regression": "#9C27B0",
    "Random Forest":       "#2196F3",
    "XGBoost":             "#F44336",
    "LightGBM":            "#4CAF50",
}

for imb_name in IMBALANCE_SETS.keys():
    for model_name in ["Logistic Regression", "Random Forest", "XGBoost", "LightGBM"]:
        key   = (imb_name, model_name)
        model = trained_models[key]
        y_proba = model.predict_proba(X_test)[:, 1]
        label   = f"{model_name} ({imb_name})"
        color   = model_colors[model_name]
        ls      = {"SMOTE": "-", "SMOTE-ENN": "--", "Class-Weight": ":"}[imb_name]

        # ROC
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc     = roc_auc_score(y_test, y_proba)
        axes[0].plot(fpr, tpr, color=color, linestyle=ls, lw=1.5,
                     label=f"{label} ({roc_auc:.3f})")

        # PR
        prec_vals, rec_vals, _ = precision_recall_curve(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)
        axes[1].plot(rec_vals, prec_vals, color=color, linestyle=ls, lw=1.5,
                     label=f"{label} ({pr_auc:.3f})")

axes[0].plot([0, 1], [0, 1], 'k--', lw=1)
axes[0].set_xlabel('False Positive Rate', fontsize=11)
axes[0].set_ylabel('True Positive Rate', fontsize=11)
axes[0].set_title('ROC Curves — All Models & Imbalance Methods', fontsize=12, fontweight='bold')
axes[0].legend(fontsize=6, loc='lower right')

axes[1].set_xlabel('Recall', fontsize=11)
axes[1].set_ylabel('Precision', fontsize=11)
axes[1].set_title('Precision-Recall Curves', fontsize=12, fontweight='bold')
axes[1].legend(fontsize=6, loc='upper right')

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/fig2_roc_pr_curves.png", dpi=300, bbox_inches='tight')
plt.close()
print("✔ ROC/PR figure saved.")

# ── Confusion matrices for XGBoost across imbalance methods ──────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, imb_name in zip(axes, IMBALANCE_SETS.keys()):
    model   = trained_models[(imb_name, "XGBoost")]
    y_pred  = model.predict(X_test)
    cm      = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap='Blues',
                xticklabels=['Legit', 'Fraud'],
                yticklabels=['Legit', 'Fraud'])
    ax.set_title(f'XGBoost + {imb_name}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')

plt.suptitle('Confusion Matrices — XGBoost', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/fig3_confusion_matrices.png", dpi=300, bbox_inches='tight')
plt.close()
print("✔ Confusion matrices figure saved.")

# ─────────────────────────────────────────────────────────────────────────────
# 7. SHAP EXPLAINABILITY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 5: SHAP Analysis (Best model: XGBoost + SMOTE)")
print("=" * 70)

best_key   = ("SMOTE", "XGBoost")
best_model = trained_models[best_key]

# Use a background sample for efficiency
SHAP_BACKGROUND = 500
SHAP_TEST_N     = 200

bg_idx = np.random.choice(X_train_smote.shape[0], SHAP_BACKGROUND, replace=False)
X_bg   = X_train_smote[bg_idx]

# ── FIXED: Guarantee at least 3 fraud instances in X_shap ────────────────────
# The original code randomly sampled 200 test points, which often yielded
# fewer than 3 fraud instances (only ~98 frauds in ~57k test records),
# causing the LIME block to silently skip and produce no output files.
all_fraud_idx    = np.where(y_test == 1)[0]
all_non_fraud_idx = np.where(y_test == 0)[0]

# Always include ALL fraud instances; fill the rest with random non-frauds
n_non_fraud = max(SHAP_TEST_N - len(all_fraud_idx), 50)
non_fraud_sample = np.random.choice(all_non_fraud_idx, n_non_fraud, replace=False)
test_idx = np.concatenate([all_fraud_idx, non_fraud_sample])
np.random.shuffle(test_idx)

X_shap = X_test[test_idx]
print(f"SHAP/LIME sample: {len(test_idx)} instances "
      f"({len(all_fraud_idx)} fraud + {n_non_fraud} non-fraud)")

explainer_shap = shap.TreeExplainer(best_model, data=X_bg, feature_perturbation="interventional")
shap_values    = explainer_shap.shap_values(X_shap)

# If binary classifier returns list, take the positive class
if isinstance(shap_values, list):
    shap_values = shap_values[1]

feature_names = FEATURE_COLS

# ── SHAP Summary (Beeswarm) ───────────────────────────────────────────────────
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_shap, feature_names=feature_names,
                  show=False, plot_size=(10, 8))
plt.title("SHAP Summary Plot — XGBoost + SMOTE (Global Feature Importance)",
          fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/shap/fig4_shap_summary.png", dpi=300, bbox_inches='tight')
plt.close()
print("✔ SHAP summary plot saved.")

# ── SHAP Bar (Mean |SHAP|) ────────────────────────────────────────────────────
mean_abs_shap = np.abs(shap_values).mean(axis=0)
feat_imp_df   = pd.DataFrame({
    'Feature': feature_names,
    'Mean |SHAP|': mean_abs_shap
}).sort_values('Mean |SHAP|', ascending=False)

feat_imp_df.to_csv(f"{OUTPUT_DIR}/tables/table3_shap_feature_importance.csv", index=False)

fig, ax = plt.subplots(figsize=(10, 8))
colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(feature_names)))
ax.barh(feat_imp_df['Feature'][:15][::-1],
        feat_imp_df['Mean |SHAP|'][:15][::-1],
        color=colors[:15])
ax.set_xlabel("Mean |SHAP Value|", fontsize=11)
ax.set_title("Top 15 Features — Global SHAP Importance\n(XGBoost + SMOTE)", fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/shap/fig5_shap_bar.png", dpi=300, bbox_inches='tight')
plt.close()
print("✔ SHAP bar chart saved.")

# ── SHAP Local Explanation (3 fraud instances) ───────────────────────────────
# fraud_indices_test: positions within X_shap (the subsampled array) that are fraud
fraud_indices_test = np.where(y_test[test_idx] == 1)[0]

if len(fraud_indices_test) >= 3:
    for i, fi in enumerate(fraud_indices_test[:3]):
        plt.figure(figsize=(10, 4))
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values[fi],
                base_values=explainer_shap.expected_value
                    if not isinstance(explainer_shap.expected_value, list)
                    else explainer_shap.expected_value[1],
                data=X_shap[fi],
                feature_names=feature_names
            ),
            show=False
        )
        plt.title(f"SHAP Local Explanation — Fraud Instance #{i+1}", fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/shap/fig6_shap_local_fraud_{i+1}.png", dpi=300, bbox_inches='tight')
        plt.close()
    print("✔ SHAP local waterfall plots saved.")

# ── SHAP Dependence Plots (top 3 features) ───────────────────────────────────
top3_features = feat_imp_df['Feature'].values[:3]
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, feat in zip(axes, top3_features):
    feat_idx = feature_names.index(feat)
    ax.scatter(X_shap[:, feat_idx], shap_values[:, feat_idx],
               c=shap_values[:, feat_idx], cmap='coolwarm', alpha=0.5, s=10)
    ax.set_xlabel(feat, fontsize=10)
    ax.set_ylabel(f"SHAP value for\n{feat}", fontsize=10)
    ax.set_title(f"SHAP Dependence: {feat}", fontsize=11, fontweight='bold')
    ax.axhline(0, color='gray', linestyle='--', lw=0.8)

plt.suptitle("SHAP Dependence Plots — Top 3 Features", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/shap/fig7_shap_dependence.png", dpi=300, bbox_inches='tight')
plt.close()
print("✔ SHAP dependence plots saved.")

# ─────────────────────────────────────────────────────────────────────────────
# 8. LIME EXPLAINABILITY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 6: LIME Analysis")
print("=" * 70)

lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data   = X_train_smote,
    feature_names   = feature_names,
    class_names     = ['Legitimate', 'Fraud'],
    mode            = 'classification',
    random_state    = 42
)

LIME_N_FEATURES = 15

# ── LIME Local Explanations for 3 fraud instances ────────────────────────────
lime_importance_rows = []

print(f"Fraud instances available for LIME: {len(fraud_indices_test)}")

if len(fraud_indices_test) < 3:
    print(f"WARNING: Only {len(fraud_indices_test)} fraud instance(s) found — "
          "need at least 3 for LIME plots. Check sampling logic.")
else:
    for i, fi in enumerate(fraud_indices_test[:3]):
        instance = X_shap[fi]
        exp = lime_explainer.explain_instance(
            instance,
            best_model.predict_proba,
            num_features=LIME_N_FEATURES,
            top_labels=1
        )

        # Save HTML
        html_path = f"{OUTPUT_DIR}/lime/lime_fraud_{i+1}.html"
        exp.save_to_file(html_path)

        # Extract feature importances
        label    = list(exp.as_map().keys())[0]
        features = exp.as_list(label=label)
        for feat_desc, weight in features:
            lime_importance_rows.append({
                'Instance': f'Fraud #{i+1}',
                'Feature': feat_desc,
                'LIME Weight': round(weight, 5)
            })

        # Plot LIME bar chart
        feat_labels = [f[0] for f in features]
        feat_weights = [f[1] for f in features]
        colors_lime  = ['#F44336' if w > 0 else '#2196F3' for w in feat_weights]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(feat_labels[::-1], feat_weights[::-1], color=colors_lime[::-1])
        ax.axvline(0, color='black', lw=0.8)
        ax.set_xlabel("LIME Weight (contribution toward Fraud)", fontsize=11)
        ax.set_title(f"LIME Local Explanation — Fraud Instance #{i+1}\n(XGBoost + SMOTE)",
                     fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/lime/fig8_lime_local_fraud_{i+1}.png", dpi=300, bbox_inches='tight')
        plt.close()

    print("✔ LIME local explanations saved (HTML + PNG).")

lime_df = pd.DataFrame(lime_importance_rows)
lime_df.to_csv(f"{OUTPUT_DIR}/tables/table4_lime_feature_importance.csv", index=False)
print("✔ LIME importance table saved.")

# ─────────────────────────────────────────────────────────────────────────────
# 9. XAI AGREEMENT ANALYSIS (SHAP vs LIME)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 7: SHAP vs LIME Agreement Analysis")
print("=" * 70)

# Compare global rankings of top features
shap_ranks = pd.Series(
    {feat_imp_df['Feature'].iloc[i]: i + 1 for i in range(len(feature_names))}
)

# Get LIME global importance by averaging absolute weights across instances
if not lime_df.empty:
    # Extract clean feature name from LIME description string
    lime_df['Clean Feature'] = lime_df['Feature'].apply(
        lambda x: x.split(' <=')[0].split(' > ')[0].split(' < ')[0].strip()
    )
    lime_global = lime_df.groupby('Clean Feature')['LIME Weight'].apply(
        lambda x: np.abs(x).mean()
    ).sort_values(ascending=False).reset_index()
    lime_global.columns = ['Feature', 'Mean |LIME Weight|']

    # Match features that appear in both
    common_features = set(shap_ranks.index) & set(lime_global['Feature'].tolist())
    print(f"Features in common (SHAP global vs LIME): {len(common_features)}")

    if len(common_features) > 5:
        shap_vals_common = np.array([mean_abs_shap[feature_names.index(f)]
                                     for f in common_features])
        lime_vals_common = np.array([
            lime_global[lime_global['Feature'] == f]['Mean |LIME Weight|'].values[0]
            for f in common_features
        ])

        rho, pval = spearmanr(shap_vals_common, lime_vals_common)
        print(f"Spearman Rank Correlation (SHAP vs LIME): ρ = {rho:.4f}, p = {pval:.4f}")

        # Save agreement stats
        agreement_df = pd.DataFrame({
            'Feature': list(common_features),
            'SHAP Mean |Value|': shap_vals_common,
            'LIME Mean |Weight|': lime_vals_common,
        })
        agreement_df['SHAP Rank'] = agreement_df['SHAP Mean |Value|'].rank(ascending=False)
        agreement_df['LIME Rank'] = agreement_df['LIME Mean |Weight|'].rank(ascending=False)
        agreement_df['Rank Diff'] = (agreement_df['SHAP Rank'] - agreement_df['LIME Rank']).abs()
        agreement_df = agreement_df.sort_values('SHAP Mean |Value|', ascending=False)
        agreement_df.to_csv(f"{OUTPUT_DIR}/tables/table5_shap_lime_agreement.csv", index=False)
        print("✔ SHAP vs LIME agreement table saved.")

        # Scatter plot
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(shap_vals_common, lime_vals_common, alpha=0.7, s=60,
                   c='#673AB7', edgecolors='black', linewidths=0.5)
        for feat, sv, lv in zip(common_features, shap_vals_common, lime_vals_common):
            ax.annotate(feat, (sv, lv), fontsize=7, alpha=0.7)
        ax.set_xlabel("Mean |SHAP Value|", fontsize=11)
        ax.set_ylabel("Mean |LIME Weight|", fontsize=11)
        ax.set_title(
            f"SHAP vs LIME Feature Importance Agreement\n"
            f"Spearman ρ = {rho:.4f}, p = {pval:.4e}",
            fontsize=12, fontweight='bold'
        )
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/figures/fig9_shap_lime_agreement.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("✔ SHAP vs LIME agreement scatter plot saved.")

# ─────────────────────────────────────────────────────────────────────────────
# 10. CROSS-VALIDATION RESULTS TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 8: 5-Fold Stratified Cross-Validation (XGBoost + SMOTE)")
print("=" * 70)

# Note: CV is done on the SMOTE-augmented train set
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_model = XGBClassifier(n_estimators=100, random_state=42,
                          eval_metric='logloss', use_label_encoder=False, verbosity=0)

cv_results = cross_validate(
    cv_model, X_train_smote, y_train_smote, cv=skf,
    scoring=['f1', 'roc_auc', 'precision', 'recall'],
    return_train_score=False
)

cv_summary = pd.DataFrame({
    'Metric':     ['F1-Score', 'ROC-AUC', 'Precision', 'Recall'],
    'Mean':       [cv_results['test_f1'].mean(),
                   cv_results['test_roc_auc'].mean(),
                   cv_results['test_precision'].mean(),
                   cv_results['test_recall'].mean()],
    'Std':        [cv_results['test_f1'].std(),
                   cv_results['test_roc_auc'].std(),
                   cv_results['test_precision'].std(),
                   cv_results['test_recall'].std()],
}).round(4)

cv_summary.to_csv(f"{OUTPUT_DIR}/tables/table6_cv_results.csv", index=False)
print(cv_summary.to_string(index=False))
print("✔ Cross-validation results saved.")

# ─────────────────────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("ALL STEPS COMPLETE — Output Summary")
print("=" * 70)
print(f"""
📁 results/
├── figures/
│   ├── fig1_eda_overview.png          ← Dataset EDA (class dist, amount, time)
│   ├── fig2_roc_pr_curves.png         ← ROC & PR curves (all models & methods)
│   ├── fig3_confusion_matrices.png    ← Confusion matrices (XGBoost × 3 methods)
│   └── fig9_shap_lime_agreement.png   ← SHAP vs LIME agreement scatter
├── tables/
│   ├── table2_performance_results.csv ← All model metrics (Table 2 in paper)
│   ├── table3_shap_feature_importance.csv
│   ├── table4_lime_feature_importance.csv
│   ├── table5_shap_lime_agreement.csv
│   └── table6_cv_results.csv          ← 5-fold CV results
├── shap/
│   ├── fig4_shap_summary.png          ← Beeswarm global summary
│   ├── fig5_shap_bar.png              ← Top-15 mean |SHAP|
│   ├── fig6_shap_local_fraud_1-3.png  ← Waterfall plots (local)
│   └── fig7_shap_dependence.png       ← Dependence plots (top 3 features)
└── lime/
    ├── fig8_lime_local_fraud_1-3.png  ← LIME bar charts (local)
    └── lime_fraud_1-3.html            ← LIME interactive HTML reports
""")
