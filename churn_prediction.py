# =============================================================================
# CUSTOMER CHURN PREDICTION PROJECT
# =============================================================================
# Predicts whether a customer will churn (leave) or stay with the service
# Algorithms: Logistic Regression, Random Forest, Gradient Boosting (XGBoost)
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import joblib
from datetime import datetime

# Sklearn modules
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_auc_score, roc_curve, precision_recall_curve,
    f1_score, precision_score, recall_score
)

# XGBoost
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

print("=" * 70)
print("       CUSTOMER CHURN PREDICTION PROJECT")
print("=" * 70)
print()


# =============================================================================
# SECTION 1: GENERATE SYNTHETIC DATASET
# =============================================================================
print("📊 SECTION 1: Generating Synthetic Customer Dataset...")
print("-" * 60)

def generate_customer_data(n_samples=5000, random_state=42):
    """
    Generates a realistic synthetic dataset for customer churn prediction.
    Features include demographics, usage behavior, account info, and support.
    """
    np.random.seed(random_state)

    # --- Demographics ---
    age = np.random.randint(18, 72, n_samples)
    gender = np.random.choice(['Male', 'Female'], n_samples, p=[0.52, 0.48])
    income = np.random.normal(55000, 20000, n_samples).clip(20000, 150000).astype(int)

    # --- Account Information ---
    tenure_months = np.random.randint(1, 73, n_samples)
    contract_type = np.random.choice(
        ['Month-to-month', 'One year', 'Two year'],
        n_samples, p=[0.50, 0.30, 0.20]
    )
    payment_method = np.random.choice(
        ['Electronic check', 'Credit card', 'Bank transfer', 'Mailed check'],
        n_samples, p=[0.35, 0.30, 0.25, 0.10]
    )

    # --- Usage Behavior ---
    monthly_usage_hours = np.random.exponential(30, n_samples).clip(1, 150)
    monthly_usage_hours = monthly_usage_hours.round(1)
    login_frequency = np.random.poisson(15, n_samples).clip(1, 60)
    features_used = np.random.randint(1, 21, n_samples)
    avg_session_duration = np.random.exponential(12, n_samples).clip(2, 60).round(1)

    # --- Support / Satisfaction ---
    support_tickets = np.random.poisson(2, n_samples).clip(0, 20)
    satisfaction_score = np.random.randint(1, 11, n_samples)
    complaints = np.random.poisson(1, n_samples).clip(0, 15)

    # --- Billing ---
    monthly_charges = np.random.normal(65, 30, n_samples).clip(20, 150).round(2)
    total_charges = (monthly_charges * tenure_months +
                     np.random.normal(0, 100, n_samples)).clip(20).round(2)

    # --- Derived features ---
    avg_charge_per_feature = (monthly_charges / features_used).round(2)
    tenure_years = (tenure_months / 12).round(1)

    # --- CHURN LABEL (realistic logic) ---
    churn_prob = np.zeros(n_samples)

    # Lower tenure → more likely to churn
    churn_prob += np.where(tenure_months < 6, 0.25, 0)
    churn_prob += np.where(tenure_months < 12, 0.15, 0)
    churn_prob += np.where(tenure_months > 48, -0.15, 0)

    # Contract type
    churn_prob += np.where(contract_type == 'Month-to-month', 0.20, 0)
    churn_prob += np.where(contract_type == 'Two year', -0.20, 0)

    # Low usage
    churn_prob += np.where(monthly_usage_hours < 10, 0.15, 0)
    churn_prob += np.where(monthly_usage_hours > 50, -0.10, 0)

    # High charges
    churn_prob += np.where(monthly_charges > 100, 0.12, 0)

    # Support issues
    churn_prob += np.where(support_tickets > 5, 0.18, 0)
    churn_prob += np.where(complaints > 5, 0.15, 0)

    # Low satisfaction
    churn_prob += np.where(satisfaction_score < 4, 0.25, 0)
    churn_prob += np.where(satisfaction_score > 8, -0.20, 0)

    # Low login frequency
    churn_prob += np.where(login_frequency < 5, 0.12, 0)

    # Few features used
    churn_prob += np.where(features_used < 5, 0.08, 0)

    # Payment method
    churn_prob += np.where(payment_method == 'Electronic check', 0.06, 0)

    # Add noise
    churn_prob += np.random.normal(0, 0.08, n_samples)

    # Convert to binary
    churn_prob = churn_prob.clip(0.02, 0.95)
    churn = (np.random.random(n_samples) < churn_prob).astype(int)

    # Build DataFrame
    df = pd.DataFrame({
        'customer_id': [f'CUST_{i:05d}' for i in range(n_samples)],
        'age': age,
        'gender': gender,
        'income': income,
        'tenure_months': tenure_months,
        'contract_type': contract_type,
        'payment_method': payment_method,
        'monthly_usage_hours': monthly_usage_hours,
        'login_frequency': login_frequency,
        'features_used': features_used,
        'avg_session_duration_min': avg_session_duration,
        'support_tickets': support_tickets,
        'satisfaction_score': satisfaction_score,
        'complaints': complaints,
        'monthly_charges': monthly_charges,
        'total_charges': total_charges,
        'avg_charge_per_feature': avg_charge_per_feature,
        'tenure_years': tenure_years,
        'churn': churn
    })

    return df


# Generate dataset
df = generate_customer_data(n_samples=5000)
print(f"✅ Dataset generated: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"✅ Churn distribution:\n{df['churn'].value_counts()}\n")

# Save dataset
os.makedirs('data', exist_ok=True)
df.to_csv('data/customer_data.csv', index=False)
print("✅ Dataset saved to: data/customer_data.csv\n")


# =============================================================================
# SECTION 2: EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================
print("📈 SECTION 2: Exploratory Data Analysis")
print("-" * 60)

print("\n--- Dataset Info ---")
print(f"Shape: {df.shape}")
print(f"\nColumn Types:\n{df.dtypes}")
print(f"\nMissing Values:\n{df.isnull().sum()}")
print(f"\nBasic Statistics:\n{df.describe().round(2)}")

# Create plots directory
os.makedirs('plots', exist_ok=True)

# --- Plot 1: Churn Distribution ---
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
churn_counts = df['churn'].value_counts()
colors = ['#2ecc71', '#e74c3c']
labels = ['Stayed (0)', 'Churned (1)']

ax[0].bar(labels, churn_counts.values, color=colors, edgecolor='black')
ax[0].set_title('Churn Distribution (Bar)')
ax[0].set_ylabel('Count')
for i, v in enumerate(churn_counts.values):
    ax[0].text(i, v + 50, str(v), ha='center', fontweight='bold')

ax[1].pie(churn_counts.values, labels=labels, colors=colors,
          autopct='%1.1f%%', startangle=90, explode=[0, 0.05])
ax[1].set_title('Churn Distribution (Pie)')
plt.tight_layout()
plt.savefig('plots/01_churn_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot saved: plots/01_churn_distribution.png")

# --- Plot 2: Tenure Distribution by Churn ---
fig, ax = plt.subplots(figsize=(10, 5))
for label, color in zip([0, 1], ['#2ecc71', '#e74c3c']):
    subset = df[df['churn'] == label]
    ax.hist(subset['tenure_months'], bins=30, alpha=0.6,
            color=color, label=f'Churn={label}', edgecolor='black')
ax.set_title('Tenure Distribution by Churn')
ax.set_xlabel('Tenure (Months)')
ax.set_ylabel('Frequency')
ax.legend()
plt.savefig('plots/02_tenure_by_churn.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot saved: plots/02_tenure_by_churn.png")

# --- Plot 3: Monthly Charges by Churn ---
fig, ax = plt.subplots(figsize=(10, 5))
df.boxplot(column='monthly_charges', by='churn', ax=ax,
           patch_artist=True,
           boxprops=dict(facecolor='lightblue'))
ax.set_title('Monthly Charges by Churn')
ax.set_xlabel('Churn')
ax.set_ylabel('Monthly Charges ($)')
plt.suptitle('')
plt.savefig('plots/03_monthly_charges_by_churn.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot saved: plots/03_monthly_charges_by_churn.png")

# --- Plot 4: Churn Rate by Contract Type ---
fig, ax = plt.subplots(figsize=(8, 5))
churn_by_contract = df.groupby('contract_type')['churn'].mean().sort_values()
churn_by_contract.plot(kind='bar', color=['#27ae60', '#f39c12', '#e74c3c'],
                       edgecolor='black', ax=ax)
ax.set_title('Churn Rate by Contract Type')
ax.set_ylabel('Churn Rate')
ax.set_xlabel('Contract Type')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
for i, v in enumerate(churn_by_contract.values):
    ax.text(i, v + 0.01, f'{v:.2%}', ha='center', fontweight='bold')
plt.savefig('plots/04_churn_by_contract.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot saved: plots/04_churn_by_contract.png")

# --- Plot 5: Satisfaction Score by Churn ---
fig, ax = plt.subplots(figsize=(10, 5))
for label, color in zip([0, 1], ['#2ecc71', '#e74c3c']):
    subset = df[df['churn'] == label]
    ax.hist(subset['satisfaction_score'], bins=10, alpha=0.6,
            color=color, label=f'Churn={label}', edgecolor='black')
ax.set_title('Satisfaction Score Distribution by Churn')
ax.set_xlabel('Satisfaction Score (1-10)')
ax.set_ylabel('Frequency')
ax.legend()
plt.savefig('plots/05_satisfaction_by_churn.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot saved: plots/05_satisfaction_by_churn.png")

# --- Plot 6: Correlation Heatmap ---
fig, ax = plt.subplots(figsize=(14, 10))
numeric_cols = df.select_dtypes(include=[np.number]).columns.drop('customer_id', errors='ignore')
corr = df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, ax=ax, square=True, linewidths=0.5)
ax.set_title('Feature Correlation Heatmap')
plt.savefig('plots/06_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot saved: plots/06_correlation_heatmap.png")

# --- Plot 7: Usage Hours vs Monthly Charges (scatter) ---
fig, ax = plt.subplots(figsize=(10, 6))
for label, color, marker in zip([0, 1], ['#2ecc71', '#e74c3c'], ['o', 'X']):
    subset = df[df['churn'] == label]
    ax.scatter(subset['monthly_usage_hours'], subset['monthly_charges'],
               c=color, marker=marker, alpha=0.4, label=f'Churn={label}', s=30)
ax.set_title('Usage Hours vs Monthly Charges by Churn')
ax.set_xlabel('Monthly Usage (Hours)')
ax.set_ylabel('Monthly Charges ($)')
ax.legend()
plt.savefig('plots/07_usage_vs_charges.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot saved: plots/07_usage_vs_charges.png")

print("\n✅ All EDA plots saved to 'plots/' folder\n")


# =============================================================================
# SECTION 3: DATA PREPROCESSING
# =============================================================================
print("🔧 SECTION 3: Data Preprocessing")
print("-" * 60)

# Separate features and target
df_model = df.copy()

# Drop customer_id (not useful for prediction)
df_model.drop('customer_id', axis=1, inplace=True)

# Encode categorical variables
label_encoders = {}
categorical_cols = ['gender', 'contract_type', 'payment_method']

for col in categorical_cols:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col])
    label_encoders[col] = le
    print(f"  Encoded '{col}': {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Separate X and y
X = df_model.drop('churn', axis=1)
y = df_model['churn']

print(f"\n  Features shape: {X.shape}")
print(f"  Target shape: {y.shape}")
print(f"  Target distribution:\n{y.value_counts(normalize=True).round(3)}")

# Train-Test Split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n  Training set: {X_train.shape[0]} samples")
print(f"  Test set: {X_test.shape[0]} samples")

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame for readability
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X.columns)

print("\n✅ Data preprocessing complete")
print(f"   Scaled training data shape: {X_train_scaled_df.shape}")
print(f"   Scaled test data shape: {X_test_scaled_df.shape}\n")


# =============================================================================
# SECTION 4: MODEL BUILDING & TRAINING
# =============================================================================
print("🤖 SECTION 4: Model Building & Training")
print("-" * 60)

# Dictionary to store results
model_results = {}
models = {}

# ----- MODEL 1: Logistic Regression -----
print("\n🔹 Training Logistic Regression...")

lr_params = {
    'C': [0.01, 0.1, 1, 10],
    'penalty': ['l1', 'l2'],
    'solver': ['liblinear'],
    'max_iter': [1000]
}

lr_grid = GridSearchCV(
    LogisticRegression(random_state=42),
    lr_params, cv=5, scoring='f1', n_jobs=-1, verbose=0
)
lr_grid.fit(X_train_scaled, y_train)

best_lr = lr_grid.best_estimator_
y_pred_lr = best_lr.predict(X_test_scaled)
y_prob_lr = best_lr.predict_proba(X_test_scaled)[:, 1]

models['Logistic Regression'] = best_lr
model_results['Logistic Regression'] = {
    'accuracy': accuracy_score(y_test, y_pred_lr),
    'precision': precision_score(y_test, y_pred_lr),
    'recall': recall_score(y_test, y_pred_lr),
    'f1': f1_score(y_test, y_pred_lr),
    'roc_auc': roc_auc_score(y_test, y_prob_lr),
    'y_pred': y_pred_lr,
    'y_prob': y_prob_lr,
    'best_params': lr_grid.best_params_
}

print(f"   Best params: {lr_grid.best_params_}")
print(f"   Accuracy:  {model_results['Logistic Regression']['accuracy']:.4f}")
print(f"   F1 Score:  {model_results['Logistic Regression']['f1']:.4f}")
print(f"   ROC-AUC:   {model_results['Logistic Regression']['roc_auc']:.4f}")

# ----- MODEL 2: Random Forest -----
print("\n🔹 Training Random Forest...")

rf_params = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'class_weight': ['balanced']
}

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    rf_params, cv=5, scoring='f1', n_jobs=-1, verbose=0
)
rf_grid.fit(X_train, y_train)  # RF doesn't need scaled data

best_rf = rf_grid.best_estimator_
y_pred_rf = best_rf.predict(X_test)
y_prob_rf = best_rf.predict_proba(X_test)[:, 1]

models['Random Forest'] = best_rf
model_results['Random Forest'] = {
    'accuracy': accuracy_score(y_test, y_pred_rf),
    'precision': precision_score(y_test, y_pred_rf),
    'recall': recall_score(y_test, y_pred_rf),
    'f1': f1_score(y_test, y_pred_rf),
    'roc_auc': roc_auc_score(y_test, y_prob_rf),
    'y_pred': y_pred_rf,
    'y_prob': y_prob_rf,
    'best_params': rf_grid.best_params_
}

print(f"   Best params: {rf_grid.best_params_}")
print(f"   Accuracy:  {model_results['Random Forest']['accuracy']:.4f}")
print(f"   F1 Score:  {model_results['Random Forest']['f1']:.4f}")
print(f"   ROC-AUC:   {model_results['Random Forest']['roc_auc']:.4f}")

# ----- MODEL 3: Gradient Boosting (XGBoost) -----
print("\n🔹 Training XGBoost (Gradient Boosting)...")

xgb_params = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.2],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

xgb_grid = GridSearchCV(
    XGBClassifier(random_state=42, use_label_encoder=False,
                  eval_metric='logloss'),
    xgb_params, cv=5, scoring='f1', n_jobs=-1, verbose=0
)
xgb_grid.fit(X_train, y_train)  # XGBoost doesn't need scaled data

best_xgb = xgb_grid.best_estimator_
y_pred_xgb = best_xgb.predict(X_test)
y_prob_xgb = best_xgb.predict_proba(X_test)[:, 1]

models['XGBoost'] = best_xgb
model_results['XGBoost'] = {
    'accuracy': accuracy_score(y_test, y_pred_xgb),
    'precision': precision_score(y_test, y_pred_xgb),
    'recall': recall_score(y_test, y_pred_xgb),
    'f1': f1_score(y_test, y_pred_xgb),
    'roc_auc': roc_auc_score(y_test, y_prob_xgb),
    'y_pred': y_pred_xgb,
    'y_prob': y_prob_xgb,
    'best_params': xgb_grid.best_params_
}

print(f"   Best params: {xgb_grid.best_params_}")
print(f"   Accuracy:  {model_results['XGBoost']['accuracy']:.4f}")
print(f"   F1 Score:  {model_results['XGBoost']['f1']:.4f}")
print(f"   ROC-AUC:   {model_results['XGBoost']['roc_auc']:.4f}")

print("\n✅ All models trained successfully!\n")


# =============================================================================
# SECTION 5: MODEL EVALUATION & COMPARISON
# =============================================================================
print("📊 SECTION 5: Model Evaluation & Comparison")
print("-" * 60)

# --- Comparison Table ---
print("\n--- Model Comparison Table ---\n")
comparison_df = pd.DataFrame({
    name: {
        'Accuracy': round(res['accuracy'], 4),
        'Precision': round(res['precision'], 4),
        'Recall': round(res['recall'], 4),
        'F1 Score': round(res['f1'], 4),
        'ROC-AUC': round(res['roc_auc'], 4)
    }
    for name, res in model_results.items()
}).T

comparison_df = comparison_df.sort_values('ROC-AUC', ascending=False)
print(comparison_df.to_string())
print()

# Determine best model
best_model_name = comparison_df.index[0]
print(f"🏆 Best Model: {best_model_name} (ROC-AUC: {comparison_df.loc[best_model_name, 'ROC-AUC']:.4f})")

# --- Detailed Classification Reports ---
for name, res in model_results.items():
    print(f"\n{'='*50}")
    print(f"Classification Report: {name}")
    print(f"{'='*50}")
    print(classification_report(y_test, res['y_pred'],
                                target_names=['Stayed', 'Churned']))

# --- Plot 8: Model Comparison Bar Chart ---
fig, ax = plt.subplots(figsize=(12, 6))
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC']
x = np.arange(len(metrics))
width = 0.25
colors = ['#3498db', '#2ecc71', '#e74c3c']

for i, (name, color) in enumerate(zip(model_results.keys(), colors)):
    values = [
    model_results[name]['accuracy'],
    model_results[name]['precision'],
    model_results[name]['recall'],
    model_results[name]['f1'],        # important: use 'f1' not 'f1_score'
    model_results[name]['roc_auc']
]
    bars = ax.bar(x + i * width, values, width, label=name, color=color,
                  edgecolor='black', alpha=0.85)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9)

ax.set_xlabel('Metrics')
ax.set_ylabel('Score')
ax.set_title('Model Performance Comparison')
ax.set_xticks(x + width)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 1.1)
ax.legend()
plt.tight_layout()
plt.savefig('plots/08_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot saved: plots/08_model_comparison.png")

# --- Plot 9: Confusion Matrices ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, res) in zip(axes, model_results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Stayed', 'Churned'],
                yticklabels=['Stayed', 'Churned'])
    ax.set_title(f'{name}\nAccuracy: {res["accuracy"]:.4f}')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
plt.tight_layout()
plt.savefig('plots/09_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot saved: plots/09_confusion_matrices.png")

# --- Plot 10: ROC Curves ---
fig, ax = plt.subplots(figsize=(10, 7))
colors = ['#3498db', '#2ecc71', '#e74c3c']
for (name, res), color in zip(model_results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    ax.plot(fpr, tpr, color=color, lw=2,
            label=f'{name} (AUC = {res["roc_auc"]:.4f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves Comparison')
ax.legend(loc='lower right')
ax.grid(True, alpha=0.3)
plt.savefig('plots/10_roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot saved: plots/10_roc_curves.png")

# --- Plot 11: Precision-Recall Curves ---
fig, ax = plt.subplots(figsize=(10, 7))
for (name, res), color in zip(model_results.items(), colors):
    prec, rec, _ = precision_recall_curve(y_test, res['y_prob'])
    ax.plot(rec, prec, color=color, lw=2, label=name)
ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title('Precision-Recall Curves')
ax.legend()
ax.grid(True, alpha=0.3)
plt.savefig('plots/11_precision_recall_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot saved: plots/11_precision_recall_curves.png")

print()


# =============================================================================
# SECTION 6: FEATURE IMPORTANCE ANALYSIS
# =============================================================================
print("🔑 SECTION 6: Feature Importance Analysis")
print("-" * 60)

# --- Random Forest Feature Importance ---
rf_model = models['Random Forest']
rf_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=True)

fig, ax = plt.subplots(figsize=(10, 8))
ax.barh(rf_importance['feature'], rf_importance['importance'],
        color='steelblue', edgecolor='black')
ax.set_title('Feature Importance (Random Forest)')
ax.set_xlabel('Importance')
for i, (feat, imp) in enumerate(zip(rf_importance['feature'],
                                      rf_importance['importance'])):
    ax.text(imp + 0.002, i, f'{imp:.4f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig('plots/12_rf_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot saved: plots/12_rf_feature_importance.png")

# --- XGBoost Feature Importance ---
xgb_model = models['XGBoost']
xgb_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=True)

fig, ax = plt.subplots(figsize=(10, 8))
ax.barh(xgb_importance['feature'], xgb_importance['importance'],
        color='coral', edgecolor='black')
ax.set_title('Feature Importance (XGBoost)')
ax.set_xlabel('Importance')
for i, (feat, imp) in enumerate(zip(xgb_importance['feature'],
                                      xgb_importance['importance'])):
    ax.text(imp + 0.002, i, f'{imp:.4f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig('plots/13_xgb_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot saved: plots/13_xgb_feature_importance.png")

# --- Logistic Regression Coefficients ---
lr_model = models['Logistic Regression']
lr_coefs = pd.DataFrame({
    'feature': X.columns,
    'coefficient': lr_model.coef_[0],
    'abs_coefficient': np.abs(lr_model.coef_[0])
}).sort_values('abs_coefficient', ascending=True)

fig, ax = plt.subplots(figsize=(10, 8))
colors_lr = ['#e74c3c' if c < 0 else '#2ecc71' for c in lr_coefs['coefficient']]
ax.barh(lr_coefs['feature'], lr_coefs['coefficient'],
        color=colors_lr, edgecolor='black')
ax.set_title('Feature Coefficients (Logistic Regression)')
ax.set_xlabel('Coefficient Value')
ax.axvline(x=0, color='black', linewidth=0.8)
plt.tight_layout()
plt.savefig('plots/14_lr_coefficients.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot saved: plots/14_lr_coefficients.png")

# Print top 5 features from Random Forest
print("\n🏆 Top 5 Most Important Features (Random Forest):")
top5 = rf_importance.sort_values('importance', ascending=False).head(5)
for i, row in top5.iterrows():
    print(f"   {row['feature']}: {row['importance']:.4f}")

print()


# =============================================================================
# SECTION 7: CROSS-VALIDATION ANALYSIS
# =============================================================================
print("🔄 SECTION 7: Cross-Validation Analysis (5-Fold)")
print("-" * 60)

for name, model in models.items():
    if name == 'Logistic Regression':
        cv_scores = cross_val_score(model, X_train_scaled, y_train,
                                     cv=5, scoring='f1', n_jobs=-1)
    else:
        cv_scores = cross_val_score(model, X_train, y_train,
                                     cv=5, scoring='f1', n_jobs=-1)
    print(f"  {name}:")
    print(f"    CV F1 Scores: {cv_scores.round(4)}")
    print(f"    Mean F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}\n")


# =============================================================================
# SECTION 8: SAVE THE BEST MODEL
# =============================================================================
print("💾 SECTION 8: Saving the Best Model & Artifacts")
print("-" * 60)

os.makedirs('model', exist_ok=True)

# Save best model
best_model = models[best_model_name]
joblib.dump(best_model, 'model/best_churn_model.pkl')
print(f"✅ Best model ({best_model_name}) saved to: model/best_churn_model.pkl")

# Save scaler (needed for Logistic Regression)
joblib.dump(scaler, 'model/scaler.pkl')
print("✅ Scaler saved to: model/scaler.pkl")

# Save label encoders
joblib.dump(label_encoders, 'model/label_encoders.pkl')
print("✅ Label encoders saved to: model/label_encoders.pkl")

# Save feature names
joblib.dump(list(X.columns), 'model/feature_names.pkl')
print("✅ Feature names saved to: model/feature_names.pkl")

# Save comparison results
comparison_df.to_csv('model/model_comparison.csv')
print("✅ Model comparison saved to: model/model_comparison.csv")

print()


# =============================================================================
# SECTION 9: PREDICTION ON NEW DATA
# =============================================================================
print("🔮 SECTION 9: Making Predictions on New Customer Data")
print("-" * 60)

def predict_churn(new_data_dict, model, scaler, label_encoders, feature_names):
    """
    Predict churn for a new customer.
    
    Parameters:
        new_data_dict: Dictionary with customer details
        model: Trained model
        scaler: Fitted scaler
        label_encoders: Dictionary of label encoders
        feature_names: List of feature column names
    
    Returns:
        prediction (0/1), probability of churn
    """
    # Create DataFrame
    df_new = pd.DataFrame([new_data_dict])

    # Encode categorical columns
    for col, le in label_encoders.items():
        if col in df_new.columns:
            df_new[col] = le.transform(df_new[col])

    # Calculate derived features
    df_new['avg_charge_per_feature'] = (
        df_new['monthly_charges'] / df_new['features_used']
    ).round(2)
    df_new['tenure_years'] = (df_new['tenure_months'] / 12).round(1)

    # Ensure correct feature order
    df_new = df_new[feature_names]

    # Scale if Logistic Regression
    if isinstance(model, LogisticRegression):
        df_new_scaled = scaler.transform(df_new)
        prediction = model.predict(df_new_scaled)[0]
        probability = model.predict_proba(df_new_scaled)[0][1]
    else:
        prediction = model.predict(df_new)[0]
        probability = model.predict_proba(df_new)[0][1]

    return prediction, probability


# Example new customers
new_customers = [
    {
        'age': 35,
        'gender': 'Female',
        'income': 62000,
        'tenure_months': 4,
        'contract_type': 'Month-to-month',
        'payment_method': 'Electronic check',
        'monthly_usage_hours': 8.5,
        'login_frequency': 3,
        'features_used': 3,
        'avg_session_duration_min': 5.2,
        'support_tickets': 7,
        'satisfaction_score': 3,
        'complaints': 6,
        'monthly_charges': 110.50,
        'total_charges': 442.00
    },
    {
        'age': 52,
        'gender': 'Male',
        'income': 85000,
        'tenure_months': 60,
        'contract_type': 'Two year',
        'payment_method': 'Credit card',
        'monthly_usage_hours': 55.0,
        'login_frequency': 25,
        'features_used': 15,
        'avg_session_duration_min': 28.5,
        'support_tickets': 1,
        'satisfaction_score': 9,
        'complaints': 0,
        'monthly_charges': 45.00,
        'total_charges': 2700.00
    },
    {
        'age': 28,
        'gender': 'Male',
        'income': 40000,
        'tenure_months': 12,
        'contract_type': 'One year',
        'payment_method': 'Bank transfer',
        'monthly_usage_hours': 20.0,
        'login_frequency': 10,
        'features_used': 8,
        'avg_session_duration_min': 15.0,
        'support_tickets': 2,
        'satisfaction_score': 6,
        'complaints': 1,
        'monthly_charges': 65.00,
        'total_charges': 780.00
    }
]

feature_names = joblib.load('model/feature_names.pkl')

for i, customer in enumerate(new_customers, 1):
    pred, prob = predict_churn(
        customer, best_model, scaler, label_encoders, feature_names
    )
    status = "🔴 CHURN" if pred == 1 else "🟢 STAY"
    print(f"\n  Customer {i}:")
    print(f"    Age: {customer['age']}, Gender: {customer['gender']}")
    print(f"    Tenure: {customer['tenure_months']} months, "
          f"Contract: {customer['contract_type']}")
    print(f"    Usage: {customer['monthly_usage_hours']} hrs/mo, "
          f"Satisfaction: {customer['satisfaction_score']}/10")
    print(f"    Monthly Charges: ${customer['monthly_charges']:.2f}")
    print(f"    ➡️  Prediction: {status} (Churn Probability: {prob:.2%})")

print()


# =============================================================================
# SECTION 10: BATCH PREDICTION FROM CSV
# =============================================================================
print("📁 SECTION 10: Batch Prediction Demo")
print("-" * 60)

# Create a sample batch of new customers
batch_data = []
for i in range(10):
    batch_data.append({
        'age': np.random.randint(20, 65),
        'gender': np.random.choice(['Male', 'Female']),
        'income': np.random.randint(25000, 120000),
        'tenure_months': np.random.randint(1, 60),
        'contract_type': np.random.choice(
            ['Month-to-month', 'One year', 'Two year']),
        'payment_method': np.random.choice(
            ['Electronic check', 'Credit card', 'Bank transfer', 'Mailed check']),
        'monthly_usage_hours': round(np.random.exponential(30), 1),
        'login_frequency': np.random.randint(2, 40),
        'features_used': np.random.randint(2, 18),
        'avg_session_duration_min': round(np.random.exponential(12), 1),
        'support_tickets': np.random.randint(0, 10),
        'satisfaction_score': np.random.randint(1, 11),
        'complaints': np.random.randint(0, 8),
        'monthly_charges': round(np.random.uniform(20, 140), 2),
        'total_charges': round(np.random.uniform(50, 5000), 2)
    })

batch_df = pd.DataFrame(batch_data)
batch_df.to_csv('data/batch_new_customers.csv', index=False)
print("  Saved batch data to: data/batch_new_customers.csv")

# Predict for batch
predictions = []
for _, row in batch_df.iterrows():
    pred, prob = predict_churn(
        row.to_dict(), best_model, scaler, label_encoders, feature_names
    )
    predictions.append({
        'age': row['age'],
        'tenure_months': row['tenure_months'],
        'contract_type': row['contract_type'],
        'satisfaction_score': row['satisfaction_score'],
        'monthly_charges': row['monthly_charges'],
        'predicted_churn': pred,
        'churn_probability': round(prob, 4),
        'risk_level': 'High' if prob > 0.7 else ('Medium' if prob > 0.4 else 'Low')
    })

pred_df = pd.DataFrame(predictions)
pred_df.to_csv('data/batch_predictions.csv', index=False)
print("\n  Batch Predictions:")
print(pred_df.to_string(index=False))
print(f"\n  ✅ Predictions saved to: data/batch_predictions.csv")
print()


# =============================================================================
# SECTION 11: RISK SEGMENTATION
# =============================================================================
print("🎯 SECTION 11: Customer Risk Segmentation")
print("-" * 60)

# Predict probabilities for entire test set
if isinstance(best_model, LogisticRegression):
    all_probs = best_model.predict_proba(X_test_scaled)[:, 1]
else:
    all_probs = best_model.predict_proba(X_test)[:, 1]

# Segment customers
risk_segments = pd.DataFrame({
    'churn_probability': all_probs,
    'actual_churn': y_test.values
})
risk_segments['risk_level'] = pd.cut(
    risk_segments['churn_probability'],
    bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
    labels=['Very Low', 'Low', 'Medium', 'High', 'Very High']
)

print("\n  Risk Segmentation Summary:")
seg_summary = risk_segments.groupby('risk_level').agg(
    count=('churn_probability', 'size'),
    actual_churn_rate=('actual_churn', 'mean'),
    avg_probability=('churn_probability', 'mean')
).round(4)
print(seg_summary.to_string())

# Plot risk distribution
fig, ax = plt.subplots(figsize=(10, 6))
risk_counts = risk_segments['risk_level'].value_counts().sort_index()
colors_risk = ['#2ecc71', '#82e0aa', '#f9e79f', '#f0b27a', '#e74c3c']
ax.bar(risk_counts.index.astype(str), risk_counts.values,
       color=colors_risk, edgecolor='black')
ax.set_title('Customer Risk Segmentation')
ax.set_xlabel('Risk Level')
ax.set_ylabel('Number of Customers')
for i, v in enumerate(risk_counts.values):
    ax.text(i, v + 5, str(v), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('plots/15_risk_segmentation.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Plot saved: plots/15_risk_segmentation.png")
print()


# =============================================================================
# SECTION 12: SUMMARY & RECOMMENDATIONS
# =============================================================================
print("=" * 70)
print("📋 PROJECT SUMMARY")
print("=" * 70)

print(f"""
  📊 Dataset: {df.shape[0]} customers, {df.shape[1]-1} features
  📈 Churn Rate: {df['churn'].mean():.2%}
  
  🏆 Best Model: {best_model_name}
     - Accuracy:  {model_results[best_model_name]['accuracy']:.4f}
     - Precision: {model_results[best_model_name]['precision']:.4f}
     - Recall:    {model_results[best_model_name]['recall']:.4f}
     - F1 Score:  {model_results[best_model_name]['f1']:.4f}
     - ROC-AUC:   {model_results[best_model_name]['roc_auc']:.4f}

  🔑 Top Churn Drivers:
""")

top_features = rf_importance.sort_values('importance', ascending=False).head(5)
for idx, (_, row) in enumerate(top_features.iterrows(), 1):
    print(f"     {idx}. {row['feature']} (importance: {row['importance']:.4f})")

print(f"""
  💡 Business Recommendations:
     1. Focus on customers with < 6 months tenure (early engagement programs)
     2. Incentivize longer contract commitments (discounts for annual plans)
     3. Monitor low-usage customers and trigger re-engagement campaigns
     4. Improve satisfaction scores through proactive support
     5. Address high support ticket customers with dedicated account managers
     6. Consider pricing adjustments for high-charge, low-feature customers

  📁 Generated Files:
     - data/customer_data.csv          (full dataset)
     - data/batch_new_customers.csv    (sample batch input)
     - data/batch_predictions.csv      (batch predictions)
     - model/best_churn_model.pkl      (trained model)
     - model/scaler.pkl                (feature scaler)
     - model/label_encoders.pkl        (categorical encoders)
     - model/feature_names.pkl         (feature column names)
     - model/model_comparison.csv      (model comparison table)
     - plots/*.png                     (15 visualization plots)
""")

print("=" * 70)
print("  ✅ PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 70)