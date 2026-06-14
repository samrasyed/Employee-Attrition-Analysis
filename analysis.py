"""
====================================================
 Employee Attrition Analysis & Prediction Project
 Dataset: IBM HR Analytics Employee Attrition
====================================================
Sections:
  1. Data Loading & Overview
  2. Exploratory Data Analysis (EDA)
  3. Key Attrition Drivers
  4. Machine Learning: Predict Attrition
  5. Feature Importance
  6. Business Insights Summary
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay)
import warnings
warnings.filterwarnings('ignore')

# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0f1117',
    'axes.facecolor':   '#1a1d27',
    'axes.edgecolor':   '#2d3250',
    'axes.labelcolor':  '#c9d1d9',
    'xtick.color':      '#8b949e',
    'ytick.color':      '#8b949e',
    'text.color':       '#c9d1d9',
    'grid.color':       '#2d3250',
    'grid.linestyle':   '--',
    'figure.dpi':       130,
    'font.family':      'DejaVu Sans',
})
PINK   = '#e63946'
TEAL   = '#06d6a0'
PURPLE = '#7b2d8b'
GOLD   = '#f4a261'
BLUE   = '#457b9d'


# ── 1. LOAD DATA ───────────────────────────────────────────────────────────────
print("=" * 60)
print("  EMPLOYEE ATTRITION ANALYSIS")
print("=" * 60)

df = pd.read_csv(r'Acme_Attrition Data\WA_Fn-UseC_-HR-Employee-Attrition.csv')

print(f"\n📦 Dataset shape   : {df.shape[0]} employees × {df.shape[1]} features")
print(f"🚨 Attrition rate  : {(df['Attrition']=='Yes').mean()*100:.1f}%")
print(f"🔍 Missing values  : {df.isnull().sum().sum()}")
print(f"\n--- Sample ---")
print(df.head(3).to_string())

# Drop constant columns
df.drop(columns=['EmployeeCount', 'Over18', 'StandardHours'], inplace=True)

# Binary target
df['Attrition_Num'] = (df['Attrition'] == 'Yes').astype(int)


# ── 2. EDA PLOTS ───────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Employee Attrition — EDA Overview', fontsize=18, fontweight='bold',
             color='white', y=1.01)
fig.patch.set_facecolor('#0f1117')

# 2a. Overall attrition pie
ax = axes[0, 0]
counts = df['Attrition'].value_counts()
ax.pie(counts, labels=counts.index, autopct='%1.1f%%',
       colors=[TEAL, PINK], startangle=90,
       textprops={'color': 'white', 'fontsize': 13},
       wedgeprops={'edgecolor': '#0f1117', 'linewidth': 2})
ax.set_title('Overall Attrition Split', color='white', fontweight='bold')

# 2b. Attrition by Department
ax = axes[0, 1]
dept_attr = df.groupby('Department')['Attrition_Num'].mean() * 100
bars = ax.barh(dept_attr.index, dept_attr.values, color=[PINK, TEAL, GOLD])
ax.set_xlabel('Attrition Rate (%)')
ax.set_title('Attrition Rate by Department', color='white', fontweight='bold')
for bar, val in zip(bars, dept_attr.values):
    ax.text(val + 0.3, bar.get_y() + bar.get_height()/2,
            f'{val:.1f}%', va='center', color='white', fontsize=10)
ax.grid(axis='x')

# 2c. Age distribution
ax = axes[0, 2]
ax.hist(df[df['Attrition']=='No']['Age'],  bins=20, alpha=0.7, color=TEAL,  label='Stayed')
ax.hist(df[df['Attrition']=='Yes']['Age'], bins=20, alpha=0.7, color=PINK, label='Left')
ax.set_xlabel('Age')
ax.set_title('Age Distribution by Attrition', color='white', fontweight='bold')
ax.legend(facecolor='#1a1d27', labelcolor='white')
ax.grid(axis='y')

# 2d. Monthly Income box
ax = axes[1, 0]
data_stay = df[df['Attrition']=='No']['MonthlyIncome']
data_left = df[df['Attrition']=='Yes']['MonthlyIncome']
bp = ax.boxplot([data_stay, data_left], patch_artist=True,
                labels=['Stayed', 'Left'],
                medianprops={'color': 'white', 'linewidth': 2})
bp['boxes'][0].set_facecolor(TEAL)
bp['boxes'][1].set_facecolor(PINK)
for w in bp['whiskers'] + bp['caps'] + bp['fliers']:
    w.set(color='#8b949e')
ax.set_ylabel('Monthly Income ($)')
ax.set_title('Income vs Attrition', color='white', fontweight='bold')
ax.grid(axis='y')

# 2e. OverTime effect
ax = axes[1, 1]
ot = df.groupby(['OverTime', 'Attrition']).size().unstack()
ot_pct = ot.div(ot.sum(axis=1), axis=0) * 100
ot_pct.plot(kind='bar', ax=ax, color=[TEAL, PINK], edgecolor='#0f1117', width=0.6)
ax.set_xlabel('OverTime')
ax.set_title('Attrition % by OverTime Status', color='white', fontweight='bold')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.legend(['Stayed', 'Left'], facecolor='#1a1d27', labelcolor='white')
ax.grid(axis='y')
ax.set_ylabel('Percentage (%)')

# 2f. Job Satisfaction heatmap
ax = axes[1, 2]
pivot = df.pivot_table(values='Attrition_Num', index='JobSatisfaction',
                       columns='WorkLifeBalance', aggfunc='mean') * 100
sns.heatmap(pivot, ax=ax, cmap='RdYlGn_r', annot=True, fmt='.1f',
            linewidths=0.5, linecolor='#0f1117',
            cbar_kws={'label': 'Attrition %'})
ax.set_title('Attrition% by Job Sat × Work-Life Balance', color='white', fontweight='bold')

plt.tight_layout()
plt.savefig('1_eda_overview.png', bbox_inches='tight', facecolor='#0f1117')
print("\n✅ Saved: 1_eda_overview.png")
plt.close()


# ── 3. KEY ATTRITION DRIVERS ───────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Key Attrition Drivers', fontsize=16, fontweight='bold', color='white')
fig.patch.set_facecolor('#0f1117')

# Business Travel
ax = axes[0]
bt = df.groupby('BusinessTravel')['Attrition_Num'].mean() * 100
order = bt.sort_values(ascending=False).index
colors_bt = [PINK, GOLD, TEAL]
bars = ax.bar(order, bt[order].values, color=colors_bt, edgecolor='#0f1117', width=0.5)
ax.set_title('Business Travel Impact', color='white', fontweight='bold')
ax.set_ylabel('Attrition Rate (%)')
for bar, val in zip(bars, bt[order].values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.3, f'{val:.1f}%',
            ha='center', color='white', fontsize=11)
ax.grid(axis='y')

# Marital Status
ax = axes[1]
ms = df.groupby('MaritalStatus')['Attrition_Num'].mean() * 100
bars = ax.bar(ms.index, ms.values, color=[TEAL, GOLD, PINK], edgecolor='#0f1117', width=0.5)
ax.set_title('Marital Status Impact', color='white', fontweight='bold')
ax.set_ylabel('Attrition Rate (%)')
for bar, val in zip(bars, ms.values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.3, f'{val:.1f}%',
            ha='center', color='white', fontsize=11)
ax.grid(axis='y')

# Years at Company
ax = axes[2]
df['TenureBucket'] = pd.cut(df['YearsAtCompany'],
                            bins=[-1, 1, 3, 5, 10, 100],
                            labels=['0-1yr', '1-3yr', '3-5yr', '5-10yr', '10+yr'])
tb = df.groupby('TenureBucket')['Attrition_Num'].mean() * 100
bars = ax.bar(tb.index.astype(str), tb.values,
              color=plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(tb))),
              edgecolor='#0f1117', width=0.6)
ax.set_title('Tenure vs Attrition', color='white', fontweight='bold')
ax.set_ylabel('Attrition Rate (%)')
for bar, val in zip(bars, tb.values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.3, f'{val:.1f}%',
            ha='center', color='white', fontsize=11)
ax.grid(axis='y')

plt.tight_layout()
plt.savefig('2_drivers.png', bbox_inches='tight', facecolor='#0f1117')
print("✅ Saved: 2_drivers.png")
plt.close()


# ── 4. MACHINE LEARNING MODEL ──────────────────────────────────────────────────
print("\n" + "="*60)
print("  ML: ATTRITION PREDICTION")
print("="*60)

# Encode categoricals
df_ml = df.drop(columns=['Attrition', 'TenureBucket'])
le = LabelEncoder()
for col in df_ml.select_dtypes('object').columns:
    df_ml[col] = le.fit_transform(df_ml[col])

X = df_ml.drop('Attrition_Num', axis=1)
y = df_ml['Attrition_Num']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced'),
    'Random Forest':       RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=200, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train_s, y_train)
    y_pred  = model.predict(X_test_s)
    y_prob  = model.predict_proba(X_test_s)[:, 1]
    auc     = roc_auc_score(y_test, y_prob)
    report  = classification_report(y_test, y_pred, output_dict=True)
    results[name] = {'model': model, 'auc': auc,
                     'f1': report['1']['f1-score'],
                     'prec': report['1']['precision'],
                     'rec': report['1']['recall'],
                     'y_prob': y_prob, 'y_pred': y_pred}
    print(f"\n  {name}")
    print(f"    AUC  : {auc:.3f}  |  F1(Attrition): {report['1']['f1-score']:.3f}")
    print(f"    Prec : {report['1']['precision']:.3f}  |  Recall: {report['1']['recall']:.3f}")

best_name = max(results, key=lambda k: results[k]['auc'])
best      = results[best_name]
print(f"\n🏆 Best model: {best_name} (AUC={best['auc']:.3f})")


# ── 5. MODEL EVALUATION PLOTS ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle(f'Model Evaluation — {best_name}', fontsize=16,
             fontweight='bold', color='white')
fig.patch.set_facecolor('#0f1117')

# ROC curves (all models)
ax = axes[0]
palette = [PINK, TEAL, GOLD]
for (name, res), col in zip(results.items(), palette):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    ax.plot(fpr, tpr, color=col, lw=2, label=f"{name} (AUC={res['auc']:.2f})")
ax.plot([0,1],[0,1], 'w--', lw=1)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves', color='white', fontweight='bold')
ax.legend(facecolor='#1a1d27', labelcolor='white', fontsize=8)
ax.grid()

# Confusion Matrix
ax = axes[1]
cm = confusion_matrix(y_test, best['y_pred'])
disp = ConfusionMatrixDisplay(cm, display_labels=['Stayed', 'Left'])
disp.plot(ax=ax, colorbar=False, cmap='Blues')
ax.set_title(f'Confusion Matrix\n{best_name}', color='white', fontweight='bold')
ax.set_facecolor('#1a1d27')

# Feature Importance (Random Forest)
ax = axes[2]
rf = results['Random Forest']['model']
importances = pd.Series(rf.feature_importances_, index=X.columns)
top15 = importances.nlargest(15).sort_values()
colors_fi = [PINK if v > top15.quantile(0.7) else TEAL for v in top15.values]
top15.plot(kind='barh', ax=ax, color=colors_fi, edgecolor='#0f1117')
ax.set_title('Top 15 Feature Importances\n(Random Forest)', color='white', fontweight='bold')
ax.set_xlabel('Importance Score')
ax.grid(axis='x')

plt.tight_layout()
plt.savefig('3_model_evaluation.png', bbox_inches='tight', facecolor='#0f1117')
print("✅ Saved: 3_model_evaluation.png")
plt.close()


# ── 6. CORRELATION HEATMAP ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 10))
fig.patch.set_facecolor('#0f1117')
ax.set_facecolor('#1a1d27')

num_cols = df_ml.select_dtypes(include=np.number).columns.tolist()
corr = df_ml[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=ax, cmap='coolwarm', center=0,
            annot=False, linewidths=0.3, linecolor='#0f1117',
            cbar_kws={'shrink': 0.8})
ax.set_title('Feature Correlation Matrix', color='white', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('4_correlation.png', bbox_inches='tight', facecolor='#0f1117')
print("✅ Saved: 4_correlation.png")
plt.close()


# ── 7. BUSINESS SUMMARY ────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  BUSINESS INSIGHTS")
print("="*60)

attr_rate = df['Attrition_Num'].mean() * 100
high_risk_ot = df[df['OverTime']=='Yes']['Attrition_Num'].mean() * 100
low_risk_ot  = df[df['OverTime']=='No']['Attrition_Num'].mean() * 100
young_attr   = df[df['Age'] < 30]['Attrition_Num'].mean() * 100

print(f"""
📊 Overall attrition rate          : {attr_rate:.1f}%
⏰ Attrition w/ OverTime (Yes)     : {high_risk_ot:.1f}%  ← HIGH RISK
⏰ Attrition w/ OverTime (No)      : {low_risk_ot:.1f}%
🧑 Attrition rate for under-30s    : {young_attr:.1f}%
🏆 Best ML model                   : {best_name} (AUC = {best['auc']:.3f})

🔑 Top risk factors (from RF model):
{importances.nlargest(5).to_string()}

💡 Recommendations:
  1. Address overtime burnout — employees working OT leave at {high_risk_ot:.0f}% rate
  2. Invest in early-tenure retention (0–3 years = highest churn window)
  3. Single employees churn more — consider benefits tailored to life stage
  4. Frequent business travelers need better work-life support
  5. Use the ML model to score employees and intervene early
""")

print("=" * 60)
print("  ALL DONE! Check the 4 PNG files in your folder.")
print("=" * 60)