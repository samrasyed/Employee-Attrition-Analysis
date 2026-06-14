# Employee Attrition Analysis & Prediction

A data analytics and machine learning project to analyze employee attrition patterns and predict which employees are likely to leave, using the IBM HR Analytics dataset.

## What This Project Does

- **Exploratory Data Analysis** — visualizes attrition by department, age, income, overtime, and satisfaction scores
- **Attrition Driver Analysis** — identifies key factors like business travel, marital status, and tenure
- **ML Models** — trains and compares Logistic Regression, Random Forest, and Gradient Boosting
- **Model Evaluation** — ROC curves, confusion matrix, and feature importance plots
- **Business Insights** — actionable HR recommendations based on findings

## Dataset

IBM HR Analytics Employee Attrition dataset — 1,470 employees × 35 features including demographics, job role, compensation, satisfaction scores, and work-life balance.

## Output Charts

| File | Description |
|---|---|
| `1_eda_overview.png` | Attrition split, dept rates, age & income distribution |
| `2_drivers.png` | Business travel, marital status, tenure impact |
| `3_model_evaluation.png` | ROC curves, confusion matrix, feature importance |
| `4_correlation.png` | Full feature correlation heatmap |

## Installation

1. Clone the repository:
```sh
   git clone https://github.com/YOUR_USERNAME/Employee-Attrition-Analysis
   cd Employee-Attrition-Analysis
```

2. Install dependencies:
```sh
   pip install pandas numpy matplotlib seaborn scikit-learn plotly
```

3. Place the dataset CSV in the `Acme_Attrition Data/` folder.

4. Run the analysis:
```sh
   python analysis.py
```

## Key Findings

- Employees working overtime leave at nearly **2× the rate** of those who don't
- Attrition is highest in the **first 1–3 years** of tenure
- **Single employees** and **frequent business travelers** are highest risk groups
- Best ML model achieved **AUC = 0.59** on held-out test data

## Libraries Used

`pandas` · `numpy` · `matplotlib` · `seaborn` · `scikit-learn` · `plotly`

## License

MIT License — see [LICENSE](LICENSE) for details.
