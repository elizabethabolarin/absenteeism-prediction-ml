# Workplace Absenteeism Prediction

An end-to-end data science project that predicts how many hours an employee is likely to be absent from work, using the **Absenteeism at Work** dataset from the UCI Machine Learning Repository.

## Project Overview

A company is experiencing frequent employee absenteeism and wants to understand which factors are associated with it and whether those hours can be predicted in advance. This project explores the data, engineers a few new features, and trains and compares several regression models to estimate `Absenteeism time in hours` for an employee.

This is a supervised **regression** problem.

## Dataset

- **Source:** [Absenteeism at Work — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/445/absenteeism+at+work)
- **Records:** 740 observations (706 after removing 34 exact duplicate rows) from a courier company in Brazil
- **Features:** 19 workplace, demographic, lifestyle and commuting variables
- **Target:** `Absenteeism time in hours`
- The dataset is included in this repository as `Absenteeism_at_work.csv` (converted from the original `.xls` file) since the UCI repository permits redistribution of this dataset for research and educational use.

## Methodology

1. **Data quality checks** — checked for missing values, duplicate rows (34 found and removed), invalid category codes, and impossible numeric values.
2. **Exploratory Data Analysis (EDA)** — univariate and multivariate visualizations, correlation analysis, and a written interpretation after every chart.
3. **Feature engineering** — four new features created and justified:
   - `Reason_Group` — the 28 detailed reason-for-absence codes grouped into 5 business-friendly categories.
   - `Age_Group` — age bucketed into career-stage bands.
   - `BMI_Category` — Body Mass Index classified using standard WHO bands.
   - `Workload_Level` — daily workload split into Low / Medium / High.
4. **Preprocessing** — categorical columns one-hot encoded; numeric columns scaled with `StandardScaler` fit only on the training set to avoid data leakage; 80/20 train/test split with `random_state=42`.
5. **Modeling** — four regression models trained and compared on an identical train/test split.
6. **Hyperparameter tuning** — the Random Forest Regressor tuned with `GridSearchCV` (5-fold cross-validation) over `n_estimators`, `max_depth`, and `min_samples_leaf`.
7. **Evaluation** — every model scored with MAE, MSE, RMSE and R².
8. **Interpretation & error analysis** — feature importance, actual-vs-predicted plot, residual analysis, and a look at the worst-predicted cases.
9. **Business recommendations** — five recommendations for management, tied directly to the findings, plus dataset/model limitations.

## Models Tested

| Model | Notes |
|---|---|
| Linear Regression | Simple baseline |
| Decision Tree Regressor | Single tree |
| Random Forest Regressor | Ensemble of trees (also hyperparameter-tuned) |
| Gradient Boosting Regressor | Sequential, error-correcting trees |

## Final Result

The final model selected was **Random Forest Regressor (tuned)**, chosen because it had the lowest RMSE on the test set among all candidates.

| Metric | Value |
|---|---|
| MAE | 4.29 hours |
| MSE | 60.08 |
| RMSE | 7.75 hours |
| R² | -0.01 |

**Note on R²:** R² stays close to zero for every model tested in this project. This is not a bug — it is a direct consequence of the dataset being small (706 rows) and the target variable being heavily skewed with a handful of extreme outliers (absences of 40–120 hours). Even a naive "always predict the average" baseline scores a negative R² on this test split. MAE and RMSE, expressed directly in hours, are the more stable and practically useful metrics here, and are what the final model was actually selected on.

## How to Run the Notebook

Quick View (No Setup Needed)

Just want to see the analysis? Click on `Workplace_Absenteeism_Prediction.ipynb` above — GitHub renders the notebook directly in your browser, with all charts and results already visible. No installation required.

Want to actually run the code yourself without installing anything locally? Open it in Google Colab:

1. Go to [Google Colab](https://colab.research.google.com).
2. Click **File → Open notebook → GitHub** tab.
3. Paste this repository's URL and open `Workplace_Absenteeism_Prediction.ipynb`.
4. Upload `Absenteeism_at_work.csv` using the file icon on the left sidebar before running the cells, since Colab doesn't automatically see files from the GitHub repo.

## Repository Contents

- `Workplace_Absenteeism_Prediction.ipynb` — the full analysis notebook
- `Absenteeism_at_work.csv` — the dataset used
- `README.md` — this file

## Limitations

- The dataset comes from a single courier company in Brazil with only 740 records from 36 employees, so findings may not generalize to other companies or industries.
- The target variable has extreme outliers that are difficult for any model trained on this amount of data to predict precisely, which keeps R² low even for the best-performing model.

## Author

Elizabeth Abolarin
