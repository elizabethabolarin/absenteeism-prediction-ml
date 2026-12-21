# Workplace Absenteeism Prediction

A beginner, end-to-end data science project that predicts how many hours an employee is likely to be absent from work, using the **Absenteeism at Work** dataset from the UCI Machine Learning Repository.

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
5. **Target transformation** — `Absenteeism time in hours` is heavily right-skewed with extreme outliers, which was initially producing poor R² scores and a large gap between RMSE and MAE. Every model is trained on `log(hours + 1)` instead of the raw value, with predictions converted back to real hours (`exp(x) - 1`, clipped at 0) before any metric is calculated.
6. **Modeling** — four regression models trained and compared on an identical train/test split.
7. **Hyperparameter tuning** — the Random Forest Regressor tuned with `GridSearchCV` (5-fold cross-validation) over `n_estimators`, `max_depth`, and `min_samples_leaf`.
8. **Evaluation** — every model scored with MAE, MSE, RMSE and R², all in real hours.
9. **Interpretation & error analysis** — feature importance, actual-vs-predicted plot, residual analysis, and a look at the worst-predicted cases.
10. **Business recommendations** — five recommendations for management, tied directly to the findings, plus dataset/model limitations.

## Models Tested

| Model | Notes |
|---|---|
| Linear Regression | Simple baseline |
| Decision Tree Regressor | Single tree |
| Random Forest Regressor | Ensemble of trees (also hyperparameter-tuned) |
| Gradient Boosting Regressor | Sequential, error-correcting trees |

## Final Result

The final model selected was the **untuned Random Forest Regressor**, chosen because it had the lowest RMSE and highest R² on the test set among all five candidates (the 4 base models plus the tuned Random Forest) — it even outperformed its own hyperparameter-tuned version on this test split.

| Metric | Value |
|---|---|
| MAE | 3.02 hours |
| MSE | 38.59 |
| RMSE | 6.21 hours |
| R² | 0.35 |

**Note on the log-transform fix:** An earlier version of this project trained models directly on the raw, heavily right-skewed `Absenteeism time in hours`, which produced R² scores near zero or negative and an RMSE noticeably larger than MAE — a classic sign of a few extreme outliers dominating the squared-error metrics. Training every model on `log(hours + 1)` instead (converting predictions back to real hours before scoring) fixed this: R² for three of the four models moved from negative to positive, and both MAE and RMSE dropped substantially. A single Decision Tree is the exception — it became markedly *less* reliable under the log transform, which highlights how unstable a single tree can be on a small (706-row) dataset compared to the ensemble methods (Random Forest, Gradient Boosting).

## How to Run the Notebook

The easiest way to run this notebook is in **Google Colab** — no installation required.

1. Go to [Google Colab](https://colab.research.google.com).
2. Click **File → Open notebook**, then select the **GitHub** tab.
3. Paste this repository's URL and open `Workplace_Absenteeism_Prediction.ipynb`.
4. Before running the cells, upload `Absenteeism_at_work.csv` into the Colab session using the file icon on the left sidebar (Colab doesn't automatically see files sitting in the GitHub repo — only the notebook itself gets opened).
5. Run all cells from top to bottom (`Runtime → Run all`). All the required libraries (pandas, numpy, matplotlib, seaborn, scikit-learn) are already installed in Colab, so no `pip install` step is needed.

## Repository Contents

- `Workplace_Absenteeism_Prediction.ipynb` — the full analysis notebook
- `Absenteeism_at_work.csv` — the dataset used
- `README.md` — this file

## Limitations

- The dataset comes from a single courier company in Brazil with only 740 records from 36 employees, so findings may not generalize to other companies or industries.
- Even after fixing the skewed-target issue with a log transformation, the final model only explains about 35% of the variation (R² = 0.35) in absenteeism hours, and still underpredicts the small number of extreme, long absences — a real limitation of the available data, not of the modeling approach.

## Author

Elizabeth Abolarin
