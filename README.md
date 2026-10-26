# Global-Air-Pollution-AQI-Prediction-Using-Linear-Regression-and-Regularization

A machine learning project to predict Air Quality Index (AQI) from pollutant sub-indices (CO, Ozone, NO2, PM2.5), covering the full regression workflow — from exploratory analysis and preprocessing through model comparison, regularization, and validation.

## Objective

To develop and evaluate univariate and multivariate linear regression models to predict AQI, and analyze how different features and preprocessing choices affect prediction accuracy.

## Dataset

Global air pollution data with per-city pollutant AQI sub-indices (CO, Ozone, NO2, PM2.5) and an overall AQI Value / AQI Category.
https://www.kaggle.com/datasets/sazidthe1/global-air-pollution-data

## Project Structure

```Global-Air-Pollution-AQI-Prediction-Using-Linear-Regression-and-Regularization/
├── Univariate Linear Regression/
│   ├── Exploratory_Data_Analysis.ipynb
│   ├── Variable_Selection_for_Univariate_Regression.ipynb
│   ├── Univariate_Linear_Regression.ipynb
│   ├── Univariate_Regression_Robust_Scaling.ipynb
│   └── Outlier_Analysis.ipynb
│
└── Multivariate Linear Regression/
    ├── One_Hot_Encoding_.ipynb
    ├── Mutual_Information_score.ipynb
    ├── Regularisation.ipynb
    └── Cross_Validation.ipynb
    └── Hyperparameter_Tuning.ipynb
```

**Univariate Linear Regression** — builds the single-feature story (PM2.5 → AQI): explore the data, treat outliers, select the best feature, fit the model, test scaling.

| Notebook | Covers |
|---|---|
| `Exploratory_Data_Analysis.ipynb` | Initial data exploration, distribution checks, skewness analysis |
| `Variable_Selection_for_Univariate_Regression.ipynb` | Correlation-based feature selection |
| `Univariate_Linear_Regression.ipynb` | Baseline PM2.5 → AQI model, regression equation, MAE/MSE/RMSE/R², residual analysis |
| `Univariate_Regression_Robust_Scaling.ipynb` | Effect of RobustScaler on the univariate model (R² unchanged, since single-feature linear regression is scale-invariant) |
| `Outlier_Analysis.ipynb` | IQR, 3-Sigma, and Winsorization outlier treatments, compared by regression performance |



**Multivariate Linear Regression** — extends to all pollutant features, with encoding, feature relevance checks, regularized models, and validation.

| Notebook | Covers |
|---|---|
| `One_Hot_Encoding_.ipynb` | Encoding the  Category column for use in numeric analysis |
| `Mutual_Information_score.ipynb` | Non-linear feature relevance via Mutual Information |
| `Regularisation.ipynb` | Multivariate Lasso, Ridge, and Elastic Net regression, compared |
| `Cross_Validation.ipynb` | K-Fold cross-validation for model stability |
| `Hyperparameter_Tuning.ipynb` | OLS baseline and GridSearchCV tuning of α (and l1_ratio) for Lasso, Ridge and Elastic Net |

## Key Findings

### Univariate Linear Regression

**Exploratory Analysis**
- CO and NO2 AQI values are "Good" in most of cities, so they carry little predictive signal on their own.
- Most pollutant columns are right-skewed (mean > median > mode), so median is a more robust summary statistic than mean.
- Significant outliers are present across the dataset. Because high-pollution values are genuine observations rather than errors, they were kept rather than removed.

**Feature Selection**
- **PM2.5 AQI Value** is by far the strongest single predictor of overall AQI, with a correlation of **0.9843** — a near-linear relationship.
- AQI Category was excluded because it is a direct re-label of the target and adds no new information.

**Baseline Model** (PM2.5 → AQI, no outlier treatment, no scaling)

| Metric | Value |
|---|---|
| MAE | 5.62 |
| MSE | 97.55 |
| RMSE | 9.88 |
| R² | 0.9694 |

- The model explains about 97% of the variance in AQI using PM2.5 alone, with an average error of roughly 5.6 AQI points.
- The residuals are not centred around zero and their distribution is right-skewed, so a single feature does not fully capture AQI.

  
**Scaling**
- Robust Scaling was tested to handle outlier sensitivity; it did not meaningfully change R² for this single-feature model, though it remains best practice heading into the multivariate, regularized models.

**Outlier Treatment** (PM2.5 → AQI)

| Technique | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| No treatment (baseline) | 5.62 | 97.55 | 9.88 | 0.969 |
| IQR | 5.64 | 121.79 | 11.04 | 0.962 |
| 3-Sigma | 5.26 | 104.38 | 10.22 | 0.967 |
| Winsorization | 8.88 | 161.07 | 12.69 | 0.949 |

All thresholds were computed on the training set only, and the test set was left untouched, to avoid data leakage.
- Among the three treatments, 3-Sigma performed best. It also has a lower MAE than the baseline, but a higher MSE and RMSE.
- None of the treatments improved on the untreated baseline overall (R² 0.969).
- Winsorization performed worst, because clipping the extreme PM2.5 values distorts the relationship with AQI at the high end.
- Boxplots show that IQR removed most of the outliers, but some remained.
- High-pollution values are genuine observations rather than measurement errors, so removing or clipping them removes real signal. This is why outlier treatment did not help here.



### Multivariate Linear Regression

**Feature Relevance**
- Mutual Information analysis confirmed the correlation findings: CO and NO2 AQI Category showed ~zero mutual information with the target, since they have almost no variation across cities to carry a signal.
- Mutual Information (MI) analysis showed that PM2.5 AQI Value was the most informative feature for predicting AQI Value, with a score of 3.8173, followed by Ozone AQI Value at 0.7881. CO and NO2 AQI values had lower scores, while some PM2.5 category features also showed non-zero scores. Since AQI categories are derived from numerical measurements, they may introduce redundancy by representing existing measurements as labels; therefore, numerical pollutant AQI values can be prioritized for feature selection.
 

**Regularized Regression** (Lasso, Ridge, Elastic Net — α=0.1)

| Metric | Lasso | Ridge | Elastic Net |
|---|---|---|---|
| MAE | 4.7872 | 4.8037 | 4.9135 |
| MSE | 77.0230 | 76.9921 | 80.7483 |
| RMSE | 8.7763 | 8.7745 | 8.9860 |
| R² | 0.9758 | 0.9758 | 0.9747 |

- **Lasso** zeroed out the CO AQI Value coefficient entirely — automatic feature selection in action.
- **Ridge** kept all features but shrank them, better suited to correlated inputs.
- **PM2.5** dominates the coefficients in all three models (~41–43), consistent with its outsized correlation with the target.

**Cross-Validation (Lasso, Ridge, Elastic Net)**

5-fold cross-validation (shuffled, `random_state=42`) was applied to all three regularized models (α = 0.1) on the training set. Each model was wrapped in a `Pipeline` with a `RobustScaler`, so the scaler was re-fit on the training part of every fold and never saw the validation fold (no data leakage).

| Model | CV Mean R² | CV Std R² | Test R² |
|---|---|---|---|
| Lasso | 0.9742 | 0.0016 | 0.9758 |
| Ridge | 0.9742 | 0.0016 | 0.9758 |
| Elastic Net | 0.9730 | 0.0016 | 0.9747 |

- **Stable across folds.** R² stayed between 0.970 and 0.976 in every fold for all three models, with a very low standard deviation (0.0016), so the single-split results were not a fluke.
- **No overfitting.** Each model's CV mean is within about 0.002 of its test R², so the models generalise to unseen data.
- **Model comparison.** Lasso and Ridge are effectively identical. Elastic Net is about 0.001 lower in R², and it was lower in every fold, but the gap is too small to matter in practice.


**Hyperparameter Tuning (OLS baseline, GridSearchCV)**

A plain OLS model was added as a baseline. α was then tuned for Lasso, Ridge and Elastic Net (and `l1_ratio` for Elastic Net) using `GridSearchCV` with 5-fold CV (shuffled, `random_state=42`) on the training set only. α was searched on a log scale from 0.0001 to 100 (25 values), and `l1_ratio` over 0.1–1.0. Each model was wrapped in a `Pipeline` with a `RobustScaler`, so there is no data leakage.

| Model | Best parameters | CV R² |
|---|---|---|
| Lasso | α = 0.0001 | 0.97417 |
| Ridge | α ≈ 5.62 | 0.97417 |
| Elastic Net | α ≈ 0.0003, l1_ratio = 0.1 | 0.97417 |

| Metric | OLS | Lasso (tuned) | Ridge (tuned) | Elastic Net (tuned) |
|---|---|---|---|---|
| MAE | 4.8038 | 4.8037 | 4.8026 | 4.8027 |
| MSE | 76.9921 | 76.9922 | 76.9911 | 76.9912 |
| RMSE | 8.7745 | 8.7745 | 8.7745 | 8.7745 |
| R² | 0.9758 | 0.9758 | 0.9758 | 0.9758 |

- **Tuning did not beat plain OLS.** All three tuned models match the OLS baseline to within about 0.001 on every metric (identical R² at 4 decimals), so regularization adds no measurable benefit here.
- **The best α is close to zero for Lasso and Elastic Net**, meaning the search prefers almost no penalty. The Ridge CV curve is flat across the range, so its larger best α makes no practical difference.
- **Why:** with only 4 features, ~19k training rows and no overfitting (see Cross-Validation), there is nothing for the penalty to fix.
- **Coefficients converge to OLS.** With tuned α, Lasso no longer zeroes out CO. That only happened at the stronger α = 0.1.
- **Tuning repaired the weakest model.** Elastic Net at α = 0.1 (R² 0.9747) rose to 0.9758 after tuning.
- **Ceiling:** within the linear family, R² ≈ 0.976 appears to be the limit, which points to the `max()` structure of AQI rather than the choice of α.

  
## Conclusion

This project built a regression workflow for predicting AQI from pollutant sub-indices, moving from a single feature to multiple features, regularization, validation and hyperparameter tuning.

- **PM2.5 is the dominant driver of AQI.** A univariate PM2.5 model reached R² = 0.969 (MAE 5.62), and PM2.5 dominates the coefficients in every multivariate model. CO and NO2 carry almost no signal because they are "Good" in ~99.9% of cities.
- **Outlier treatment did not help.** IQR, 3-Sigma and Winsorization all failed to beat the untreated baseline, because the extreme values are genuine high-pollution observations rather than errors. Robust Scaling was used for the regularized models to limit outlier influence without discarding data.
- **Multivariate models improved on the baseline.** Adding all four pollutant AQI values raised R² to about 0.976 and lowered MAE to about 4.8. At α = 0.1, Lasso and Ridge performed almost identically, and Elastic Net was slightly behind (R² 0.9747).
- **The models are stable and not overfitting.** 5-fold cross-validation (scaling inside a Pipeline to avoid leakage) gave a mean R² of 0.973–0.974 with a standard deviation of 0.0016, within about 0.002 of the test R².
- **Tuning α did not beat plain OLS.** Using GridSearchCV (5-fold CV, training set only), tuned Lasso, Ridge and Elastic Net all reached the same test R² as an OLS baseline (≈ 0.9758). The best α was close to zero for Lasso and Elastic Net, and the Ridge CV curve was flat. With only 4 features and no overfitting, regularization has nothing to fix here. Tuning did repair the weaker α = 0.1 Elastic Net (R² 0.9747 → 0.9758).
- **Remaining error is structural.** Overall AQI is the maximum of the pollutant sub-indices, so a linear model can only approximate it. This is the likely reason for the leftover error and the skewed residuals.

**Future work:** test non-linear models such as Random Forest or Gradient Boosting, which should suit the `max()` structure better, and verify the `max()` relationship directly by comparing `max(sub-indices)` with the actual AQI.


## Techniques Used

- Exploratory Data Analysis & skewness diagnostics
- Outlier detection: IQR, 3-Sigma, Winsorization
- One-Hot Encoding for categorical features
- Feature selection:  Mutual Information Score
- Univariate & Multivariate Linear Regression
- Regularization: Lasso (L1), Ridge (L2), Elastic Net (L1+L2)
- Robust Scaling
- K-Fold Cross-Validation
- Hyperparameter tuning: GridSearchCV (α and l1_ratio)
- OLS baseline for comparison


## Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `matplotlib` / `seaborn`

## Results (Visuals)
**PM2.5 vs AQI with regression line (univariate baseline)**


<img width="837" height="566" alt="pm25_vs_aqi " src="https://github.com/user-attachments/assets/ec0bcac9-1026-4917-9f9c-61a0f59172a2" />


**Residual plot (univariate baseline)**


<img width="870" height="566" alt="residuals" src="https://github.com/user-attachments/assets/04b15e39-c73d-4699-8da7-3688494afa37" />


**5-fold CV scores: Lasso, Ridge, Elastic Net**


<img width="857" height="576" alt="cv_boxplot" src="https://github.com/user-attachments/assets/ab93b935-6965-45e7-8dc8-ebc23f6d7bd4" />


**Coefficient comparison: OLS vs tuned models**


<img width="1122" height="711" alt="coefficients" src="https://github.com/user-attachments/assets/2bb66646-14f2-4502-8e60-aa088c4b33e3" />

##  Future Work
The model focus in this project was limited to **linear regression**, providing a clear and interpretable baseline for AQI reconstruction. Several promising directions remain open for extension:

- **Explore Non-Linear Models**  
  Extending the analysis to Random Forests, Gradient Boosting, and other non-linear approaches could capture complex interactions between pollutants and provide richer insights.

- **Forecasting Beyond Reconstruction**  
  Since AQI is derived from pollutant sub-indices, this study focused on reconstruction accuracy. Future work can move toward *true forecasting* of air quality trends using time-series models, external factors (weather, traffic, industrial activity), and deep learning architectures.

## How to Run

1. **Clone the repository**
```bash
   git clone Global-Air-Pollution-AQI-Prediction-Using-Linear-Regression-and-Regularization.git
   cd Global-Air-Pollution-AQI-Prediction-Using-Linear-Regression-and-Regularization
```

2. **Install the requirements** (Python 3.9+ recommended)
```bash
   pip install -r requirements.txt
```

3. **Download the dataset** from [Kaggle](https://www.kaggle.com/datasets/sazidthe1/global-air-pollution-data) and save it as `global air pollution dataset.csv`. The dataset is not included in this repo. Place a copy in each notebook folder (`Univariate Linear Regression/` and `Multivariate Linear Regression/`), because the notebooks load it from their own folder.

4. **Start Jupyter and open a notebook**
```bash
   jupyter notebook
```

5. **Run the notebooks in this order** (Kernel → Restart & Run All):
   - Univariate: `Exploratory_Data_Analysis` → `Variable_Selection_for_Univariate_Regression` → `Univariate_Linear_Regression` → `Univariate_Regression_Robust_Scaling` → `Outlier_Analysis`
   - Multivariate: `One_Hot_Encoding_` → `Mutual_Information_score` → `Regularisation` → `Cross_Validation` → `Hyperparameter_Tuning`

All notebooks use `random_state=42`, so the results should match the tables in this README.


## Author

Vidya Nayak

