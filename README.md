# Global Air Pollution — AQI Prediction

A machine learning project to predict Air Quality Index (AQI) from pollutant sub-indices (CO, Ozone, NO2, PM2.5), covering the full regression workflow — from exploratory analysis and preprocessing through model comparison, regularization, and validation.

## Objective

To develop and evaluate univariate and multivariate linear regression models to predict AQI, and analyze how different features and preprocessing choices affect prediction accuracy.

## Dataset

Global air pollution data with per-city pollutant AQI sub-indices (CO, Ozone, NO2, PM2.5) and an overall AQI Value / AQI Category.
https://www.kaggle.com/datasets/sazidthe1/global-air-pollution-data

## Project Structure

```
Global-Air-Pollution-AQI-Prediction/
├── Univariate Linear Regression/
│   ├── Exploratory_Data_Analysis.ipynb
│   ├── Variable_Selection_for_Univariate_Regression.ipynb
│   ├──  Univariate_Linear_Regression.ipynb
│   ├── Univariate_Regression_Robust_Scaling.ipynb
│   └──Outlier Analysis.ipynb
│
└── Multivariate Linear Regression/
    ├── One_Hot_Encoding_.ipynb
    ├── Mutual_Information_score.ipynb
    ├── Regularisation.ipynb
    └── Cross_Validation.ipynb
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
| `One_Hot_Encoding_.ipynb` | Encoding the useful Category column for use in numeric analysis |
| `Mutual_Information_score.ipynb` | Non-linear feature relevance via Mutual Information |
| `Regularisation.ipynb` | Multivariate Lasso, Ridge, and Elastic Net regression, compared |
| `Cross_Validation.ipynb` | K-Fold cross-validation for model stability |

## Key Findings

### Univariate Linear Regression

**Exploratory Analysis**
- CO and NO2 AQI values are "Good" in ~99.9% of cities, so they carry little predictive signal on their own.
- Most pollutant columns are right-skewed (mean > median > mode), so median is a more robust summary statistic than mean.
- Significant outliers are present across the dataset, motivating the use of Robust Scaling during regularization.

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
| IQR | 5.64 | 121.79 | 11.04 | 0.962 |
| **3-Sigma** | **5.26** | **104.38** | **10.22** | **0.967** |
| Winsorization | 8.88 | 161.07 | 12.69 | 0.949 |

3-Sigma treatment performed best. Outlier treatment was applied to the training set only, to avoid contaminating the test set.



### Multivariate Linear Regression

**Feature Relevance**
- Mutual Information analysis confirmed the correlation findings: CO and NO2 AQI Category showed ~zero mutual information with the target, since they have almost no variation across cities to carry a signal.
- One-Hot Encoding (with `drop="first"`) was applied to the CO, Ozone and NO2 AQI Category columns so they could be scored with Mutual Information, which requires numeric input.
- No category column was used in the regression models: the overall AQI Category is a re-label of the target, and each pollutant category is just a binned copy of its numeric AQI Value.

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

**Cross-Validation (Ridge)**

- 5-fold cross-validation (shuffled, `random_state=42`) was applied to the Ridge model (α=0.1) on the scaled training set.
- R² stayed consistently around 0.974 across folds, with very low variance (std ≈ 0.0016), confirming that the single-split result was not a fluke and that the model is stable.
- The CV score (~0.974) is close to the test-set R² (0.9758), which suggests the model is not overfitting.


## Techniques Used

- Exploratory Data Analysis & skewness diagnostics
- Outlier detection: IQR, 3-Sigma, Winsorization
- One-Hot Encoding for categorical features
- Feature selection:  Mutual Information Score
- Univariate & Multivariate Linear Regression
- Regularization: Lasso (L1), Ridge (L2), Elastic Net (L1+L2)
- Robust Scaling
- K-Fold Cross-Validation


## Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `matplotlib` / `seaborn`




## Author

Vidya Nayak

## Under the guidance of
Dr Manoj T
Assistant Professor
School of Computer Engineering
MIT, Manipal
