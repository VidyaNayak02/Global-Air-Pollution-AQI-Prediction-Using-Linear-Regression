# Global Air Pollution — AQI Prediction

A machine learning project to predict Air Quality Index (AQI) from pollutant sub-indices (CO, Ozone, NO2, PM2.5), covering the full regression workflow — from exploratory analysis and preprocessing through model comparison, regularization, and validation.

## Objective

To develop and evaluate univariate and multivariate linear regression models to predict AQI, and analyze how different features and preprocessing choices affect prediction accuracy.

## Dataset

Global air pollution data with per-city pollutant AQI sub-indices (CO, Ozone, NO2, PM2.5) and an overall AQI Value / AQI Category.

## Project Structure

```
Global-Air-Pollution-AQI-Prediction/
├── Univariate Linear Regression/
│   ├── Exploratory_Data_Analysis.ipynb
│   ├── Outlier_Analysis.ipynb
│   ├── Variable_Selection_for_Univariate_Regression.ipynb
│   ├── Univariate_Linear_Regression.ipynb
│   └── Univariate_Regression_Robust_Scaling.ipynb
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

| `Outlier_Analysis.ipynb` | IQR, 3-Sigma, and Winsorization outlier treatments, compared by regression performance |



**Multivariate Linear Regression** — extends to all pollutant features, with encoding, feature relevance checks, regularized models, and validation.

| Notebook | Covers |
|---|---|
| `One_Hot_Encoding_.ipynb` | Encoding the AQI Category column for use in numeric analysis |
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
- AQI Category was found to be a direct re-label of AQI Value, adding no new information.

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
- One-Hot Encoding (with `drop="first"`) was used to convert the AQI Category column into numeric form for MI analysis and modeling.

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

**Cross-Validation**
- 5-fold CV on the regularized models confirmed the single-split results weren't a fluke: R² remained consistently around 0.974 across folds, with very low variance (std ≈ 0.0016) — indicating a stable, reliable model.
- GridSearchCV was used to tune `alpha` (and `l1_ratio` for Elastic Net); after tuning, all three models converged to nearly identical test performance (R² ≈ 0.9758), suggesting the choice of regularizer matters less than the strength of regularization for this dataset.

## Techniques Used

- Exploratory Data Analysis & skewness diagnostics
- Outlier detection: IQR, 3-Sigma, Winsorization
- One-Hot Encoding for categorical features
- Feature selection: Pearson correlation, Mutual Information Score
- Univariate & Multivariate Linear Regression
- Regularization: Lasso (L1), Ridge (L2), Elastic Net (L1+L2)
- Robust Scaling
- K-Fold Cross-Validation
- GridSearchCV for hyperparameter tuning

## Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `matplotlib` / `seaborn`




## Author

Vidya Nayak

#Under the guidance of
Dr Manoj T
Assistant Professor
School of Computer Engineering
MIT, Manipal
