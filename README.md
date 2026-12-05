# House Prices – Advanced Regression Techniques (Kaggle)

Prediction of house sale prices from tabular data with mixed categorical and numerical features, using a scikit-learn pipeline and XGBoost.

## 1. Data loading

- Training set: 1,460 houses. Test set: 1,459 houses.
- Target: `SalePrice`. The test set has no target, so models are evaluated with cross-validation on the training set.

## 2. Exploratory analysis

- Summary table per feature: data type, number of distinct values and % of missing values.
- Bar chart of missing values per column.
- Bar charts of every categorical feature (top 15 categories, the rest grouped as "other").
- Histograms of every numerical feature, with skewness.
- Sanity check of numerical features (min, max, number of zeros, % missing, most frequent value), looking for impossible values or placeholder codes.

## 3. Data cleaning

All cleaning rules are fixed (they don't learn from the data), so they live in a `clean()` function applied identically to train and test.

### "Doesn't have" vs. unknown

Many features use an empty value to mean the house doesn't have that item (no pool, no basement, no garage). These were filled with an explicit `"None"` category, and only truly unknown values were left for the imputer.

Related columns were checked as a group: all basement (or garage) columns should be empty together or filled together.

| Empty basement columns per house | Houses | Interpretation |
|---|---|---|
| 0 of 5 | 1,421 | Has a basement |
| 5 of 5 | 37 | No basement → `"None"` |
| 1 of 5 | 2 | Has a basement, one value unknown → imputed |

The garage columns were consistent: 81 houses with no garage and no isolated gaps.

### Feature decisions

| Feature(s) | Decision |
|---|---|
| Quality scales (`ExterQual`, `ExterCond`, `HeatingQC`, `KitchenQual`, `BsmtQual`, `BsmtCond`, `GarageQual`, `GarageCond`, `FireplaceQu`) | Ordinal: None = 0, Po = 1, Fa = 2, TA = 3, Gd = 4, Ex = 5 |
| `BsmtExposure` | Ordinal: None = 0, No = 1, Mn = 2, Av = 3, Gd = 4 |
| `BsmtFinType1`, `BsmtFinType2` | Ordinal: None = 0, Unf = 1 … GLQ = 6 |
| `Functional` | Ordinal: Sal = 0 … Typ = 7 |
| `Electrical` | Ordinal: FuseP = 0, FuseF = 1, FuseA = 2, Mix = 3, SBrkr = 4 |
| `LotShape` | Ordinal by irregularity: Reg = 0 … IR3 = 3 |
| `CentralAir` | 0/1 |
| `PoolQC` | Replaced by `has_pool` (0/1) |
| `LandContour` | Replaced by `is_level` (0/1) |
| `RoofMatl` | Replaced by `roof_compshg` (0/1) |
| `Fence` | Replaced by `has_fence`, `fence_privacy` (0–2) and `fence_wood` (0–2) |
| `MiscFeature` | Replaced by `has_misc` (0/1); `MiscVal` kept |
| `Condition1`, `Condition2` | Replaced by one 0/1 flag per condition, set if it appears in either column |
| `MSSubClass` | Converted from number to category (the numbers are dwelling-type codes) |
| `Street`, `Utilities` | Dropped (near-constant: 6 and 1 minority cases) |
| `Id` | Dropped (kept from the raw test set for the submission file) |

## 4. Model

- **Target:** `log1p(SalePrice)`, because the competition metric is the RMSE between the logarithms of the predicted and observed prices.
- **Preprocessing (`ColumnTransformer`):**
  - Categorical features: most-frequent imputation, then one-hot encoding with `min_frequency=20` and `handle_unknown="infrequent_if_exist"`, so rare categories and categories seen only in the test set are grouped together.
  - Numerical features: passed through unchanged (no scaling needed for tree models; XGBoost handles missing values natively).
  - `sparse_output=False`, because XGBoost treats zeros in sparse matrices as missing values and here 0 means "doesn't have".
- **Model:** `XGBRegressor(n_estimators=1000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8)`.
- Preprocessing and model are combined in a single `Pipeline`, so every learned step is fitted on training data only.

## 5. Validation

5-fold cross-validation (`KFold`, shuffled) on the full pipeline, which refits the encoders inside each fold to avoid leakage.

| Validation | RMSE (log of price) |
|---|---|
| 5-fold cross-validation | 0.1288 ± 0.0184 |

## 6. Submission

The final pipeline is trained on the full training set. Test predictions are converted back from the log scale with `expm1` and saved to `submission.csv` with the columns `Id` and `SalePrice`.
