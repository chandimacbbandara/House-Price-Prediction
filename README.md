# House Price Prediction using Linear Regression

This project is a comprehensive data science practice pipeline using the **[Kaggle House Price Dataset by Juhi Bhojani](https://www.kaggle.com/datasets/juhibhojani/house-price)**. The objective is to predict the price of residential properties (`Amount(in rupees)`) using real estate structural and locational attributes.

## 📋 Project Pipeline Overview
The complete end-to-end Machine Learning pipeline implemented in the notebook follows these stages:

1. **Data Ingestion**: Importing the raw `house_prices.csv` dataset into Google Colab.
2. **Data Cleaning & Dimensionality Reduction**: Stripping unneeded/high-cardinality metadata (`Index`, `Title`, `Description`, `location`, `Status`, `Transaction`, `facing`, `Society`, `overlooking`, `Dimensions`, `Plot Area`).
3. **Data Formatting & Parsing**:
   * Parsed `Amount(in rupees)` by expanding human-readable string values (e.g., converting "42 Lac" and "1.40 Cr" into structural float values `4200000.0` and `14000000.0`).
   * Stripped units from area metrics (e.g., `"500 sqft"` $\rightarrow$ `500.0`).
   * Extracted the numerical floor level (`Floor_Num`) out of complex text mappings (e.g., `"10 out of 11"` $\rightarrow$ `10.0`).
4. **Missing Value Imputation (Zero-Deletion Strategy)**:
   * **Numeric Columns (`Price`, `Super Area`, `Carpet Area`, `Floor_Num`)**: Applied Median Imputation to protect the dataset from being skewed by extreme luxury-unit outliers.
   * **Count Columns (`Balcony`)**: Filled missing cells with `0` assuming no balcony structure was present.
   * **Categorical Columns (`Furnishing`, `Car Parking`, `Ownership`)**: Preserved records by populating `NaN` spaces with `"Unknown"` or `"None"` placeholders.
5. **Exploratory Data Analysis (EDA)**: Formulated isolated individual feature scatter plots against the target variable to map linear distributions.
6. **Feature Engineering**: Implemented One-Hot Encoding (`pd.get_dummies(drop_first=True)`) to transform categorical properties into mathematical binary vectors.
7. **Data Partitioning**: Stratified data into an 80/20 train-test split.
8. **Feature Scaling**: Applied `MinMaxScaler` normalization to standardize features strictly within a uniform $[0, 1]$ interval.
9. **Modeling & Hyperparameter Tuning**: Evaluated baseline **Linear Regression** alongside **Ridge Regression (L2 Regularization)** optimized via a 5-fold cross-validated `GridSearchCV` loop.

---

## 📈 Key Findings & Performance Metrics

* **Initial Baseline Model**: Linear Regression yielded an $R^2$ score of `0.0304`.
* **Hyperparameter Tuned Model**: A 5-fold `GridSearchCV` pipeline targeting an L2 penalty loop identified `alpha: 0.1` as the optimal coefficient constraint for Ridge Regularization, settling on an identical $R^2$ score of `0.0304`.

---

## 🎯 Conclusion

### 1. Model Assessment
The baseline Linear and optimized Ridge Regression models achieved an **$R^2$ score of 3.04%**, meaning the models explain roughly 3.04% of the variations in house prices. In data science, this indicates that a vanilla straight-line mathematical formula (OLS) is highly insufficient for mapping real-world real estate valuation matrices.

### 2. Core Constraints Formulated
* **Extreme Target Skewness**: Real estate values natively obey a log-normal distribution. A few hyper-expensive properties ("long-tail outliers") force a massive linear shift in structural coefficients, skewing predictions across standard mid-range houses.
* **Non-Linear Dynamics**: Structural characteristics don't scale purely linearly; for example, a property with 4 bathrooms does not strictly command a 4x price scaling factor compared to a single-bathroom unit. 
* **The High-Dimensional Complexity Loop**: Grid-searching high-depth tree algorithms (like `RandomForestRegressor`) directly on raw environments can cause computational blockages within free-tier, single-threaded runtime environments like standard Google Colab instances if `n_jobs=-1` stalls out background workers.

### 3. Future Roadmap for Iterative Optimization
To push the performance of this machine learning repository beyond the baseline, future iterations of this notebook will target:
1. **Target Scaling via Log Transformations**: Restructuring the target array using `np.log1p(y)` to minimize variance and satisfy linear homoscedasticity assumptions.
2. **Mathematical Outlier Filtering**: Implementing an Isolation Forest routine or trimming columns past their 99th percentile boundaries to insulate linear models from extreme data entry points.
3. **Transition to Tree-Based Ensemble Models**: Migrating toward gradient-boosted architectures (`XGBoost`, `LightGBM`) which process structural missingness inherently, completely bypassing linear constraints.
