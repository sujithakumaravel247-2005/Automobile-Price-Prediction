# Automobile Price Prediction

A machine-learning regression project using the 1985 Auto Imports dataset to explore how vehicle specifications and design characteristics relate to price, and to build models that predict automobile prices.

## Project Overview

This project has two goals:

1. Perform exploratory data analysis (EDA) on the 1985 Auto Imports dataset.
2. Build and compare regression models that predict a car's `price` from its other attributes.

The analysis is intended to help understand how engineering and design choices—such as engine size, horsepower, vehicle dimensions, fuel economy, and body style—relate to automobile prices.

## Dataset

The notebook uses the **1985 Auto Imports dataset**.

- **Rows loaded:** 201
- **Columns:** 26 (25 predictors plus `price`, the target)
- **Target variable:** `price`
- **Dataset file expected by the notebook:** `auto_imports.csv`
- Missing values in the original data are marked with `?`.

The notebook assigns column names when loading the raw CSV and uses `?` as a missing-value marker.

### Main feature groups

- Vehicle risk/symboling and normalized losses
- Manufacturer (`make`)
- Fuel type and aspiration
- Doors, body style, and drive wheels
- Engine location, engine type, cylinder count, and fuel system
- Vehicle dimensions: wheel base, length, width, and height
- Curb weight and engine size
- Bore, stroke, compression ratio, horsepower, and peak RPM
- City and highway fuel economy

## Project Workflow

### 1. Data Loading and Initial Inspection
- Loaded the CSV data and assigned the 26 column names.
- Treated `?` values as missing data.
- Inspected data types, descriptive statistics, and missing-value counts.

### 2. Data Type Conversion
Converted numeric columns that were initially read as text into numeric types, including:
- `normalized_losses`
- `bore`
- `stroke`
- `horsepower`
- `peak_rpm`
- `price`

### 3. Exploratory Data Analysis (EDA)
Explored:
- Distribution of automobile prices
- Price outliers and skewness
- Counts by manufacturer, body style, fuel type, aspiration, and drive wheels
- Price differences across categorical variables
- Correlations between numeric features and price
- Scatterplots for the strongest numeric relationships

### 4. Key EDA Findings
The notebook found that:
- Automobile prices are right-skewed, with a long tail of more expensive vehicles.
- Toyota has the largest number of observations in the dataset.
- Gas-powered vehicles are much more common than diesel vehicles.
- Sedan is the most common body style.
- Front-wheel drive (FWD) is the most common drive configuration.
- Rear-wheel-drive and turbocharged vehicles tend to be more expensive in the exploratory comparisons.
- Engine size, curb weight, horsepower, and width have strong positive correlations with price.
- City and highway MPG have strong negative correlations with price.
- Several vehicle-size and power features are also highly correlated with one another, indicating multicollinearity.

### 5. Data Cleaning
Missing values were handled according to the column and its meaning:
- Rows with missing target `price` were removed (the notebook's run removed **0 rows**).
- `normalized_losses` was imputed using the median.
- `num_of_doors` was imputed using the mode.
- `bore`, `stroke`, `horsepower`, and `peak_rpm` were imputed using their column medians.
- The notebook confirmed **0 missing values remained** after cleaning.

### 6. Feature Preparation
- Converted word-based door and cylinder counts into numeric values.
- One-hot encoded nominal categorical features such as make, fuel type, aspiration, body style, drive wheels, engine location, engine type, and fuel system.
- Standardized features with `StandardScaler`.

After one-hot encoding, the feature matrix contained **59 predictor columns**.

### 7. Train/Test Split
- Training set: **160 rows**
- Test set: **41 rows**
- Split: **80% training / 20% test**
- Random state: **42**

## Models Compared

Five regression models were trained and evaluated:

1. **Linear Regression** — baseline linear model.
2. **Ridge Regression** — linear regression with L2 regularization to help manage multicollinearity.
3. **Lasso Regression** — linear regression with L1 regularization, which can shrink some coefficients to zero.
4. **Random Forest Regressor** — ensemble of decision trees that can model nonlinear relationships.
5. **Gradient Boosting Regressor** — sequential ensemble that learns from previous model errors.

## Model Evaluation

Models were evaluated on the held-out test set using:

- **R²:** proportion of target-price variance explained by the model (higher is better).
- **RMSE:** root mean squared prediction error in price units (lower is better; penalizes larger errors).
- **MAE:** mean absolute prediction error in price units (lower is better).

### Test-set results

| Model | R² | RMSE | MAE |
|---|---:|---:|---:|
| **Gradient Boosting** | **0.9502** | **2,468** | **1,561** |
| Linear Regression | 0.9379 | 2,756 | 1,694 |
| Random Forest | 0.9270 | 2,988 | 1,896 |
| Lasso Regression | 0.9236 | 3,058 | 1,967 |
| Ridge Regression | 0.9166 | 3,195 | 1,966 |

**Best model on the held-out test set:** Gradient Boosting Regressor, with R² of **0.9502**, RMSE of **2,468**, and MAE of **1,561**.

### 5-fold Cross-Validation

Cross-validation was also run on the training set to assess model consistency.

| Model | Mean CV R² | CV R² Std |
|---|---:|---:|
| Ridge Regression | 0.8655 | 0.0416 |
| Random Forest | 0.8590 | 0.0485 |
| Gradient Boosting | 0.8546 | 0.0568 |
| Lasso Regression | 0.8402 | 0.0586 |
| Linear Regression | 0.8203 | 0.0405 |

Ridge Regression had the highest mean cross-validation R² in this run, while Gradient Boosting achieved the strongest held-out test-set performance. The results illustrate why both a test set and cross-validation can provide useful perspectives when evaluating models on a relatively small dataset.

## Visualizations

The notebook includes:
- Price distribution histogram and boxplot
- Categorical feature count plots
- Price comparisons across categorical features
- Numeric-feature correlation heatmap
- Scatterplots of price against strongly correlated features
- Model comparison charts for R², RMSE, and MAE
- Feature importance or coefficient visualization for the selected best model
- Actual-versus-predicted price plot

## Challenges and Solutions

- **Missing values represented by `?`:** treated as missing during CSV loading, then converted to numeric where needed.
- **Missing data in `normalized_losses`:** median imputation was used rather than dropping many rows.
- **Small dataset:** 5-fold cross-validation was added alongside the test-set evaluation.
- **Multicollinearity:** Ridge and Lasso were included to compare regularized linear models.
- **Rare car manufacturers:** one-hot encoding creates categories, but very rare makes have limited data for learning reliable price effects.
- **Skewed target:** explored the right-skewed price distribution and compared linear and tree-based models.
- **Mixed feature types:** word-based ordinal counts were converted to numeric, while nominal categories were one-hot encoded.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Repository Structure

```text
automobile-price-prediction/
├── README.md
├── PRCP-1017-AutoPricePred_FINAL.ipynb
├── auto_imports.csv          # required input data (upload if permitted)
└── requirements.txt
```

Update filenames to match the files you upload. The notebook expects `auto_imports.csv` in its working directory. If the dataset is not included in the repository, download/obtain it and place it beside the notebook before running.

## How to Run

1. Clone or download the repository.
2. Make sure `auto_imports.csv` is available in the notebook's working directory.
3. Install dependencies:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```

4. Open the notebook in Jupyter Notebook or Google Colab.
5. Run the notebook cells from top to bottom.

## Future Improvements

- Build a reusable preprocessing and modeling pipeline.
- Tune hyperparameters using GridSearchCV or RandomizedSearchCV.
- Compare additional regression algorithms.
- Add residual analysis and diagnostic plots.
- Test the model on additional or more recent automobile data.
- Deploy a simple interactive price-prediction application.

## Author

**Sujitha Kumaravel**  
Aspiring Machine Learning Engineer | Data Analyst
