# 🌾 AgriSupply Intelligence

### India-Wide Agricultural Production Forecasting, Market Arrival Forecasting, Supply Risk Prediction & Inventory Optimization

An end-to-end Machine Learning Engineering project designed to address agricultural supply-chain challenges in India through predictive analytics, forecasting, risk assessment, and inventory optimization.

## 🎯 Problem Statement

Agricultural supply chains face challenges such as unpredictable crop production, seasonal fluctuations, regional supply imbalances, changing market arrivals, and inefficient inventory management.

AgriSupply Intelligence aims to develop an ML-powered decision-support system to forecast agricultural production and market arrivals, identify potential supply risks, and support inventory decisions.

## 🎯 Project Objectives

- Forecast agricultural production.
- Forecast food-grain market arrivals.
- Identify potential regional supply risks.
- Recommend inventory levels and reorder quantities.
- Develop modular and reproducible ML pipelines.


## 🧠 Machine Learning and Optimization Modules

| Module | Component | Approach | Status |
|---|---|---|---|
| 1 | Agricultural Production Forecasting | Regression | ✅ Completed |
| 2 | Food-Grain Market Arrival Forecasting | Regression / Time Series | ✅ Completed |
| 3 | Agricultural Supply Risk Prediction | Classification | ✅ Completed |
| 4 | Inventory Optimization | Mathematical Optimization | ✅ Completed |


## ✅ Module 1: Agricultural Production Forecasting

Developed a machine learning pipeline to forecast agricultural production using historical district-level agricultural statistics.

**Models evaluated:**
- Dummy Regressor
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost
- LightGBM
- CatBoost

**Final selected model:** Decision Tree Regressor

**Evaluation metrics:** MAE, MSE, RMSE, R², Huber Loss.

**Model artifact:** `models/final_production_model.joblib`

**Module 1 files:**

```text
src/
├── __init__.py
├── data_cleaning.py
├── data_splitting.py
├── data_understanding.py
├── data_utils.py
├── feature_engineering.py
├── final_model_evaluation.py
├── loss_functions.py
├── model_training.py
├── optimization_analysis.py
├── predict_production.py
├── prepare_data.py
└── preprocessing.py
```

**Dataset and outputs:**

```text
data/
├── raw/
│   └── crop_production.csv
└── processed/
    ├── crop_production_cleaned.csv
    ├── crop_production_features.csv
    └── splits/
        ├── train.csv
        ├── validation.csv
        └── test.csv

models/
└── final_production_model.joblib

reports/
├── best_initial_model.json
├── best_model_yearly_performance.csv
├── data_cleaning_report.txt
├── data_splitting_report.txt
├── data_understanding_report.txt
├── feature_engineering_report.txt
├── final_model_evaluation.csv
├── hyperparameter_experiments.csv
├── model_comparison.csv
├── model_internals.json
├── preprocessing_report.txt
├── validation_error_analysis.csv
├── validation_predictions.csv
└── year_wise_production_statistics.csv
```

**Dataset coverage:** Historical agricultural production data from 1997–2015.

**Prediction scope:** District-level agricultural production forecasting.


### Exploratory Data Analysis (EDA)

Performed exploratory data analysis on the feature-engineered agricultural production dataset to understand production patterns, seasonal variations, numerical distributions, and relationships between features.

**Visualisations and Analysis:**

1. **Crop-wise Production Analysis (Bar Chart):** Identified the top 15 crops based on total agricultural production.
2. **Year-wise Production Trends (Line Chart):** Analysed changes in agricultural production across different years.
3. **Season-wise Production Analysis (Bar Chart):** Compared agricultural production across different cropping seasons.
4. **Production Distribution (Histogram with KDE):** Examined the distribution and frequency of agricultural production values.
5. **Production Outlier Analysis (Box Plot):** Identified potential extreme values in agricultural production.
6. **Cultivated Area Distribution (Histogram with KDE):** Analysed the distribution of cultivated agricultural area.
7. **Feature Correlation Analysis (Heatmap):** Examined correlations among numerical features, including production, area, crop yield, lag features, and rolling averages.

**Libraries Used:** Pandas, Matplotlib, and Seaborn.

*Note: The historical dataset currently ends in 2015. Predictions for later years are experimental estimates, not validated future forecasts.*

## ✅ Module 2: Food-Grain Market Arrival Forecasting

Developed an end-to-end machine learning pipeline to forecast food-grain market arrivals using historical agricultural market data from Agmarknet.

The pipeline consolidates market-level arrival records across nine commodities, performs data validation and cleaning, aggregates arrivals by market and date, engineers time-based and lag features, and trains regression models.

**Commodities covered:**
- Arhar (Tur-Red Gram)
- Black Gram (Urd Beans)
- Cowpea (Lobia-Karamani)
- Green Gram (Moong)
- Lentil (Masur)
- Maize
- Rice
- Soyabean
- Wheat

**Models evaluated:**
- Dummy Regressor
- Decision Tree Regressor
- XGBoost Regressor
- CatBoost Regressor

**Final selected model:** CatBoost Regressor

**Evaluation metrics:** MAE, RMSE, R².

**Feature engineering:**
- Date-based features (Year, Month, Day, Day of Week, Day of Year)
- Historical arrival lags (Lag 1, Lag 2, Lag 3)
- Rolling mean of previous three observations
- Market-level time-series aggregation

**Prediction inputs:** Commodity, State, District, Market, and Forecast Date.

**Model artifact:** `models/module2/best_market_arrival_model.pkl`

**Module 2 files:**

```text
src/
├── download_market_arrivals.py
├── validate_data.py
├── clean_data.py
├── exploratory_analysis.py
├── feature_engineering2.py
├── train_model.py
├── evaluate_model.py
└── predict_arrivals.py
```

**Dataset and outputs:**

```text
data/
├── raw/
│   └── market_arrivals.csv
└── processed/
    ├── market_arrivals_cleaned.csv
    ├── market_arrivals_series.csv
    └── market_arrivals_features.csv

models/
└── module2/
    ├── best_market_arrival_model.pkl
    └── best_model_info.json

reports/
└── module2/
    ├── eda/
    │   ├── commodity_arrivals.csv
    │   ├── commodity_arrivals.png
    │   ├── monthly_arrivals.csv
    │   ├── monthly_arrivals.png
    │   ├── statistical_summary.csv
    │   ├── top_states.csv
    │   └── top_states.png
    ├── actual_vs_predicted.png
    ├── final_evaluation.json
    ├── missing_values.csv
    ├── model_comparison.csv
    ├── predicted_market_arrivals.csv
    ├── residual_distribution.png
    └── test_metrics.json
```

**Dataset coverage:** Historical Agmarknet market arrival data from 2008–2017 (2017 data available through June).

**Prediction scope:** Market-level food-grain arrival forecasting across nine commodities.

### Exploratory Data Analysis (EDA)

Performed exploratory data analysis on the cleaned food-grain market arrivals dataset to understand commodity-wise arrival patterns, geographical variations, temporal trends, numerical distributions, and relationships between features.

**Visualisations and Analysis:**

1. **Commodity-wise Arrival Analysis (Bar Chart):** Identified the top 15 commodities based on total market arrivals.
2. **Monthly Arrival Trends (Line Chart):** Analysed monthly patterns and variations in market arrivals.
3. **State-wise Arrival Analysis (Bar Chart):** Identified the top 15 states based on total market arrivals.
4. **Market Arrival Distribution (Histogram with KDE):** Examined the distribution and frequency of market arrival quantities.
5. **Market Arrival Outlier Analysis (Box Plot):** Identified potential extreme values in market arrival observations.
6. **Commodity-wise Arrival Distribution (Box Plot):** Compared arrival distributions across the top 10 commodities.
7. **Arrival Trends Over Time (Scatter Plot):** Investigated variations in market arrivals across reported dates.
8. **Year-wise Arrival Trends (Line Chart):** Analysed changes in total market arrivals across different years.
9. **Commodity Contribution Analysis (Pie Chart):** Examined the contribution of individual commodities to total market arrivals.
10. **Feature Correlation Analysis (Heatmap):** Examined correlations among available numerical features.

**Libraries Used:** Pandas, Matplotlib, and Seaborn.

*Note: The historical market-arrival dataset covers 2008–2017, with 2017 data available only through June. Predictions for later dates are experimental extrapolations based on historical observations and should not be treated as validated future market forecasts.*

## 📅 Module 3: Agricultural Supply Risk Classification

Developed an end-to-end machine learning pipeline to classify agricultural supply risk using historical agricultural production data.

**Supply risk categories:**
- Low Risk
- Medium Risk
- High Risk

**Models evaluated:**
- Artificial Neural Network (ANN)
- Random Forest Classifier
- XGBoost Classifier

**Final selected model:** Random Forest Classifier

**Evaluation metrics:** Accuracy, Precision, Recall, F1-score, and Confusion Matrix.

**Model performance:**

| Model | Test Accuracy |
|---|---:|
| Random Forest | 48.68% |
| XGBoost | 47.96% |
| ANN | 38.28% |

**Feature engineering:**
- Previous-year production and yield
- Production growth
- Yield growth
- Rolling average of previous three production observations
- Historical crop, state, district, and season information
- Future production change for generating the supply risk target

**Risk classification methodology:**

Supply risk categories are generated using changes in next-year agricultural production. The production change is calculated using the difference in log-transformed production values. Quantile-based thresholds derived from the training period are used to classify observations into Low, Medium, and High Risk categories.

**Prediction inputs:**
State, District, Crop, Season, Crop Year, Area, Production, Yield, Previous Year Yield, Previous Three Observations Production Average, Previous Year Production, Production Growth, and Yield Growth.

**Prediction output:** One of three supply risk categories: Low, Medium, or High.

**Final selected model artifact:** `models/module3/supply_risk_random_forest.pkl`

**Module 3 files:**

```text
src/
└── module3/
    ├── data_preparation.py
    ├── feature_engineering.py
    ├── eda3.py
    ├── model_training.py
    ├── model_evaluation.py
    ├── supply_risk_predict.py
    └── single_risk_predict.py
```

**Dataset and outputs:**

```text
data/
└── processed/
    ├── supply_risk.csv
    ├── supply_risk_features.csv
    └── supply_risk_thresholds.csv

models/
└── module3/
    ├── supply_risk_ann.pth
    ├── supply_risk_random_forest.pkl
    ├── supply_risk_xgboost.pkl
    ├── label_encoder.pkl
    ├── scaler.pkl
    ├── feature_columns.pkl
    ├── numeric_columns.pkl
    ├── categorical_columns.pkl
    ├── numeric_medians.pkl
    └── ann_preprocessor.pkl

reports/
└── module3/
    ├── eda/
    │   ├── correlation_heatmap.png
    │   ├── production_distribution.png
    │   ├── production_vs_yield.png
    │   ├── production_yearly_trend.png
    │   ├── season_yield_comparison.png
    │   ├── top_crops_production.png
    │   └── yield_distribution.png
    └── evaluation/
        ├── ann_confusion_matrix.csv
        ├── ann_confusion_matrix.png
        ├── ann_metrics.csv
        ├── ann_test_predictions.csv
        ├── confusion_matrix.png
        ├── model_comparison.csv
        ├── random_forest_confusion_matrix.png
        └── xgboost_confusion_matrix.png
```

### Exploratory Data Analysis (EDA)

Performed exploratory data analysis on the agricultural production dataset to understand crop production patterns, yield distributions, seasonal variations, geographical differences, and relationships between numerical features.

**Visualisations and Analysis:**

1. **Production Distribution (Histogram):** Examined the distribution of agricultural production quantities.
2. **Yield Distribution (Histogram):** Analysed the distribution and variations in crop yield.
3. **Production vs Yield (Scatter Plot):** Investigated the relationship between agricultural production and yield.
4. **Year-wise Production Trends (Line Chart):** Analysed changes in agricultural production over different years.
5. **Season-wise Yield Comparison:** Compared crop yield patterns across different agricultural seasons.
6. **Top Crops by Production (Bar Chart):** Identified crops with the highest recorded production.
7. **Feature Correlation Analysis (Heatmap):** Examined correlations among numerical agricultural features.

**Libraries Used:** Pandas, NumPy, Matplotlib, Seaborn, and Scikit-learn.

### Model Evaluation

Evaluated ANN, Random Forest, and XGBoost using a chronological dataset split to assess their ability to classify future supply risk categories.

The dataset was divided into:
- Training: 2001–2009
- Validation: 2010–2011
- Testing: 2012–2014

Random Forest achieved the highest test accuracy of 48.68% among the evaluated models and was selected for the independent prediction workflow.

*Note: Supply risk categories represent relative future production-change patterns derived from historical data; they are not independently verified real-world food-security or supply-shortage labels. Model performance is currently modest, so predictions are experimental and should not be treated as reliable operational agricultural risk assessments.*

## 📅 Module 4: Inventory Optimization

A budget-constrained inventory optimization system that calculates procurement requirements and recommends purchase quantities based on current inventory, incoming supply, expected demand, purchase cost, and available budget.

**Key calculations:**
- Inventory Position
- Required Order Quantity
- Affordable Quantity
- Recommended Order Quantity
- Procurement Cost
- Projected Inventory
- Optimization Status

**Approach:** Rule-based mathematical calculations and budget-constrained optimization.

**Dataset:** Not required. The system uses user-provided inputs.


## 🛠️ Technology Stack

- **Programming:** Python, SQL
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost, LightGBM, CatBoost
- **Visualization:** Matplotlib, Seaborn
- **Model Persistence:** Joblib
- **Version Control:** Git, GitHub

**Planned tools:** MLflow, FastAPI, Docker, AWS, GitHub Actions, Streamlit.

## 🏗️ Development Roadmap

- [x] Project architecture
- [x] Module 1: Agricultural production forecasting
- [x] Module 2: Market arrival forecasting
- [x] Module 3: Supply risk prediction
- [ ] Module 4: Inventory optimization
- [ ] Unified pipeline integration
- [ ] MLflow experiment tracking
- [ ] FastAPI model serving
- [ ] Docker containerization
- [ ] AWS deployment
- [ ] GitHub Actions automation
- [ ] Monitoring and automated retraining
- [ ] Streamlit dashboard

## 📌 Project Status

Modules 1, 2 & 3 Completed | Overall Project In Development

## 👨‍💻 Author

**Sujith Varma**

Machine Learning | Applied AI Engineering