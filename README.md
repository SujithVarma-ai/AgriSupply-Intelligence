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

**Dataset coverage:** Historical agricultural production data from 1997–2015.

### Exploratory Data Analysis (EDA)

Performed EDA to understand agricultural production patterns, seasonal trends, feature distributions, outliers, and correlations using various visualizations.

**Visualizations:** Bar charts, line charts, histograms, box plots, and heatmaps.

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

**Dataset coverage:** Historical Agmarknet market arrival data from 2008–2017 (2017 data available through June).

**Prediction scope:** Market-level food-grain arrival forecasting across nine commodities.

### Exploratory Data Analysis (EDA)

Performed EDA to understand commodity-wise arrivals, monthly and yearly trends, state-wise variations, arrival distributions, outliers, and feature correlations using various visualizations.

**Visualizations:** Bar charts, line charts, histograms, box plots, scatter plots, pie charts, and heatmaps.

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

**Prediction inputs:**
State, District, Crop, Season, Crop Year, Area, Production, Yield, Previous Year Yield, Previous Three Observations Production Average, Previous Year Production, Production Growth, and Yield Growth.

**Prediction output:** One of three supply risk categories: Low, Medium, or High.

**Final selected model artifact:** `models/module3/supply_risk_random_forest.pkl`

### Exploratory Data Analysis (EDA)

Performed EDA to understand production and yield patterns, seasonal variations, yearly trends, top-performing crops, and relationships between numerical features.

**Visualizations:** Histograms, scatter plots, line charts, bar charts, and heatmaps.

**Libraries:** Pandas, Matplotlib, Seaborn.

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
- **Deep Learning:** ANN
- **Visualization:** Matplotlib, Seaborn
- **Model Persistence:** Joblib
- **Version Control:** Git, GitHub

**Planned tools:** MLflow, FastAPI, Docker, AWS, GitHub Actions, Streamlit.

## 🏗️ Development Roadmap

- [x] Project architecture
- [x] Module 1: Agricultural production forecasting
- [x] Module 2: Market arrival forecasting
- [x] Module 3: Supply risk prediction
- [x] Module 4: Inventory optimization
- [x] Streamlit dashboard development
- [x] Unit testing
- [ ] Integration testing
- [ ] Docker containerization
- [ ] GitHub Actions CI/CD
- [ ] Cloud deployment (Streamlit Community Cloud / Railway)

## 📌 Project Status

Modules 1–4 Implemented | Overall Project In Development

## 👨‍💻 Author

**Sujith Varma**

Machine Learning | Applied AI Engineering