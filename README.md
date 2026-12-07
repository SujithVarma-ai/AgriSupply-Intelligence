# 🌾 AgriSupply Intelligence

### India-Wide Agricultural Production Forecasting, Market Arrival Forecasting, Supply Risk Prediction & Inventory Optimization

An end-to-end Machine Learning Engineering project designed to address agricultural supply-chain challenges in India through predictive analytics, forecasting, risk assessment, and data-driven inventory decisions.

## 🎯 Problem Statement

Agricultural supply chains face challenges such as unpredictable crop production, seasonal fluctuations, regional supply imbalances, changing market arrivals, and inefficient inventory management.

**AgriSupply Intelligence** aims to build an ML-powered decision-support system that uses historical agricultural and market data to forecast production and market arrivals, identify potential supply risks, and recommend optimized inventory decisions.

## 🎯 Project Objectives

- Forecast agricultural production using historical agricultural data.
- Forecast food-grain market arrivals using historical market data.
- Identify potential regional agricultural supply risks.
- Recommend inventory levels, safety stock, and reorder quantities.
- Build reproducible and modular machine learning pipelines.
- Apply ML engineering and MLOps practices to model development and deployment.

## 🧠 Machine Learning Modules

| Module | Component | Approach | Status |
|---|---|---|---|
| 1 | Agricultural Production Forecasting | Regression | ✅ Completed |
| 2 | Food-Grain Market Arrival Forecasting | Regression / Time Series | 🚧 In Progress |
| 3 | Agricultural Supply Risk Prediction | Classification | 📅 Planned |
| 4 | Inventory Optimization | Optimization / Decision Support | 📅 Planned |

## ✅ Module 1: Agricultural Production Forecasting

Developed a machine learning pipeline to estimate agricultural production using historical district-level agricultural statistics.

**Implementation highlights:**

- Cleaned the historical agricultural data.
- Studied and understood the data using graphs and analysis.
- Created new useful features from existing data.
- Used previous years' data to help make predictions.
- Split the data into training, validation, and testing sets.
- Tested a simple model as a starting point.
- Trained and compared different ML models.
- Improved model performance by tuning settings.
- Selected the best model and tested it on new data.
- Saved the final model for future predictions.

**Models evaluated:**

- Dummy Regressor
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost
- LightGBM
- CatBoost

**Final selected model:** Decision Tree Regressor

**Evaluation metrics:** MAE, MSE, RMSE, R², and Huber Loss.

**Model artifact:** `models/final_production_model.joblib`

*Note: The historical dataset currently ends in 2015. Predictions for later years are experimental estimates and should not be interpreted as validated future forecasts.*

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, SQL |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost, LightGBM, CatBoost |
| Model Persistence | Joblib |
| Data Visualization | Matplotlib, Seaborn |
| Version Control | Git, GitHub |

**Planned engineering tools:** MLflow, FastAPI, Docker, AWS, GitHub Actions, and Streamlit.

## 🏗️ Development Roadmap

- [x] Problem understanding and project architecture
- [x] Module 1: Agricultural production forecasting
- [x] Data preprocessing and feature engineering for Module 1
- [x] Regression model comparison and evaluation
- [x] Hyperparameter tuning and final model selection
- [x] Final model serialization
- [ ] Module 2: Food-grain market arrival forecasting
- [ ] Module 3: Agricultural supply risk prediction
- [ ] Module 4: Inventory optimization engine
- [ ] Integrate the four modules into a unified pipeline
- [ ] MLflow experiment tracking and model registry
- [ ] FastAPI model-serving integration
- [ ] Docker containerization
- [ ] AWS deployment
- [ ] GitHub Actions automation
- [ ] Monitoring and automated retraining
- [ ] Streamlit decision-support dashboard

## 📊 Dataset Sources

Potential and current data sources include:

- Open Government Data Platform India — historical agricultural statistics.
- CEDA Agri-Market Data Portal / AGMARKNET — agricultural market arrivals and prices.
- Directorate of Economics and Statistics.
- India Meteorological Department (IMD) — potential weather-related features.
- Unified Portal for Agricultural Statistics (UPAg).

## 📌 Project Status

<badge color="success">Module 1 Completed</badge> <badge color="warning">Overall Project In Development</badge>

The project is being developed incrementally, with each module following a structured machine learning workflow: data collection, preprocessing, feature engineering, model development, evaluation, and eventual integration.

## 👨‍💻 Author

**Sujith Varma**

Machine Learning | Applied AI Engineering

GitHub: [SujithVarma-ai](https://github.com/SujithVarma-ai)