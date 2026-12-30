# 🌾 AgriSupply Intelligence

### An End-to-End Machine Learning Platform for Agricultural Forecasting, Supply Risk Assessment & Inventory Optimization

AgriSupply Intelligence is an end-to-end Machine Learning Engineering project designed to address agricultural supply-chain challenges in India through predictive analytics, forecasting, risk classification and inventory optimization.

The platform integrates four independent modules into an interactive Streamlit application, combining historical agricultural data, machine learning models and mathematical optimization techniques to support data-driven agricultural supply-chain decisions.

---

## 🎯 Problem Statement

Agricultural supply chains face challenges such as unpredictable crop production, seasonal fluctuations, regional supply imbalances, changing market arrivals and inefficient inventory management.

AgriSupply Intelligence aims to address these challenges by developing an ML-powered decision-support system capable of forecasting agricultural production and market arrivals, identifying potential supply risks and recommending inventory procurement quantities.

## 🎯 Project Objectives

- Forecast agricultural production using historical agricultural statistics.
- Estimate food-grain market arrivals across different commodities and markets.
- Classify potential agricultural supply risks.
- Optimize inventory procurement under budget constraints.
- Develop modular, reproducible and testable ML pipelines.
- Package and distribute the application using Docker.

---

## 🧠 Core Machine Learning & Optimization Modules

| Module | Component | Approach | Status |
|---|---|---|---|
| 1 | Agricultural Production Forecasting | Regression | Completed |
| 2 | Food-Grain Market Arrival Forecasting | Regression / Time-Series Features | Completed |
| 3 | Agricultural Supply Risk Classification | Classification | Completed |
| 4 | Inventory Optimization | Mathematical Optimization | Completed |

---

## 1. Agricultural Production Forecasting

Developed a machine learning pipeline to forecast agricultural production using historical district-level agricultural statistics.

### Models Evaluated

- Dummy Regressor
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost
- LightGBM
- CatBoost

Selected Model :- **Decision Tree Regressor**

Model Artifact :- **models/final_production_model.joblib**

Evaluation Metrics :- MAE,MSE,RMSE,R² Score,Huber Loss

### Dataset Information

- Historical agricultural production data.
- Dataset coverage: 1997–2015.
- District-level agricultural statistics.

### Exploratory Data Analysis

Performed exploratory analysis to understand agricultural production patterns, seasonal trends, feature distributions, outliers and correlations.

**Visualizations:** Bar charts, line charts, histograms, box plots and heatmaps.

**Libraries:** Pandas, Matplotlib and Seaborn.

*Limitation: The historical dataset currently ends in 2015. Predictions for later years are experimental estimates and are not validated against actual future observations.*

---

## 2. Food-Grain Market Arrival Forecasting

Developed an end-to-end machine learning pipeline to forecast food-grain market arrivals using historical agricultural market data obtained from Agmarknet.

The pipeline consolidates market-level arrival records, performs data validation and cleaning, aggregates arrivals by market and date, engineers temporal and historical features, and trains regression models.

### Commodities Covered

- Arhar (Tur-Red Gram)
- Black Gram (Urd Beans)
- Cowpea (Lobia-Karamani)
- Green Gram (Moong)
- Lentil (Masur)
- Maize
- Rice
- Soyabean
- Wheat

### Models Evaluated

- Dummy Regressor
- Decision Tree Regressor
- XGBoost Regressor
- CatBoost Regressor

Selected Model :- **CatBoost Regressor**

Model Artifact :- **models/module2/best_market_arrival_model.pkl**

Evaluation Metrics :- MAE,RMSE,R² Score

### Feature Engineering

- Date-based features: Year, Month, Day, Day of Week and Day of Year.
- Historical arrival lags: Lag 1, Lag 2 and Lag 3.
- Rolling mean of previous three observations.
- Market-level time-series aggregation.

### Dataset Information

- Source: Agmarknet historical market arrival data.
- Dataset coverage: 2008–2017.
- 2017 data available through June.

### Exploratory Data Analysis

Investigated commodity-wise arrivals, monthly and yearly trends, state-wise variations, arrival distributions, outliers and feature correlations.

**Visualizations:** Bar charts, line charts, histograms, box plots, scatter plots, pie charts and heatmaps.

**Libraries:** Pandas, Matplotlib and Seaborn.

*Limitation: The historical market-arrival dataset covers 2008–2017, with 2017 data available only through June. Predictions for later dates are experimental extrapolations and should not be treated as validated future market forecasts.*

---

## 3. Agricultural Supply Risk Classification

Developed an end-to-end machine learning pipeline to classify potential agricultural supply risk using historical agricultural production and yield information.

Supply Risk Categories :- Low Risk, Medium Risk, High Risk

### Models Evaluated

- Artificial Neural Network (ANN)
- Random Forest Classifier
- XGBoost Classifier

Selected Model :- **Random Forest Classifier**

Model Artifact :- **models/module3/supply_risk_random_forest.pkl**

### Model Performance

| Model | Test Accuracy |
|---|---:|
| Random Forest | 48.68% |
| XGBoost | 47.96% |
| ANN | 38.28% |

Evaluation Metrics :- Accuracy, Precision, Recall, F1-score, Confusion Matrix

### Feature Engineering

- Previous-year production and yield.
- Production growth.
- Yield growth.
- Rolling average of previous three production observations.
- Historical crop, state, district and season information.
- Future production change for generating the supply risk target.

### Dataset Split

A chronological split was used to evaluate the model on later observations.

| Dataset | Crop Years |
|---|---|
| Training | 2001–2009 |
| Validation | 2010–2011 |
| Testing | 2012–2014 |

### Exploratory Data Analysis

Analysed production and yield patterns, seasonal variations, yearly trends, top-performing crops and relationships between numerical features.

**Visualizations:** Histograms, scatter plots, line charts, bar charts and heatmaps.

**Libraries:** Pandas, Matplotlib and Seaborn.

*Limitation: Supply risk categories represent relative future production-change patterns derived from historical data. They are not independently verified real-world food-security or supply-shortage labels. The model currently has modest predictive performance, so its predictions should be considered experimental.*

---

## 4. Inventory Optimization

Developed a budget-constrained inventory optimization system that calculates procurement requirements and recommends purchase quantities using current inventory, incoming supply, expected demand, purchase cost and available budget.

Unlike the first three modules, this module uses mathematical calculations and optimization rules rather than a trained machine learning model.

### Key Calculations

- Inventory Position
- Required Order Quantity
- Affordable Quantity
- Recommended Order Quantity
- Procurement Cost
- Projected Inventory
- Optimization Status

### Approach

Rule-based mathematical calculations and budget-constrained optimization.

### Model Artifact

Not applicable. The module does not require a trained ML model or external training dataset.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, SQL |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost, LightGBM, CatBoost |
| Deep Learning | Artificial Neural Networks |
| Visualization | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| Frontend / Dashboard | Streamlit |
| Testing | Pytest |
| Containerization | Docker |
| Image Registry | Docker Hub |
| Version Control | Git, GitHub |

---

## 🐳 Docker Containerization

The Streamlit application has been containerized using Docker to provide a consistent execution environment across different machines.

### Docker Implementation

- Python 3.11 slim base image.
- Installation of required system libraries, including `libgomp1` for CatBoost.
- Python dependency installation using `requirements.txt`.
- Packaging of application source code, trained models and required datasets.
- Streamlit configured to run on port `8501`.
- `.dockerignore` configured to exclude unnecessary files from the Docker build context.

### 🐳 Docker Commands

```powershell
# 1. Build Docker image
docker build -t agrisupply-intelligence .

# 2. Tag image for Docker Hub
docker tag agrisupply-intelligence sujithvarma/agrisupply-intelligence:v1

# 3. Run container
docker run -d --name agrisupply-app -p 8501:8501 agrisupply-intelligence

# 4. Stop container
docker stop agrisupply-app

# 5. Start existing container
docker start agrisupply-app

# 6. Remove container
docker rm agrisupply-app

# 7. Push image to Docker Hub
docker push sujithvarma/agrisupply-intelligence:v1

# 8. Pull image from Docker Hub
docker pull sujithvarma/agrisupply-intelligence:v1

# 9. Remove local image
docker rmi agrisupply-intelligence
```

**Docker Hub:** https://hub.docker.com/r/sujithvarma/agrisupply-intelligence

**Application:** http://localhost:8501

---

## 🧪 Testing

Automated tests are organized into unit and integration test suites using Pytest.

### Unit Testing

Validates individual module functionality independently.

```powershell
python -m pytest tests/unit/ -v
```

### Integration Testing

Validates interactions between components and module workflows.

```powershell
python -m pytest tests/integration/ -v
```

### Run the Complete Test Suite (Unit testing & Integration testing)

```powershell
python -m pytest tests/ -v
```

---

## 🚀 Development Roadmap

- [x] Project architecture and modular development.
- [x] Agricultural production forecasting.
- [x] Food-grain market arrival forecasting.
- [x] Agricultural supply risk classification.
- [x] Inventory optimization.
- [x] Streamlit dashboard development.
- [x] Unit testing.
- [x] Integration testing.
- [x] Docker containerization.
- [x] Docker Hub image publishing.
- [ ] GitHub Actions CI/CD automation.
- [ ] Cloud deployment.
- [ ] Model monitoring and experiment tracking.

---

## 📌 Project Status

**Four modules implemented | Unit and integration tests completed | Docker containerization completed | Docker Hub image published.**

GitHub Actions automation, cloud deployment and model monitoring remain planned enhancements.

---

## 👨‍💻 Author

**Sujith Varma**

Machine Learning | Applied AI Engineering