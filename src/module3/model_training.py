import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import copy
import joblib
import pickle

from pathlib import Path

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "supply_risk_features.csv"
)

MODEL_DIR = PROJECT_ROOT / "models" / "module3"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_FILE)

print("Dataset shape:", df.shape)


# ==========================================
# 2. SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop(columns=["supply_risk"])
y = df["supply_risk"]

# Check all three classes exist
if set(y.unique()) != {"Low", "Medium", "High"}:
    raise ValueError(
        "Dataset must contain Low, Medium and High classes."
    )


# ==========================================
# 3. CHRONOLOGICAL TRAIN, VALIDATION AND TEST SPLIT
# ==========================================

years = sorted(df["crop_year"].unique())

train_end = int(len(years) * 0.70)
val_end = int(len(years) * 0.80)

train_years = years[:train_end]
val_years = years[train_end:val_end]
test_years = years[val_end:]

train_mask = df["crop_year"].isin(train_years)
val_mask = df["crop_year"].isin(val_years)
test_mask = df["crop_year"].isin(test_years)

X_train = X[train_mask].copy()
X_val = X[val_mask].copy()
X_test = X[test_mask].copy()

y_train = y[train_mask]
y_val = y[val_mask]
y_test = y[test_mask]

print(
    "Training years:",
    train_years[0],
    "to",
    train_years[-1]
)

print(
    "Validation years:",
    val_years[0],
    "to",
    val_years[-1]
)

print(
    "Testing years:",
    test_years[0],
    "to",
    test_years[-1]
)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts())


# ==========================================
# 4. HANDLE MISSING AND INFINITE VALUES
# ==========================================

numeric_cols = X_train.select_dtypes(
    include=np.number
).columns.tolist()

categorical_cols = X_train.select_dtypes(
    exclude=np.number
).columns.tolist()

for data in [X_train, X_val, X_test]:
    data.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )


# Numerical imputation
numeric_medians = {}

for col in numeric_cols:

    median = X_train[col].median()

    if pd.isna(median):
        median = 0

    numeric_medians[col] = median

    X_train[col] = X_train[col].fillna(median)
    X_val[col] = X_val[col].fillna(median)
    X_test[col] = X_test[col].fillna(median)


# Categorical imputation
for col in categorical_cols:

    X_train[col] = X_train[col].fillna("Unknown")
    X_val[col] = X_val[col].fillna("Unknown")
    X_test[col] = X_test[col].fillna("Unknown")


# ==========================================
# 5. ONE-HOT ENCODING
# ==========================================

X_train = pd.get_dummies(X_train)
X_val = pd.get_dummies(X_val)
X_test = pd.get_dummies(X_test)

feature_columns = X_train.columns.tolist()

X_val = X_val.reindex(
    columns=feature_columns,
    fill_value=0
)

X_test = X_test.reindex(
    columns=feature_columns,
    fill_value=0
)


# ==========================================
# 6. ENCODE TARGET LABELS
# ==========================================

label_encoder = LabelEncoder()
label_encoder.fit(y_train)

if set(label_encoder.classes_) != {"Low", "Medium", "High"}:
    raise ValueError(
        "Training data must contain all three risk classes."
    )

y_train = label_encoder.transform(y_train)
y_val = label_encoder.transform(y_val)
y_test = label_encoder.transform(y_test)

print("\nEncoded classes:", label_encoder.classes_)


# ==========================================
# 7. FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

print("Input features:", X_train.shape[1])


# ==========================================
# 8. CONVERT INTO PYTORCH TENSORS
# ==========================================

X_train = torch.tensor(
    X_train,
    dtype=torch.float32
)

X_val = torch.tensor(
    X_val,
    dtype=torch.float32
)

X_test = torch.tensor(
    X_test,
    dtype=torch.float32
)

y_train = torch.tensor(
    y_train,
    dtype=torch.long
)

y_val = torch.tensor(
    y_val,
    dtype=torch.long
)

y_test = torch.tensor(
    y_test,
    dtype=torch.long
)


# ==========================================
# 9. BUILD ANN WITH DROPOUT
# ==========================================

class SupplyRiskANN(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 3)
        )

    def forward(self, x):
        return self.network(x)


torch.manual_seed(42)

model = SupplyRiskANN(X_train.shape[1])


# ==========================================
# 10. LOSS FUNCTION AND OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0001
)


# ==========================================
# 11. REGULARIZATION SETTINGS
# ==========================================

l1_lambda = 0.00001

epochs = 40
patience = 5

best_val_loss = float("inf")
counter = 0
best_weights = None


# ==========================================
# 12. TRAINING LOOP
# ==========================================

for epoch in range(epochs):

    model.train()

    # Forward propagation
    outputs = model(X_train)

    # Classification loss
    classification_loss = criterion(
        outputs,
        y_train
    )

    # L1 regularization
    l1_penalty = sum(
        torch.sum(torch.abs(param))
        for name, param in model.named_parameters()
        if "weight" in name
    )

    loss = classification_loss + l1_lambda * l1_penalty

    # Backpropagation and weight update
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Validation
    model.eval()

    with torch.no_grad():

        val_outputs = model(X_val)

        val_loss = criterion(
            val_outputs,
            y_val
        )

        val_predictions = torch.argmax(
            val_outputs,
            dim=1
        )

        val_accuracy = accuracy_score(
            y_val.numpy(),
            val_predictions.numpy()
        )

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Training Loss: {loss.item():.4f} "
        f"Validation Loss: {val_loss.item():.4f} "
        f"Validation Accuracy: {val_accuracy:.4f}"
    )

    # Early Stopping
    if val_loss.item() < best_val_loss:

        best_val_loss = val_loss.item()
        best_weights = copy.deepcopy(model.state_dict())
        counter = 0

    else:
        counter += 1

    if counter >= patience:

        print("\nEarly Stopping triggered!")
        break


# ==========================================
# 13. RESTORE BEST MODEL
# ==========================================

if best_weights is None:
    raise RuntimeError(
        "Training did not produce a valid model."
    )

model.load_state_dict(best_weights)


# ==========================================
# 14. FINAL TESTING
# ==========================================

model.eval()

with torch.no_grad():

    test_outputs = model(X_test)

    test_predictions = torch.argmax(
        test_outputs,
        dim=1
    )

test_accuracy = accuracy_score(
    y_test.numpy(),
    test_predictions.numpy()
)

print(
    "\nBest Validation Loss:",
    round(best_val_loss, 4)
)

print(
    "Test Accuracy:",
    round(test_accuracy, 4)
)


# ==========================================
# 15. SAVE MODEL AND PREPROCESSING OBJECTS
# ==========================================

torch.save(
    model.state_dict(),
    MODEL_DIR / "supply_risk_ann.pth"
)

joblib.dump(
    label_encoder,
    MODEL_DIR / "label_encoder.pkl"
)

joblib.dump(
    scaler,
    MODEL_DIR / "scaler.pkl"
)

joblib.dump(
    feature_columns,
    MODEL_DIR / "feature_columns.pkl"
)

joblib.dump(
    numeric_cols,
    MODEL_DIR / "numeric_columns.pkl"
)

joblib.dump(
    categorical_cols,
    MODEL_DIR / "categorical_columns.pkl"
)

joblib.dump(
    numeric_medians,
    MODEL_DIR / "numeric_medians.pkl"
)

print(
    "\nANN model and preprocessing objects saved successfully!"
)


# ==========================================
# 16. RANDOM FOREST CLASSIFIER
# ==========================================

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterSampler

print("\n[RANDOM FOREST TRAINING]")


# Prepare data
rf_X_train = scaler.inverse_transform(X_train.numpy())
rf_X_val = scaler.inverse_transform(X_val.numpy())
rf_X_test = scaler.inverse_transform(X_test.numpy())

rf_y_train = y_train.numpy()
rf_y_val = y_val.numpy()
rf_y_test = y_test.numpy()


# Hyperparameter search space
param_grid = {

    "n_estimators": [300, 500],

    "max_depth": [15, 20, 25, 30, None],

    "min_samples_split": [2, 5, 10],

    "min_samples_leaf": [1, 2, 4],

    "max_features": ["sqrt", "log2", 0.3, 0.5]
}


# Generate 5 random combinations
random_configs = list(
    ParameterSampler(
        param_grid,
        n_iter=5,
        random_state=42
    )
)

best_rf_model = None
best_val_accuracy = 0


# Train and select the best model
for i, config in enumerate(random_configs):

    print(
        f"\nConfiguration {i + 1}/5: {config}"
    )

    rf_model = RandomForestClassifier(
        **config,
        random_state=42,
        n_jobs=-1
    )

    rf_model.fit(
        rf_X_train,
        rf_y_train
    )

    # Validation prediction
    rf_val_predictions = rf_model.predict(
        rf_X_val
    )

    val_accuracy = accuracy_score(
        rf_y_val,
        rf_val_predictions
    )

    print(
        f"Validation Accuracy: {val_accuracy:.4f}"
    )

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_rf_model = rf_model


# Save best model
rf_model_path = (
    MODEL_DIR / "supply_risk_random_forest.pkl"
)

with open(rf_model_path, "wb") as file:
    pickle.dump(best_rf_model, file)

print("\nBest Random Forest model selected!")

print(
    f"Best Validation Accuracy: {best_val_accuracy:.4f}"
)


# Final test accuracy
rf_test_predictions = best_rf_model.predict(
    rf_X_test
)

rf_test_accuracy = accuracy_score(
    rf_y_test,
    rf_test_predictions
)

print(
    f"Random Forest Test Accuracy: {rf_test_accuracy:.4f}"
)

print("Random Forest model saved successfully!")


# ==========================================
# 17. XGBOOST CLASSIFIER
# ==========================================

from xgboost import XGBClassifier

print("\n[XGBOOST TRAINING]")


# Prepare data
xgb_X_train = X_train.numpy()
xgb_X_val = X_val.numpy()
xgb_X_test = X_test.numpy()

xgb_y_train = y_train.numpy()
xgb_y_val = y_val.numpy()
xgb_y_test = y_test.numpy()


# Hyperparameter configurations
xgb_configs = [

    {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05
    },

    {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05
    },

    {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.05
    },

    {
        "n_estimators": 300,
        "max_depth": 8,
        "learning_rate": 0.1
    },

    {
        "n_estimators": 500,
        "max_depth": 8,
        "learning_rate": 0.05
    }
]

best_xgb_model = None
best_val_accuracy = 0


# Train and select the best model
for i, config in enumerate(xgb_configs):

    print(
        f"\nConfiguration {i + 1}/{len(xgb_configs)}: {config}"
    )

    xgb_model = XGBClassifier(

        **config,

        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",

        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1,

        tree_method="hist",
        random_state=42,
        n_jobs=-1
    )

    xgb_model.fit(
        xgb_X_train,
        xgb_y_train
    )

    # Validation prediction
    xgb_val_predictions = xgb_model.predict(
        xgb_X_val
    )

    val_accuracy = accuracy_score(
        xgb_y_val,
        xgb_val_predictions
    )

    print(
        f"Validation Accuracy: {val_accuracy:.4f}"
    )

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_xgb_model = xgb_model


# Save the best model
xgb_model_path = (
    MODEL_DIR / "supply_risk_xgboost.pkl"
)

with open(xgb_model_path, "wb") as file:
    pickle.dump(best_xgb_model, file)

print("\nBest XGBoost model selected!")

print(
    f"Best Validation Accuracy: {best_val_accuracy:.4f}"
)


# Test accuracy
xgb_test_predictions = best_xgb_model.predict(
    xgb_X_test
)

xgb_test_accuracy = accuracy_score(
    xgb_y_test,
    xgb_test_predictions
)

print(
    f"XGBoost Test Accuracy: {xgb_test_accuracy:.4f}"
)

print("XGBoost model saved successfully!")
