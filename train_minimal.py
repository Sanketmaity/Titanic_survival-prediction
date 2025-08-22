# train_minimal.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
import joblib
import json

# Load Kaggle Titanic dataset
data = pd.read_csv("train.csv")

# Select useful features
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Embarked"]
X = data[features]
y = data["Survived"]

# Preprocessing
numeric_features = ["Age", "SibSp", "Parch"]
categorical_features = ["Pclass", "Sex", "Embarked"]

numeric_transformer = SimpleImputer(strategy="median")
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Model pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
])

# Train
model.fit(X, y)

# Save model + features
joblib.dump(model, "model_min.joblib")
with open("feature_list.json", "w") as f:
    json.dump(features, f)

print("✅ Model trained and saved as model_min.joblib")
