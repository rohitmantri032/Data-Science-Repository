import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.metrics import precision_recall_curve

# Load data
data = pd.read_csv(
    r"C:\Users\rohit\OneDrive\Desktop\Data Science\Algorithms\RF\Loan Default Prediction\project\data\loan_data.csv"
)

X = data.drop("loan_default", axis=1)
y = data["loan_default"]

categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

preprocessor = ColumnTransformer(
    [
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features)
    ]
)

pipeline = Pipeline(
    [
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            random_state=42,
            class_weight="balanced"
        ))
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

param_dist = {
    "classifier__n_estimators": [200, 300, 400],
    "classifier__max_depth": [None, 10, 20],
    "classifier__min_samples_split": [2, 5],
    "classifier__max_features": ["sqrt", "log2"]
}

search = RandomizedSearchCV(
    pipeline,
    param_distributions=param_dist,
    n_iter=15,
    cv=3,
    n_jobs=-1,
    random_state=42
)

search.fit(X_train, y_train)

# Default threshold (0.5)
y_pred = search.predict(X_test)

# Probabilities
y_prob = search.predict_proba(X_test)[:, 1]

# Custom threshold
y_pred_custom = (y_prob >= 0.20).astype(int)

print("=== Default Threshold (0.5) ===")
print(classification_report(y_test, y_pred))

print("=== Custom Threshold (0.20) ===")
print(classification_report(y_test, y_pred_custom))

print("ROC-AUC:", roc_auc_score(y_test,  y_prob))




# Extract trained pipeline
best_pipeline = search.best_estimator_

# Get preprocessor and model
preprocessor = best_pipeline.named_steps["preprocessor"]
rf_model = best_pipeline.named_steps["classifier"]

# Feature names after encoding
feature_names = preprocessor.get_feature_names_out()

# Feature importance
importances = rf_model.feature_importances_

# Create importance dataframe
importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values(by="importance", ascending=False)

# Save top features for business / app usage
importance_df.head(20).to_csv("top_feature_importance.csv", index=False)

print("✅ Feature importance saved")

def risk_band(p):
    if p >= 0.40:
        return "High"
    elif p >= 0.25:
        return "Medium"
    else:
        return "Low"
    
output = X_test.copy()
output["application_id"] = range(100000, 100000 + len(output))
output["default_probability"] = y_prob
output["risk_band"] = output["default_probability"].apply(risk_band)
output["model_flag"] = output["risk_band"].isin(["High", "Medium"])

output.to_csv("risk_scored_applications.csv", index=False)

# Save model
joblib.dump(search.best_estimator_, "loan_default_model.pkl")

print("✅ Model trained, evaluated & saved")


# cd "C:\Users\rohit\OneDrive\Desktop\Data Science\Algorithms\RF\Loan Default Prediction\project\training"
# python train_model.py