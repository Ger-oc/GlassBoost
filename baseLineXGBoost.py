import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from xgboost import XGBClassifier

df = pd.read_csv("diabetes_binary_5050split_health_indicators_BRFSS2015.csv")

# Define features (X) and target (y)
y = df["Diabetes_binary"].astype(int)
X = df.drop("Diabetes_binary", axis=1)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# Train a basic XGBoost model
model = XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion matrix and specificity
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

if cm.shape == (2, 2):
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp)
    print(f"\nSpecificity (True Negative Rate): {specificity:.4f}")
else:
    print("⚠Could not compute specificity: non-binary classification detected.")

# Optional: Save predictions to CSV
output = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred
})
output.to_csv("xgboost_binary_predictions.csv", index=False)
print("\nPredictions saved to xgboost_binary_predictions.csv")
