import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 🔥 LOAD NEW DATASET
df = pd.read_csv("dataset_v2.csv", header=None)

# Split features and labels
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# 🔍 Show all gestures
print("Gestures in dataset:")
print(y.unique())

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 🔥 Train model (slightly stronger)
model = RandomForestClassifier(
    n_estimators=300,   # more trees → better accuracy
    max_depth=12,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

# Detailed report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# 🔥 SAVE NEW MODEL
joblib.dump(model, "gesture_model_v3.pkl")

print("\n✅ Model trained and saved as gesture_model_v3.pkl")