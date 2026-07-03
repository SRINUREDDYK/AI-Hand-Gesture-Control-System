import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
df = pd.read_csv("dataset.csv", header=None)

# Split features and labels
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Show all gesture classes (for checking)
print("Gestures in dataset:", y.unique())

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=200)
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)

# Save model (NEW FILE)
joblib.dump(model, "gesture_model_v2.pkl")

print("✅ Model trained and saved as gesture_model_v2.pkl")