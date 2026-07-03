import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet

# 🔥 LOAD DATASET (IMPORTANT)
df = pd.read_csv("dataset_v2.csv", header=None)

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

print("Gestures:", y.unique())

# SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 🔥 MODELS
models = {
    "RandomForest": RandomForestClassifier(n_estimators=200),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier()
}

results = []

# 🔥 TRAIN & EVALUATE
for name, model in models.items():
    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    results.append([name, acc, prec, rec, f1])

    print(f"{name} Accuracy:", acc)

    # 🔥 CONFUSION MATRIX
    cm = confusion_matrix(y_test, y_pred)

    plt.figure()
    plt.imshow(cm)
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"{name}_cm.png")
    plt.close()

# RESULTS TABLE
results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score"])

print("\nFinal Results:\n", results_df)

# 🔥 GRAPH
plt.figure()
for metric in ["Accuracy", "Precision", "Recall", "F1 Score"]:
    plt.plot(results_df["Model"], results_df[metric])

plt.title("Model Comparison")
plt.xlabel("Models")
plt.ylabel("Score")
plt.savefig("comparison.png")
plt.close()

# 🔥 CREATE PDF
doc = SimpleDocTemplate("AI_Model_Report.pdf")
styles = getSampleStyleSheet()
content = []

content.append(Paragraph("AI Gesture Recognition Model Report", styles['Title']))
content.append(Spacer(1, 20))

# ADD RESULTS
for _, row in results_df.iterrows():
    text = f"{row['Model']} → Accuracy: {row['Accuracy']:.2f}, Precision: {row['Precision']:.2f}, Recall: {row['Recall']:.2f}, F1 Score: {row['F1 Score']:.2f}"
    content.append(Paragraph(text, styles['Normal']))
    content.append(Spacer(1, 10))

# ADD GRAPH
content.append(Paragraph("Model Comparison Graph", styles['Heading2']))
content.append(Image("comparison.png", width=400, height=300))
content.append(Spacer(1, 20))

# ADD CONFUSION MATRICES
for name in models.keys():
    img_path = f"{name}_cm.png"
    if os.path.exists(img_path):
        content.append(Paragraph(f"{name} Confusion Matrix", styles['Heading2']))
        content.append(Image(img_path, width=400, height=300))
        content.append(Spacer(1, 20))

# BUILD PDF
doc.build(content)

print("\n✅ PDF Generated: AI_Model_Report.pdf")