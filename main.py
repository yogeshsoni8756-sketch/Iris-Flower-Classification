"""
AIA College Assignment: Iris Flower Classification
Model: Logistic Regression
Dataset: Kaggle - Iris Species (UCI)
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load dataset
DATA_PATH = os.path.join("data", "Iris.csv")
df = pd.read_csv(DATA_PATH)

print("\n--- First 5 rows ---")
print(df.head())
print("\nDataset shape:", df.shape)

# 2. Data cleaning
print("\nMissing values before cleaning:\n", df.isnull().sum())
df = df.drop_duplicates()
df = df.dropna()  # remove rows with missing values for this small dataset
df = df.drop(columns=["Id"])  # Id is only an identifier, not a useful feature

# 3. Encode target labels
encoder = LabelEncoder()
df["Species"] = encoder.fit_transform(df["Species"])

# 4. Correlation analysis
correlation = df.corr(numeric_only=True)
print("\nCorrelation matrix:\n", correlation.round(2))

plt.figure(figsize=(7, 5))
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

# 5. Separate features and target
X = df.drop("Species", axis=1)
y = df["Species"]

# 6. Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 7. Scale numerical features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 8. Train model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# 9. Evaluate model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("\n--- Model Evaluation ---")
print(f"Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:\n")
print(classification_report(y_test, predictions, target_names=encoder.classes_))

cm = confusion_matrix(y_test, predictions)
plt.figure(figsize=(6, 4))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=encoder.classes_, yticklabels=encoder.classes_
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# 10. Example prediction
sample = [[5.1, 3.5, 1.4, 0.2]]
sample_scaled = scaler.transform(sample)
predicted_species = encoder.inverse_transform(model.predict(sample_scaled))
print("Example flower prediction:", predicted_species[0])
