from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Data
X = [[1], [2], [3], [4], [5]]
y = [0, 0, 0, 1, 1]

# Model
model = DecisionTreeClassifier()
model.fit(X, y)

# Predictions
y_pred = model.predict(X)

# Metrics
print("Accuracy:", accuracy_score(y, y_pred))   #90 correct out of 100 → 90% accuracy
print("Precision:", precision_score(y, y_pred))
print("Recall:", recall_score(y, y_pred))
print("F1 Score:", f1_score(y, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y, y_pred))
