import numpy as np
from sklearn.neighbors import KNeighborsClassifier

# Training data
X_train = [
    [1, 2],
    [2, 3],
    [3, 1],
    [6, 5],
    [7, 7],
    [8, 6]
]

# Labels
y_train = ['A', 'A', 'A', 'B', 'B', 'B']

# Create model
model = KNeighborsClassifier(n_neighbors=3)

# Train model
model.fit(X_train, y_train)

# Predict
prediction = model.predict([[5, 7]])

print("Predicted class:", prediction[0])