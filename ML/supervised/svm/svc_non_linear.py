import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Non-linear pattern data
X = np.array([
    [1, 1], [1, 2], [2, 1], [2, 2],
    [6, 6], [7, 6], [6, 7], [7, 7],
    [3, 7], [4, 6], [6, 3], [7, 4]
    ])

y = np.array([
    0, 0, 0, 0,
    1, 1, 1, 1,
    0, 0, 1, 1
    ])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# RBF kernel handles non-linear data
model = SVC(kernel='rbf', C=10, gamma=0.5)       #kernel converts 2d to 3d, c=punishment, gamma is influence
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Prediction for [5,5]:", model.predict([[5, 5]]))
