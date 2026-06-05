import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.inspection import DecisionBoundaryDisplay

# Sample data
X = np.array([
    [1, 2],
    [2, 3],
    [3, 4],
    [2, 3],
    [4, 1],
    [6, 7],
    [7, 8],
    [8, 9],
    [8, 7],
    [9, 6]
])

y = np.array([
    0, 0, 0, 0, 0,
    1, 1, 1, 1, 1
])

# Train SVM
model = SVC(kernel="linear")
model.fit(X, y)

# Draw decision boundary automatically
DecisionBoundaryDisplay.from_estimator(
    model,                              #model
    X,                                  #input data
    response_method="predict",          #prediction
    cmap="Pastel1",                     #provides color for 0, 1    
    alpha=0.8                           #transperancy
)

# Plot data points
plt.scatter(
    X[:, 0],   #points x coordinates
    X[:, 1],   #points y coordinates
    c=y,       #gives color to Y coordonates
    s=100,     #size of ppoints
    edgecolors="black"       #edgecolor or border color
)

# Plot a new point
plt.scatter(
    4, 4,
    color="red",
    marker="X",
    s=200,
    label="(4,4)"
)

# Prediction
prediction = model.predict([[4, 4]])
print("Prediction for [4,4] =", prediction[0])

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("SVM Decision Boundary")
plt.legend()
plt.grid(True)
plt.savefig("svc_linear3.jpg")
plt.show()
