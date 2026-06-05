import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

x = np.array([
    [1,2],[2,3],[3,4],[2,3],[4,1],
    [6,7],[7,8],[8,9],[8,7],[9,6]
])
y = np.array([0,0,0,0,0,1,1,1,1,1])

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

model = SVC(kernel='linear')
model.fit(x_train, y_train)

print("accuracy=", accuracy_score(y_test, model.predict(x_test)))
new_val = np.array([[4,4], [6,6]])
print(f"prediction of {new_val}=", model.predict(new_val))

# -------------------------
# Plotting
# -------------------------
plt.figure(figsize=(7,5))

# scatter plot of points
for label in np.unique(y):
    plt.scatter(x[y == label, 0], x[y == label, 1], label=f"Class {label}")

# plot test point
plt.scatter(4, 4, color='red', marker='x', s=100, label='(4,4)')
plt.scatter(6, 6, color='orange', marker='o', s=100, label='(6,6)')

# decision boundary
w = model.coef_[0]
b = model.intercept_[0]
print("b=",b)
x1 = np.linspace(0, 10, 100)
y1 = -(w[0] * x1 + b) / w[1]

plt.plot(x1, y1, 'k-', label='Decision boundary')

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("SVM Linear Decision Boundary")
plt.legend()
plt.grid(True)
plt.savefig("svm_linear2.jpg")
plt.show()
