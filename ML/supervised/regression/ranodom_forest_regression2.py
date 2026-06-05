import numpy as np
from sklearn.ensemble import RandomForestRegressor
# Training data
X = np.array([[1], [2], [3], [4], [5], [6], [7],[8]])
y = np.array([10, 20, 30, 40, 50, 60, 70, 80])

# Random Forest with 5 trees
model = RandomForestRegressor(
    n_estimators=5,
    random_state=42
)

model.fit(X, y)

# New value to predict
new_data = np.array([[3.5]])
prediction = model.predict(new_data)
print("Forest Prediction:", prediction[0])


print("1 method")
count = 1
for tree in model.estimators_:
    print(f"Tree {count} prediction:",
          tree.predict(new_data)[0])
    count += 1

print("\n")

print("2 method")
for i, tree in enumerate(model.estimators_):
    print(f"Tree {i+1} prediction:",tree.predict(new_data)[0])
