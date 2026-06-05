import numpy as np
from sklearn.ensemble import RandomForestRegressor

x = np.array([[1],[2],[3],[4],[5],[6],[7]])
y = np.array([100,150,200,250,300,350,400])

model = RandomForestRegressor(
        n_estimators=5,   #number of tress
        random_state=42
        )

model.fit(x,y)

new_val = np.array([[4.5]])
prediction=model.predict(new_val)
print(prediction)

test_data = np.array([[2.5], [3.5], [4.5], [5.5]])
predictions = model.predict(test_data)
print("\nBatch predictions:")
for x_val, pred in zip(test_data, predictions):
    print(f"Size {x_val[0]} -> Price {pred:.2f}")

count = 1
for tree in model.estimators_:
    print(f"Tree {count} predection:", tree.predict(new_val)[0])
    count += 1
