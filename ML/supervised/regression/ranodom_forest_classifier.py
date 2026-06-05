import numpy as np
from sklearn.ensemble import RandomForestClassifier

x = np.array([10,20,30,40,50,60]).reshape(-1,1)

y = np.array([
    "Low",
    "Low",
    "Medium",
    "Medium",
    "High",
    "High"
    ])

model = RandomForestClassifier(n_estimators = 10, random_state = 42)

model.fit(x,y)

new_pre = np.array([[90]])
prediction = model.predict(new_pre)
print("prediction = ",prediction)

count = 1
for tree in model.estimators_:
    print(f"Tree {count} prediction is ", tree.predict(new_pre))
    count += 1
