import numpy as np
from sklearn.ensemble import RandomForestRegressor

x = np.array([[1000], [1200], [1500], [1800], [2000]])
y = np.array([200000, 240000, 300000, 360000, 400000])

model = RandomForestRegressor(n_estimators = 10, random_state = 42)

model.fit(x,y)

new_house = np.array([[1700]])

pred = model.predict(new_house)
print("prediction = ",pred)


count = 1
for tree in model.estimators_:
    print(f"Tree {count} prediction is", tree.predict(new_house))
    count+=1
