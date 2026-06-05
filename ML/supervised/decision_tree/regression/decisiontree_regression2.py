import numpy as np

from sklearn.tree import DecisionTreeRegressor

x = np.array([
    [100],
    [300],
    [600],
    [1000]
    ])

y = np.array([
    100000,
    200000,
    300000,
    400000
    ])

model = DecisionTreeRegressor()
model.fit(x,y)

test_values = np.array([
    [200],
    [50],
    [500],
    [700],
    [1200]
    ])
prediction = model.predict(test_values)


for i in range(len(test_values)):
    print('Area:', test_values[i][0], '->predicted score:',prediction[i])
