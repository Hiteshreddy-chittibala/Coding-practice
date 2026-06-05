import numpy as np
from sklearn.linear_model import LinearRegression

x = np.array([
    [1000, 1],
    [2000, 2],
    [3000, 3],
    [4000, 3]
    ])

y = np.array([[20000000, 20000],
              [30000000,30000], 
              [40000000,40000],
              [50000000,50000]
              ])

linear = LinearRegression()
linear.fit(x,y)

pred = linear.predict([[6000, 5],[5000, 4],[7000, 6] ])

for i in range(len(pred)):
    print(f"The House {i+1} cost is {pred[i][0]} and rent is {pred[i][1]}")

