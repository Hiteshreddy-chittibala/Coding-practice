import numpy as np
from sklearn.tree import DecisionTreeClassifier

x = np.array([
    [0,0],  #sunny, low
    [0,1],  #suuny, high
    [1,0],  #rainy, low
    [1,1]   #rainy, high
    ])

y = np.array([
    "play",
    "Don't play",
    "play",
    "Don't play"
    ])

model = DecisionTreeClassifier()
model.fit(x,y)

pred = model.predict([[1,0]])
print(pred)
