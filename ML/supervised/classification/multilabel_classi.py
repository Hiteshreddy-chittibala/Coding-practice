#one input can have MULTIPLE outputs at the same time.

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
import matplotlib.pyplot as plt
x = np.array([
    [10],
    [60],
    [100],
    [170],
    [198],
    [220],
    [270],
    [300]
    ])

y = np.array([
    [0,0,0],
    [0,0,1],
    [0,1,0],
    [0,1,1],
    [1,0,0],
    [1,0,1],
    [1,1,0],
    [1,1,1]

    ])
base_model = LogisticRegression()
model = MultiOutputClassifier(base_model)
model.fit(x,y)

new_mod = np.array([[280]])
prediction = model.predict(new_mod)
print(prediction)
