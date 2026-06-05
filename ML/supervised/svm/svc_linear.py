import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

x = np.array([
    [1,2],[2,3],[3,4],[2,3],[4,1],
    [6,7],[7,8],[8,9],[8,7],[9,6]
    ])
y = np.array([
    0,0,0,0,0,
    1,1,1,1,1
    ])

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2, random_state=42)

model = SVC(kernel ='linear')
model.fit(x_train, y_train)

y_pred = model.predict(x_test)
print("accuracy=",accuracy_score(y_test, y_pred))

print("prediction of [4,4]= ", model.predict([[4,4]]))


