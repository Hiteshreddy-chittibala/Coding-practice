import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

x = np.array([[20,20000],[22,22000],[25,30000],[30,50000],[33,70000]])
y = np.array([0,0,1,1,1])

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=42)

model = GradientBoostingClassifier(n_estimators=100, learning_rate =0.1, max_depth=3)
model.fit(x_train, y_train)

y_pred = model.predict(x_test)
acc = accuracy_score(y_test, y_pred)
print("Predictions:", y_pred)
print("Accuracy:", acc)
