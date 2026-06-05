#Linear Regression finds a straight line relationship between input (X) and output (y).
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


x = np.array([[1],[2],[3],[4],[5],[6],[7]])
y = np.array([10,20,30,40,50,60,70])

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(x_train,y_train)
new = float(input("Enter the Number:"))
prediction = model.predict([[new]])
print(prediction)
