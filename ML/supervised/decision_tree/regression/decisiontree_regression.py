'''
It is a method to predict a number (like price, salary, marks) by asking a series of YES/NO questions.
'''



import numpy as np

from sklearn.tree import DecisionTreeRegressor

x = np.array([[1],[2],[3],[4],[5]])
y = np.array([1000,2000,3000,4000,5000])

model = DecisionTreeRegressor()
model.fit(x,y)

prediction = model.predict([[3.4]])
print("3.4=",prediction[0])
prediction = model.predict([[3.8]])
print("3.8=",prediction[0])
prediction = model.predict([[4.1]])
print("4.1=",prediction[0])
prediction = model.predict([[4.6]])
print("4.6=",prediction[0])
prediction = model.predict([[5.9]])
print("5.9=",prediction[0])

