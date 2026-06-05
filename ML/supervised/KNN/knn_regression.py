import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
x = np.array([[500], [750], [950], [1000],[1250]])
y = np.array([150, 200, 250, 300, 350])

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = KNeighborsRegressor(n_neighbors=2)
model.fit(x_train, y_train)

# Predict
y_pred = model.predict(x_test)

print("Predictions:", y_pred)
print("MSE:", mean_squared_error(y_test, y_pred))

predicted = model.predict([[1100]])
print("Predicted value:", predicted[0])
