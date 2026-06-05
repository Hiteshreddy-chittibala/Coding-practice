#the relationship between the input variable(s) and the output is non-linear

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
B. Regression
x = np.array([[1],[2],[3],[4],[5]])
y = np.array([1, 4, 9, 16, 25])


#chossing degree
degree = 3
#transorming data
poly = PolynomialFeatures(degree = degree)
x_poly = poly.fit_transform(x)        #transform() converts normal input into polynomial format.


#create model
model = LinearRegression()
#train model
model.fit(x_poly,y)


x_new = np.array([[8]])
prediction = poly.transform(x_new)
print(model.predict(prediction)[0])

plt.plot(x,y,marker = 'o', label='data')
plt.title("Polynomial regression")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.show()


'''
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

x = np.array([[1],[2],[3],[4],[5]]).reshape(-1, 1)   #.reshape(-1, 1) → converts into column format
y = np.array([10,17,25,47,76])

# test point for prediction
x_test = np.linspace(1, 5, 100).reshape(-1, 1)   #Creates 100 points between 1 and 5

plt.scatter(x, y, color='black', label='Data')

#chossing degree
degrees = [1,2,3,4,5]
#transorming data
for d in degrees:
    poly = PolynomialFeatures(degree = d)
    
    x_poly = poly.fit_transform(x)
    
    x_test_poly = poly.transform(x_test)   #Converts test points into same polynomial format
    
    model = LinearRegression()
    
    model.fit(x_poly,y)
    
    y_pred = model.predict(x_test_poly)
    
    plt.plot(x_test, y_pred, label=f"Degree {d}") #here it takes colors automatically

plt.title("Polynomial regression - different degrees")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.savefig("diff degress.jpg")
print("saved")
plt.show()


'''


