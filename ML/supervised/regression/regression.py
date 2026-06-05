from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# House sizes
X = [[500], [1000], [1500], [2000], [2500]]

# House prices
y = [1000000, 2000000, 3000000, 4000000, 5000000]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create regression model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict prices
predictions = model.predict(X_test)

print("Predicted Prices:", predictions)

# Predict new house price
new_house = int(input("enter sq.ft:"))
predicted_price = model.predict([[new_house]])

print(f"Predicted price for{predicted_price}  sq.ft house: {predicted_price[0]}")
