import pandas as pd
from sklearn.naive_bayes import GaussianNB

df = pd.DataFrame({
    'hours_studied': [8, 9, 7, 2, 3, 1],
    'attendance': [90, 95, 85, 40, 50, 30],
    'result': [1, 1, 1, 0, 0, 0]   
})

X = df[['hours_studied', 'attendance']]
y = df['result']

model = GaussianNB()
model.fit(X, y)

# New Student Data
new_student = pd.DataFrame({
    'hours_studied': [8],
    'attendance': [92]
})

# Prediction
prediction = model.predict(new_student)
print("Predection", prediction)

probability = model.predict_proba(new_student)
print("\nClass Probabilities:")
print("Fail Probability:", probability[0][0])
print("Pass Probability:", probability[0][1])

if prediction[0] == 1:
    print("\nResult: Pass")
else:
    print("\nResult: Fail")
