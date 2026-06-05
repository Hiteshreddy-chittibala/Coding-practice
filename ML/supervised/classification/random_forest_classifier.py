import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
df = pd.read_excel("/home/hiteshreddy/opencv/basic/supervised/classification/student_database_100.xlsx")

x = df[["Hours_Studied", "Attendance_Percent"]]
y = df["Result"]
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(x_train, y_train)

predict = model.predict(x_test)

accuracy = accuracy_score(y_test, predict)
print("Accuracy =", accuracy)

# New prediction
new_pred = model.predict([[6, 82]])
print("New Prediction =", new_pred)

# Save model
joblib.dump(model, "randomForest_std_data.pkl")
print("Model saved successfully")

import joblib
import pandas as pd

# Load saved model
model = joblib.load("randomForest_std_data.pkl")
# New data
student = pd.DataFrame([[9,56]])

result = model.predict(student)
print(result)


