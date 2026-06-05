import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
# sample dataset
data = pd.DataFrame({
    "Name": ["Ram", "Sita", "Ravi", "Geeta"],
    "Gender": ["Male", "Female", "Male", "Female"],
    "Age": [25, np.nan, 35, 120],
    "Salary": [50000, 60000, np.nan, 70000],
    "City": ["Hyderabad", "chennai", np.nan, "Hyderabad"]
})

print("Original Dataset:")
print(data)


print("\n-- Missing Values Filling --")

# fill missing age with mean
data["Age"] = data["Age"].fillna(data["Age"].mean())
#data["Age"] = data["Age"].fillna(0)
# fill missing salary with mean
data["Salary"] = data["Salary"].fillna(data["Salary"].mean())

# fill missing city with mode
data["City"] = data["City"].fillna(data["City"].mode()[0])

print(data)


#encoder changes the text to numric
print("--Enocder--")
le_gender = LabelEncoder()
data["Gender"] = le_gender.fit_transform(data["Gender"])

le_name = LabelEncoder()
data["Name"] = le_name.fit_transform(data["Name"])

le_city = LabelEncoder()
data["City"] = le_city.fit_transform(data["City"])
print(data)


