'''
Marks → Fail / Average / Pass
Fruits → Apple / Banana / Orange
Animals → Cat / Dog / Horse
'''


import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
data = {
        "Marks": [10,20,30,40,50,60,70,80,90,100],
        "Pass":[0,0,0,1,1,1,1,2,2,2]
        }
df = pd.DataFrame(data)
x = df[["Marks"]]
y = df["Pass"]
x_train, x_test,y_train, y_test = train_test_split(x,y, test_size = 0.2, random_state=42)
model = LogisticRegression(multi_class="multinomial", solver="lbfgs")

model.fit(x_train, y_train)

y_pred = model.predict(x_test)

accuracy = accuracy_score(y_test, y_pred)

print("accuracy:", accuracy)


n=int(input("Enter Marks:"))
new_marks = pd.DataFrame([[n]], columns=["Marks"])

predection = model.predict(new_marks)

if predection[0] == 0:
    print("fail")
elif predection[0] == 1:
    print("Average")
else:
    print("pass")
