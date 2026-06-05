'''
0 or 1
Yes or No
True or False
Pass or Fail
'''
#pass or fail
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


data = {
        "Subjects":[1,2,3,4,5,6,7],
        "pass":[0,0,0,1,1,1,1]
        }

df = pd.DataFrame(data)

x = df[["Subjects"]]
y = df["pass"]

x_train, x_test, y_train,y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state = 42
        )


model = LogisticRegression()
model.fit(x_train, y_train)


new_sub = pd.DataFrame([[7]], columns=["Subjects"])
prediction = model.predict(new_sub)

if prediction[0] == 1:
    print("pass")
else:
    print("fail")

