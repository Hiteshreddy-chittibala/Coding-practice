import pandas as pd
from sklearn.linear_model import LogisticRegression

# Create dataset
data = {
        "hours":[1,2,3,4,5,6],
        "pass":[0,0,0,1,1,1]
        }
#create dataframe

df = pd.DataFrame(data)

x = df[["hours"]]

y = df["pass"]

model = LogisticRegression()

model.fit(x,y)

#predection = model.predict([[3]])

prediction = model.predict(
        pd.DataFrame([[3]], columns = ["hours"])
        )

print(prediction)
