import pandas as pd
from sklearn.naive_bayes import GaussianNB

data = pd.DataFrame({
    'age':[40,45,39,60,75],
    'glucouse_level':[180,170,190,150,140],
    'Blood_pressure':[90,75,70,75,65],
    'Diabetes':[1,1,1,0,0,]
    })


x = data[['age','glucouse_level','Blood_pressure']]
y = data['Diabetes']

model = GaussianNB()
model.fit(x,y)

new_data = pd.DataFrame({
    'age':[58],
    'glucouse_level':[160],
    'Blood_pressure':[85]
    })

pred = model.predict(new_data)
print("NO" if pred[0] == 1 else "YES")
