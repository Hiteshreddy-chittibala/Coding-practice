import pandas as pd
from sklearn.naive_bayes import BernoulliNB

data = pd.DataFrame({
    'assignment':[1,0,1,0,1,0],
    'project':[1,1,1,0,0,0],
    'attendance':[1,0,0,1,1,0],
    'pass':[1,1,1,0,0,0]
    })

x = data[['assignment','project','attendance']]
y = data['pass']

model = BernoulliNB()
model.fit(x,y)

new_data = pd.DataFrame({ 'assignment':[1], 'project':[1], 'attendance':[1]})
pred = model.predict(new_data)
if pred[0] == 1:
    print('PASS')
else:
    print("FAIL")

