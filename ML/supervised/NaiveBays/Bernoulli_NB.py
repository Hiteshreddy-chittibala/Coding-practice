import pandas as pd
from sklearn.naive_bayes import BernoulliNB

data = pd.DataFrame({
    'free':  [1, 1, 0, 0, 1, 0],
    'win':   [1, 0, 1, 0, 1, 0],
    'offer': [1, 1, 0, 0, 1, 0],
    'spam':  [1, 1, 0, 0, 1, 0]
    })

x = data[['free', 'win', 'offer']]
y = data['spam']

model = BernoulliNB()
model.fit(x, y)

new_email = pd.DataFrame({
    'free': [1],
    'win': [1],
    'offer': [0]
    })

pred = model.predict(new_email)

if pred[0] == 1:
    print("Spam")
else:
    print("Not Spam")
