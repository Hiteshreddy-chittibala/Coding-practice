import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

df = pd.DataFrame({
    'email':[
    "free money win",
    "win cash prize",
    "free gift offer",
    "meeting at 10 am",
    "project submission today",
    "team discussion tomorrow"
    ],
    'labels':[1,1,1,0,0,0]
    })

vectorizer = CountVectorizer()
x = vectorizer.fit_transform(df['email'])

y = df['labels']

model = MultinomialNB()
model.fit(x,y)

# New email
new_email = pd.Series(["free cash win"])

new_x = vectorizer.transform(new_email)

prediction = model.predict(new_x)
print("Spam" if prediction[0] == 1 else "Not Spam")
