from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

data = ["songs are good", "action movies are good", "some movies are bad", "some songs are very worst"]
labels = [1,1,0,0]

vectorizer = CountVectorizer()
x = vectorizer.fit_transform(data)

model = MultinomialNB()
model.fit(x,labels)

#new_data = ["some different movies and songs are not interesting"]
new_data = ["some movies are not good"]
new_x = vectorizer.transform(new_data)
prediction = model.predict(new_x)
print(f'It says abot movies and songs are good or bad: {"BAD" if prediction[0] == 1 else "GOOD"}')
