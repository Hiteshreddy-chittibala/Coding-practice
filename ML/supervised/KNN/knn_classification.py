import numpy as np
from sklearn.neighbors import KNeighborsClassifier

input = np.array([ [150, 8],[170, 7],[140, 9],[220, 3],[250, 2],[230, 4]])
output = np.array(["Apple", "Apple", "Apple","banana","banana","banana"])

model = KNeighborsClassifier(n_neighbors=3)
model.fit(input, output)

new_data = np.array([[990, 9]])
pred = model.predict(new_data)
print(pred)
