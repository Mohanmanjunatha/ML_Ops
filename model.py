import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = {
    "age": [22, 25, 47, 52, 46, 56, 23, 40, 60, 35],
    "salary": [25000, 32000, 80000, 90000, 75000, 100000, 28000, 65000, 120000, 50000],
    "visited_website": [1, 1, 1, 0, 1, 0, 1, 1, 0, 1],
    "bought_product": [0, 0, 0, 1, 1, 1, 0, 1, 1, 0]
}

df = pd.DataFrame(data)

X = df[["age", "salary", "visited_website"]]
y = df["bought_product"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Predicted:", y_pred.tolist())
print("Actual:   ", y_test.tolist())
print("Accuracy:", accuracy_score(y_test, y_pred))

new_customer = pd.DataFrame([[30, 60000, 1]], columns=["age", "salary", "visited_website"])
prediction = model.predict(new_customer)

if prediction[0] == 1:
    print("New customer prediction: Will buy")
else:
    print("New customer prediction: Will not buy")
