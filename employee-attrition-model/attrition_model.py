import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Load data from CSV
df = pd.read_csv("employees.csv")

print("Dataset:")
print(df)

# 2. Select input features
X = df[["age", "salary", "years_at_company", "overtime", "job_satisfaction"]]

# 3. Select target/output column
y = df["left_company"]

# 4. Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 5. Create model
model = LogisticRegression(max_iter=1000)

# 6. Train model
model.fit(X_train, y_train)
import pickle
with open("attrition_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully")

# 7. Make predictions on test data
y_pred = model.predict(X_test)

# 8. Evaluate model
print("\nPredicted:", y_pred.tolist())
print("Actual:   ", y_test.tolist())

accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 9. Predict one new employee
new_employee = pd.DataFrame(
    [[30, 65000, 2, 1, 2]],
    columns=["age", "salary", "years_at_company", "overtime", "job_satisfaction"]
)

prediction = model.predict(new_employee)

if prediction[0] == 1:
    print("\nNew Employee Prediction: Likely to leave company")
else:
    print("\nNew Employee Prediction: Likely to stay")