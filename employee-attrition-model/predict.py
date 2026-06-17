import pickle
import pandas as pd

with open("attrition_model.pkl", "rb") as f:
    model = pickle.load(f)

employee = pd.DataFrame(
    [[30, 65000, 2, 1, 2]],
    columns=["age", "salary", "years_at_company", "overtime", "job_satisfaction"]
)

prediction = model.predict(employee)

print(prediction)