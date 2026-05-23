import pandas as pd

# sklearn imports
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# for model save
import joblib

# CSV load
df = pd.read_csv("data/student_placement_dataset.csv")

# Features (input)
X = df.drop("placement", axis=1)

# Target (output)
y = df["placement"]

# Data split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model create
model = RandomForestClassifier()

# MODEL TRAINING
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

# Model save
joblib.dump(model, "model.pkl")

print("Model saved successfully!")


student = [[4.5, 120, 85, 88, 3, 1, 9]]

result = model.predict(student)

print(result)