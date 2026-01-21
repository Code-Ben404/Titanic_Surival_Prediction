import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# 1. Load Data (Locally to avoid 404 errors)
current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, 'titanic.csv')

print(f"Loading dataset from: {file_path}")
if not os.path.exists(file_path):
    print("ERROR: 'titanic.csv' not found! Please download it to the 'model' folder.")
    exit()

df = pd.read_csv(file_path)

# 2. Feature Selection (We need exactly 5 features)
# Selected: Pclass, Sex, Age, Fare, Embarked
features = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked']
target = 'Survived'

# Keep only necessary columns
df = df[features + [target]]

# 3. Preprocessing
print("Preprocessing data...")

# a. Handling Missing Values
# Fill missing Age with median
df['Age'] = df['Age'].fillna(df['Age'].median())
# Fill missing Fare with median (rare, but possible)
df['Fare'] = df['Fare'].fillna(df['Fare'].median())
# Fill missing Embarked with the most common value (mode)
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# b. Encoding Categorical Variables
# Sex: Male -> 0, Female -> 1
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# Embarked: C -> 0, Q -> 1, S -> 2
# We map this manually to ensure consistency in the Web App later
embarked_mapping = {'C': 0, 'Q': 1, 'S': 2}
df['Embarked'] = df['Embarked'].map(embarked_mapping)

# 4. Train/Test Split
X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Train Model (Random Forest Classifier)
print("Training Random Forest Classifier...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Evaluation
print("Evaluating Model...")
y_pred = model.predict(X_test)

# Print Classification Report (Required by project instructions)
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))
print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.2f}")

# 7. Save Model
save_path = os.path.join(current_dir, 'titanic_survival_model.pkl')
joblib.dump(model, save_path)
print(f"\nModel saved successfully to: {save_path}")

# 8. Reload Demonstration (Required by project instructions)
print("Verifying model reload...")
loaded_model = joblib.load(save_path)
print("Model reloaded successfully.")