
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Create dataset
data = {
    'Age': [22, 25, 47, 52, 46, 56, 23, 30, 35, 40],
    'Salary': [20000, 25000, 50000, 60000, 45000,
               70000, 22000, 30000, 35000, 40000],
    'Buy': ['No', 'No', 'Yes', 'Yes', 'Yes',
            'Yes', 'No', 'No', 'Yes', 'Yes']
}

df = pd.DataFrame(data)

print("Given Dataset:")
print(df)

# Input and output
X = df[['Age', 'Salary']]
y = df['Buy']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create KNN model
model = KNeighborsClassifier(n_neighbors=3)

# Train model
model.fit(X_train, y_train)

# Predict new data
new_person = [[28, 28000]]

result = model.predict(new_person)

print("\nNew Person Details:")
print("Age: 28")
print("Salary: 28000")

print("\nPrediction:")
print("Buy:", result[0])

# Accuracy
print("\nAccuracy:",
      model.score(X_test, y_test) * 100, "%")
