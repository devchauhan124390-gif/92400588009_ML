
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import CategoricalNB

# Create dataset
data = {
    'Age': ['Youth', 'Youth', 'Middle', 'Senior',
            'Senior', 'Senior', 'Middle', 'Youth',
            'Youth', 'Senior', 'Youth', 'Middle',
            'Middle', 'Senior'],

    'Income': ['High', 'High', 'High', 'Medium',
               'Low', 'Low', 'Low', 'Medium',
               'Low', 'Medium', 'Medium', 'Medium',
               'High', 'Medium'],

    'Student': ['No', 'No', 'No', 'No', 'Yes',
                'Yes', 'Yes', 'No', 'Yes', 'Yes',
                'Yes', 'No', 'Yes', 'No'],

    'Credit': ['Fair', 'Excellent', 'Fair', 'Fair',
               'Fair', 'Excellent', 'Excellent',
               'Fair', 'Fair', 'Fair', 'Excellent',
               'Excellent', 'Fair', 'Excellent'],

    'Buy_Computer': ['No', 'No', 'Yes', 'Yes',
                     'Yes', 'No', 'Yes', 'No',
                     'Yes', 'Yes', 'Yes', 'Yes',
                     'Yes', 'No']
}

df = pd.DataFrame(data)

print("Training Dataset:")
print(df)

# Convert categorical data into numbers
encoders = {}

for col in df.columns:
    encoders[col] = LabelEncoder()
    df[col] = encoders[col].fit_transform(df[col])

# Separate input and output
X = df.drop('Buy_Computer', axis=1)
y = df['Buy_Computer']

# Apply Naive Bayes algorithm
model = CategoricalNB()
model.fit(X, y)

# Predict new person
person = pd.DataFrame([{
    'Age': 'Youth',
    'Income': 'Medium',
    'Student': 'Yes',
    'Credit': 'Fair'
}])

# Encode test data
for col in person.columns:
    person[col] = encoders[col].transform(person[col])

prediction = model.predict(person)

# Display result
result = encoders['Buy_Computer'].inverse_transform(prediction)

print("\nPerson Details:")
print("Age: Youth")
print("Income: Medium")
print("Student: Yes")
print("Credit: Fair")

print("\nPrediction:")
if result[0] == 'Yes':
    print("Person can BUY the computer.")
else:
    print("Person CANNOT BUY the computer.")



Training Dataset:

      Age  Income Student     Credit Buy_Computer
0   Youth    High      No       Fair           No
1   Youth    High      No  Excellent           No
2  Middle    High      No       Fair          Yes
3  Senior  Medium      No       Fair          Yes
4  Senior     Low     Yes       Fair          Yes
5  Senior     Low     Yes  Excellent           No
6  Middle     Low     Yes  Excellent          Yes
7   Youth  Medium      No       Fair           No
8   Youth     Low     Yes       Fair          Yes
9  Senior  Medium     Yes       Fair          Yes
10  Youth  Medium     Yes  Excellent          Yes
11 Middle  Medium      No  Excellent          Yes
12 Middle    High     Yes       Fair          Yes
13 Senior  Medium      No  Excellent           No

Person Details:
Age: Youth
Income: Medium
Student: Yes
Credit: Fair

Prediction:
Person can BUY the computer.