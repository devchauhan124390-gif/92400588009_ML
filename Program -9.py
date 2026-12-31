
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# Create dataset
data = {
    'CGPA': ['High', 'Low', 'High', 'Medium', 'Low',
             'High', 'Medium', 'High', 'Low', 'Medium'],

    'Internship': ['Yes', 'No', 'Yes', 'No', 'Yes',
                   'Yes', 'No', 'No', 'No', 'Yes'],

    'Communication': ['Good', 'Poor', 'Good', 'Good', 'Poor',
                      'Good', 'Poor', 'Good', 'Poor', 'Good'],

    'Job': ['Yes', 'No', 'Yes', 'No', 'No',
            'Yes', 'No', 'Yes', 'No', 'Yes']
}

df = pd.DataFrame(data)

print("Given Dataset:")
print(df)

# Convert text into numbers
le = LabelEncoder()

for col in df.columns:
    df[col] = le.fit_transform(df[col])

# Input and output
X = df[['CGPA', 'Internship', 'Communication']]
y = df['Job']

# Create Decision Tree
model = DecisionTreeClassifier(criterion='entropy')

# Train model
model.fit(X, y)

# Test candidate
candidate = [[1, 1, 1]]

# Prediction
result = model.predict(candidate)

if result[0] == 1:
    print("\nJob Offered: YES")
else:
    print("\nJob Offered: NO")




Given Dataset:

     CGPA Internship Communication Job
0    High       Yes          Good  Yes
1     Low        No          Poor   No
2    High       Yes          Good  Yes
3  Medium        No          Good   No
4     Low       Yes          Poor   No
5    High       Yes          Good  Yes
6  Medium        No          Poor   No
7    High        No          Good  Yes
8     Low        No          Poor   No
9  Medium       Yes          Good  Yes

Job Offered: YES