
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif

# Create dataset
data = {
    'Name': ['Rahul', 'Amit', 'Priya', 'Neha', 'Raj'],
    'Age': [20, 22, None, 24, 21],
    'Salary': [25000, 30000, 28000, None, 35000],
    'City': ['Rajkot', 'Surat', 'Rajkot', 'Ahmedabad', 'Surat'],
    'Result': [1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)

# 1. Removing Null Data
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Salary'] = df['Salary'].fillna(df['Salary'].mean())

print("\nAfter Removing Null Data:")
print(df)

# 2. Rescaling Data
scaler = MinMaxScaler()
df[['Age', 'Salary']] = scaler.fit_transform(
    df[['Age', 'Salary']]
)

print("\nAfter Rescaling Data:")
print(df)

# 3. Encoding Data
encoder = LabelEncoder()
df['City'] = encoder.fit_transform(df['City'])

print("\nAfter Encoding Data:")
print(df)

# 4. Feature Selection
X = df[['Age', 'Salary', 'City']]
y = df['Result']

selector = SelectKBest(score_func=f_classif, k=2)
selector.fit(X, y)

selected = X.columns[selector.get_support()]

print("\nSelected Features:")
print(list(selected))

print("\nFinal Dataset:")
print(df)


Original Dataset:
    Name   Age   Salary       City  Result
0  Rahul  20.0  25000.0     Rajkot       1
1   Amit  22.0  30000.0      Surat       0
2  Priya   NaN  28000.0     Rajkot       1
3   Neha  24.0      NaN  Ahmedabad       0
4    Raj  21.0  35000.0      Surat       1

After Removing Null Data:
    Name   Age   Salary       City  Result
0  Rahul  20.0  25000.0     Rajkot       1
1   Amit  22.0  30000.0      Surat       0
2  Priya  21.75 28000.0     Rajkot       1
3   Neha  24.0  30750.0  Ahmedabad       0
4    Raj  21.0  35000.0      Surat       1

After Rescaling Data:
    Name       Age    Salary       City  Result
0  Rahul  0.000000  0.000000     Rajkot       1
1   Amit  0.500000  0.500000      Surat       0
2  Priya  0.437500  0.300000     Rajkot       1
3   Neha  1.000000  0.575000  Ahmedabad       0
4    Raj  0.250000  1.000000      Surat       1

After Encoding Data:
    Name       Age    Salary  City  Result
0  Rahul  0.000000  0.000000     1       1
1   Amit  0.500000  0.500000     2       0
2  Priya  0.437500  0.300000     1       1
3   Neha  1.000000  0.575000     0       0
4    Raj  0.250000  1.000000     2       1

Selected Features:
['Age', 'Salary']

Final Dataset:
    Name       Age    Salary  City  Result
0  Rahul  0.000000  0.000000     1       1
1   Amit  0.500000  0.500000     2       0
2  Priya  0.437500  0.300000     1       1
3   Neha  1.000000  0.575000     0       0
4    Raj  0.250000  1.000000     2       1