
import pandas as pd
import xml.etree.ElementTree as ET

# Read dataset
file = input("Enter file name: ")

if file.endswith(".csv"):
    df = pd.read_csv(file)

elif file.endswith(".json"):
    df = pd.read_json(file)

elif file.endswith(".txt"):
    df = pd.read_csv(file, sep=None, engine="python")

elif file.endswith(".xml"):
    tree = ET.parse(file)
    root = tree.getroot()

    data = []
    for child in root:
        row = {}
        for item in child:
            row[item.tag] = item.text
        data.append(row)

    df = pd.DataFrame(data)

else:
    print("Unsupported file format")
    exit()

# Identify numeric and categorical attributes
numeric = []
categorical = []

for col in df.columns:
    converted = pd.to_numeric(df[col], errors="coerce")

    if converted.notna().all():
        numeric.append(col)
    else:
        categorical.append(col)

print("\nDataset:")
print(df)

print("\nNumeric Attributes:")
print(numeric)

print("\nCategorical Attributes:")
print(categorical)


Name	Age	Salary	City
Rahul	20	25000	Rajkot
Amit	22	30000	Surat
Priya	21	28000	Ahmedabad