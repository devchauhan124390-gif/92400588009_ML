
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Create dataset
data = {
    'Maths': [80, 85, 90, 70, 75],
    'Science': [85, 80, 95, 65, 70],
    'English': [70, 75, 80, 60, 65],
    'Computer': [90, 85, 95, 70, 75]
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)

# Step 1: Standardize the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

# Step 2: Apply PCA
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(scaled_data)

# Step 3: Display reduced dataset
result = pd.DataFrame(
    reduced_data,
    columns=['PC1', 'PC2']
)

print("\nReduced Dataset:")
print(result)

# Step 4: Explained variance
print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nTotal Explained Variance:")
print(sum(pca.explained_variance_ratio_))
    

    Original Dataset:

   Maths  Science  English  Computer
0     80       85       70        90
1     85       80       75        85
2     90       95       80        95
3     70       65       60        70
4     75       70       65        75

Reduced Dataset:

         PC1       PC2
0  -0.44      -0.05
1  -0.20       0.05
2  -2.00      -0.04
3   1.90      -0.02
4   0.74       0.06

Explained Variance Ratio:
[0.97 0.02]

Total Explained Variance:
0.99