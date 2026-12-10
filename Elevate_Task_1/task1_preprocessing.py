# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("titanic.csv")

# Display first five rows
print("FIRST FIVE ROWS:")
print(df.head())

# Dataset information
print("\nDATASET INFORMATION:")
df.info()

# Dataset shape
print("\nDATASET SHAPE:")
print(df.shape)

# Column names
print("\nCOLUMN NAMES:")
print(df.columns)

# Statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe())

# Missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

#%% STEP 2: HANDLE MISSING VALUES

# Fill missing Age values with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing Embarked values with mode
df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)

# Drop Cabin column
df.drop(columns=["Cabin"], inplace=True)

# Check missing values again
print("\nMISSING VALUES AFTER CLEANING:")
print(df.isnull().sum())

# %%STEP 3: CATEGORICAL ENCODING

# Convert Sex into numerical values
df["Sex"] = df["Sex"].map({
    "male": 1,
    "female": 0
})

# Apply One-Hot Encoding to Embarked
df = pd.get_dummies(
    df,
    columns=["Embarked"],
    dtype=int
)

# Display encoded data
print("\nDATA AFTER ENCODING:")
print(df.head())

# Display new column names
print("\nUPDATED COLUMNS:")
print(df.columns)


#%% STEP 4: NORMALIZATION VS STANDARDIZATION

from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Keep original cleaned values for comparison
features = df[["Age", "Fare"]].copy()

# Normalization
minmax = MinMaxScaler()
normalized = minmax.fit_transform(features)

# Standardization
standard = StandardScaler()
standardized = standard.fit_transform(features)

# Display results
print("\nNORMALIZED DATA:")
print(pd.DataFrame(normalized, columns=["Age", "Fare"]).head())

print("\nSTANDARDIZED DATA:")
print(pd.DataFrame(standardized, columns=["Age", "Fare"]).head())


#%% STEP 5: OUTLIER DETECTION

# Create boxplot for Fare
plt.figure(figsize=(8, 5))

sns.boxplot(x=df["Fare"])

plt.title("Outlier Detection in Fare")
plt.xlabel("Fare")

plt.show()

# Calculate Q1 and Q3
Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)

# Calculate IQR
IQR = Q3 - Q1

# Calculate lower and upper limits
lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print("\nOUTLIER LIMITS:")
print("Lower limit:", lower_limit)
print("Upper limit:", upper_limit)

# Identify outliers
outliers = df[
    (df["Fare"] < lower_limit) |
    (df["Fare"] > upper_limit)
]

print("\nNUMBER OF OUTLIERS:")
print(len(outliers))

# Calculate Q1 and Q3
Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)

# Calculate IQR
IQR = Q3 - Q1

# Calculate limits
lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print("\nOUTLIER LIMITS:")
print("Lower limit:", lower_limit)
print("Upper limit:", upper_limit)

# Identify outliers
outliers = df[
    (df["Fare"] < lower_limit) |
    (df["Fare"] > upper_limit)
]

print("\nNumber of outliers:", len(outliers))

# Remove outliers
df_cleaned = df[
    (df["Fare"] >= lower_limit) &
    (df["Fare"] <= upper_limit)
].copy()

print("\nBEFORE REMOVAL:", df.shape)
print("AFTER REMOVAL:", df_cleaned.shape)

# Remove Fare outliers
df_cleaned = df[
    (df["Fare"] >= lower_limit) &
    (df["Fare"] <= upper_limit)
].copy()

print("\nDATASET BEFORE OUTLIER REMOVAL:", df.shape)

print("DATASET AFTER OUTLIER REMOVAL:", df_cleaned.shape)

#%% STEP 6: SAVE CLEANED DATASET

# Save the final cleaned dataset
df_cleaned.to_csv("cleaned_titanic.csv", index=False)

print("\nFINAL DATASET SAVED SUCCESSFULLY!")

print("Final dataset shape:", df_cleaned.shape)

# Check missing values in final dataset
print("\nFINAL MISSING VALUES:")
print(df_cleaned.isnull().sum())