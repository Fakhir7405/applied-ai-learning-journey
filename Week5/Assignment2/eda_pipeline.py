import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# ==========================
# 1. Load Dataset
# ==========================

df = pd.read_csv("Titanic-Dataset.csv")

print("\nDataset Shape:")
print(df.shape)


print("\nFirst 5 Rows:")
print(df.head())


# ==========================
# 2. Exploratory Data Analysis
# ==========================

print("\nDataset Information:")
print(df.info())


print("\nStatistical Summary:")
print(df.describe())


print("\nMissing Values:")
print(df.isnull().sum())


print("\nDuplicate Rows:")
print(df.duplicated().sum())


# ==========================
# 3. Data Visualization
# ==========================

plt.figure(figsize=(8,5))
sns.histplot(df["Age"], kde=True)
plt.title("Age Distribution")
plt.savefig("age_distribution.png")
plt.close()


plt.figure(figsize=(8,5))
sns.countplot(
    data=df,
    x="Survived"
)
plt.title("Survival Distribution")
plt.savefig("survival_distribution.png")
plt.close()


plt.figure(figsize=(10,6))
sns.heatmap(
    df.corr(numeric_only=True),
    annot=True
)
plt.title("Feature Correlation")
plt.savefig("correlation_matrix.png")
plt.close()


# ==========================
# 4. Remove Duplicates
# ==========================

df.drop_duplicates(
    inplace=True
)


# ==========================
# 5. Feature Selection
# ==========================

features = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked"
]


X = df[features]


# Target

y = df["Survived"]


# ==========================
# 6. Feature Engineering
# ==========================

X["FamilySize"] = (
    X["SibSp"] +
    X["Parch"] +
    1
)


X.drop(
    columns=["SibSp", "Parch"],
    inplace=True
)


# ==========================
# 7. Define Columns
# ==========================

numeric_features = [
    "Pclass",
    "Age",
    "Fare",
    "FamilySize"
]


categorical_features = [
    "Sex",
    "Embarked"
]


# ==========================
# 8. Create Preprocessing Pipelines
# ==========================


numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)


categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)



# Combine pipelines

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),

        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)



# ==========================
# 9. Apply Preprocessing
# ==========================

X_processed = preprocessor.fit_transform(X)


print("\nProcessed Data Shape:")
print(X_processed.shape)



# ==========================
# 10. Save Processed Dataset
# ==========================

processed_df = pd.DataFrame(
    X_processed.toarray()
    if hasattr(X_processed, "toarray")
    else X_processed
)


processed_df["Survived"] = y.values


processed_df.to_csv(
    "processed_titanic.csv",
    index=False
)


print("\nPreprocessing Completed Successfully!")
print("Saved as processed_titanic.csv")