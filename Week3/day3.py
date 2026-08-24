import pandas as pd

df=pd.read_csv("titanic.csv")
print(df.head())

#basic information:
df.info()

#stats:
print(df.describe())

#missing values:
print("Missing values in the dataset:")
print(df.isnull().sum())

#how many males and females are there in the dataset:
print("Number of males and females in the dataset")
print(df["sex"].value_counts())

import matplotlib.pyplot as plt

plt.hist(df["age"], color="blue", bins=20)
plt.title("Age Distribution of Passengers")
plt.xlabel("Age")
plt.ylabel("Passenger count")
plt.legend(["Age"])
plt.show()

import seaborn as sns
sns.boxplot( y=df["age"], color="magenta")
plt.show()

sns.pairplot( df , hue="survived", palette="coolwarm")
plt.show()

df=pd.DataFrame({
    "Height":[1.6,1.7,2.6],
    "Weight":[60,70,80]
})

corr =df.corr(numeric_only=True)
print("Correlation between Height and Weight:")
print(corr)
sns.heatmap(corr, annot=True, cmap="magma", fmt=".2f")
plt.show()
