import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

df=pd.read_csv("sales.csv")
print(df.head())

#line chart
plt.plot(df["Month"], df["Sales"], marker='o')
plt.title("Monthly Sales")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.show()

#bar chart
plt.bar(df["Month"], df["Sales"], color='orange', width=0.8)
plt.title("Monthly Sales")
plt.xlabel("Month")
plt.xticks(rotation=75)
plt.ylabel("Sales")
plt.show()

#scatter plot
plt.scatter(df["Month"], df["Sales"], color='green')
plt.title("Monthly Sales")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.show()

#histogram
plt.hist(df["Sales"], bins=5, color='purple', edgecolor='black')  #bins define the number of intervals 
plt.title("Sales Distribution")
plt.xlabel("Sales")
plt.ylabel("Frequency")
plt.show()

#seaborn count plot; shows how many students belong to each dept.
students=pd.DataFrame({
    "Department": [
        "AI","AI","CS","SE","CS",
        "AI","SE","CS","AI","SE"
    ]
})

sns.countplot(x="Department", data=students)
plt.xticks(rotation=45)
plt.show()


sns.boxplot(y=df["Sales"])
plt.title("Boxplot of Sales")
plt.show()

#pair plots are used to visualize the pairwise relationships between multiple variables in a dataset.
#they are particularly useful for exploring the relationships between numerical features and
#can help identify patterns, correlations, and potential outliers. Pair plots create scatter plots for each pair of numerical variables
#and histograms or density plots for the diagonal elements, which represent the distribution of each variable.

sns.pairplot(df)
plt.show()


#heatmap
corr = df.corr(numeric_only=True)
sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm"
)

plt.show()

import plotly.express as px

#plotly is a library that allows you to create interactive visualizations. It provides a wide range of chart types, including line charts, bar charts, scatter plots, and more. 
# Plotly is particularly useful for creating dynamic and interactive visualizations that can be embedded in web applications or shared online.

fig=px.line(df, x="Month", y="Sales", title="Monthly Sales")
fig.show()

iris = px.data.iris()

fig = px.scatter_3d(

iris,

x="sepal_length",

y="sepal_width",

z="petal_length",

color="species"  # here color is used to differentiate the species of iris flowers in the 3D scatter plot.
# Each species will be represented by a different color, allowing for easy visual distinction between them.

)

fig.show()