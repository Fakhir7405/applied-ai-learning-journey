import pandas as pd

from sklearn.datasets import load_iris

from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score

from sklearn.metrics import confusion_matrix

iris=load_iris()

df=pd.DataFrame(data=iris.data,columns=iris.feature_names)
#here we are creating a DataFrame from the iris dataset, using the feature names as column headers.
#data=iris.data: This is the actual data of the iris dataset, which is a 2D array where each row represents a sample and each column represents a feature (e.g., sepal length, sepal width, petal length, petal width).
#columns=iris.feature_names: This specifies the column names for the DataFrame, which are taken from the feature names of the iris dataset.

df["target"]=iris.target
#here we are adding a new column named "target" to the DataFrame df
print(df.head())
df.info()

print(df.describe())
print(df.isnull().sum())

#now separate the features and target variable
X = df.drop("target", axis=1)  # here we are creating a new DataFrame X that contains all the columns of df except for the "target" column. The drop method is used to remove the "target" column,
                                # and axis=1 indicates that we are dropping a column (as opposed to a row)
y = df["target"]  # here we are creating a new Series y that contains only the "target" column from df.
                   # This will be our target variable for the classification task.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("Accuracy:", accuracy)

cm = confusion_matrix(
    y_test,
    predictions
)

print(cm)