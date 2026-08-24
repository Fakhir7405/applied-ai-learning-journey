"""
Assignment 1
Supervised Machine Learning using Decision Tree Classifier

Intern: Muhammad Fakhir Yasir
"""

import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


# ============================================
# Load Dataset
# ============================================

def load_dataset():
    """
   Since the Iris dataset is built-in, this function loads the Iris dataset and converts it into a Pandas DataFrame.
    """

    try:
        iris = load_iris()

        df = pd.DataFrame(
            iris.data,
            columns=iris.feature_names
        )

        df["species"] = iris.target

        return df

    except Exception as e:
        print("Error loading dataset.")
        print(e)
        return None


# ============================================
# Explore Dataset
# ============================================

def explore_dataset(df):

    print("\n========== FIRST 5 ROWS ==========\n")
    print(df.head())

    print("\n========== DATASET INFORMATION ==========\n")
    df.info()

    print("\n========== STATISTICAL SUMMARY ==========\n")
    print(df.describe())

    print("\n========== MISSING VALUES ==========\n")
    print(df.isnull().sum())

    print("\n========== CLASS DISTRIBUTION ==========\n")
    print(df["species"].value_counts())


# ============================================
# Preprocess Dataset
# ============================================

def preprocess_data(df):

    if df.empty:
        print("Dataset is empty.")
        return None

    # Remove missing values if any exist
    df = df.dropna()

    return df


# ============================================
# Split Dataset
# ============================================

def split_dataset(df):

    X = df.drop("species", axis=1)

    y = df["species"]

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )


# ============================================
# Train Model
# ============================================

def train_model(X_train, y_train):

    classifier = DecisionTreeClassifier(
        random_state=42
    )

    classifier.fit(X_train, y_train)

    return classifier


# ============================================
# Evaluate Model
# ============================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    conf_matrix = confusion_matrix(
        y_test,
        predictions
    )

    print("\n========== MODEL EVALUATION ==========\n")

    print(f"Accuracy : {accuracy:.2%}")

    print("\nConfusion Matrix:\n")

    print(conf_matrix)

    return predictions, accuracy, conf_matrix


# ============================================
# Save Predictions
# ============================================

def save_predictions(y_test, predictions):

    results = pd.DataFrame({

        "Actual": y_test.values,

        "Predicted": predictions

    })

    results.to_csv(
        "predictions.csv",
        index=False
    )

    print("\nPredictions saved as predictions.csv")


# ============================================
# Save Report
# ============================================

def save_report(accuracy, conf_matrix):

    with open("report.txt", "w") as file:

        file.write("Assignment 1 Report\n")
        file.write("========================\n\n")

        file.write(f"Accuracy: {accuracy:.2%}\n\n")

        file.write("Confusion Matrix:\n")
        file.write(str(conf_matrix))
        file.write("\n\n")

        file.write("Conclusion:\n")
        file.write(
            "The Decision Tree classifier achieved a high accuracy "
            "on the Iris dataset. The dataset contained no missing "
            "values, therefore minimal preprocessing was required. "
            "The confusion matrix indicates that the classifier "
            "correctly predicted most flower species, showing that "
            "Decision Trees are effective for this classification task."
        )

    print("Report saved as report.txt")


# ============================================
# Main Function
# ============================================

def main():

    print("=" * 50)
    print("IRIS DATASET CLASSIFICATION")
    print("=" * 50)

    df = load_dataset()

    if df is None:
        return

    explore_dataset(df)

    df = preprocess_data(df)

    if df is None:
        return

    X_train, X_test, y_train, y_test = split_dataset(df)

    classifier = train_model(
        X_train,
        y_train
    )

    predictions, accuracy, conf_matrix = evaluate_model(
        classifier,
        X_test,
        y_test
    )

    save_predictions(
        y_test,
        predictions
    )

    save_report(
        accuracy,
        conf_matrix
    )

    print("\n========== CONCLUSION ==========\n")

    print(
        "The Decision Tree model successfully classified the Iris "
        "flower species with high accuracy. "
        "No missing values were found in the dataset, and the "
        "model demonstrated excellent performance on the test data."
    )


# ============================================
# Program Entry Point
# ============================================

if __name__ == "__main__":
    main()