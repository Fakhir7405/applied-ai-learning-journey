import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler


# ----------------------------
# Load Dataset
# ----------------------------

def load_dataset(file_path):
    """
    Load CSV safely.
    """

    try:
        df = pd.read_csv(file_path)
        print("Dataset Loaded Successfully!\n")
        return df

    except FileNotFoundError:
        print("Error: CSV file not found.")
        return None

    except Exception as e:
        print("Unexpected Error:", e)
        return None


# ----------------------------
# Explore Dataset
# ----------------------------

def explore_data(df):

    print("\nFirst Five Rows")
    print(df.head())

    print("\nDataset Information")
    print(df.info())

    print("\nMissing Values")
    print(df.isnull().sum())


# ----------------------------
# Build Preprocessing Pipeline
# ----------------------------

#Types of imputation:
#Mean , Median and Mode
#Mean---> normal distribution
#Median---> skewness
#Mode---> Categorical


def preprocess(df):

    numeric_features = [
        "Age",
        "Salary"
    ]

    categorical_features = [
        "Department"
    ]

    numeric_pipeline = Pipeline(

        steps=[

            (
                "imputer",      #filling missing values instead of just deleting them and losing most of the data
                # is called imputation.
                SimpleImputer(strategy="mean")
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
                SimpleImputer(strategy="most_frequent")
            ),

            (
                "encoder",
                OneHotEncoder()     #Encoding can be label or one hot or more....
            )

        ]
    )

    preprocessor = ColumnTransformer(

        transformers=[

            (
                "num",
                numeric_pipeline,
                numeric_features
            ),

            (
                "cat",
                categorical_pipeline,
                categorical_features
            )

        ]

    )

    processed = preprocessor.fit_transform(df)

    column_names = preprocessor.get_feature_names_out()

    processed_df = pd.DataFrame(
        processed,
        columns=column_names
    )

    return processed_df


# ----------------------------
# Save Dataset
# ----------------------------

def save_dataset(df):

    output_file = "employees_preprocessed.csv"

    df.to_csv(
        output_file,
        index=False
    )

    print("\nProcessed Dataset Saved Successfully!")
    print(output_file)


# ----------------------------
# Main Function
# ----------------------------

def main():

    df = load_dataset("employees.csv")

    if df is None:
        return

    explore_data(df)

    processed_df = preprocess(df)

    print("\nProcessed Dataset\n")

    print(processed_df)

    save_dataset(processed_df)


if __name__ == "__main__":
    main()