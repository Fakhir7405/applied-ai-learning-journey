import pandas as pd

def load_data(file_path):
    # Load data from a CSV file into a pandas DataFrame
    try:
        df=pd.read_csv(file_path)
        return df
    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
        return None
    except pd.errors.EmptyDataError:
        print(f"Error: The file {file_path} is empty.")
        return None
    

def calculate_stats(df):

    if df is None:
        print("No data present!")
    print("DataFrame Description:")

    print(df.describe())  # Display summary statistics of the DataFrame


    #or if manually:
    print("Average:", df["Marks"].mean())
    print("Highest:",df["Marks"].max())
    print("Lowest:",df["Marks"].min())

    print ("Dataset Information:")
    df.info()


from utils import calculate_grade

def add_grade(df):
    # Add a new column 'Grade' to the DataFrame based on the 'Marks' column
    
    df["Grade"]=df["Marks"].apply(calculate_grade)
    return df






