from analysis import *


DATA_FILE="students.csv"

df=load_data(DATA_FILE)

if df is None:
    print("Data loading failed. Exiting the program.")
    exit(1)  # Exit the program if data loading failed
    

calculate_stats(df)
df=add_grade(df)
print(df)
