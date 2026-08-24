import pandas as pd

print("=" * 60)
print("WEEK 2 - DAY 1 : ADVANCED PANDAS PRACTICE")
print("=" * 60)

# ==========================================================
# PART 1 - CREATE STUDENT DATAFRAME
# ==========================================================
students = pd.DataFrame({
    "ID": [1,2,3,4,5,6,7,8,9,10],
    "Name": ["Ali","Ahmed","Sara","Fatima","Hamza",
             "Usman","Ayesha","Bilal","Hina","Zain"],
    "Department": ["AI","CS","AI","SE","CS",
                   "AI","SE","CS","AI","SE"],
    "GPA": [3.8,3.2,3.9,3.4,3.6,
            3.5,3.7,3.1,3.8,3.3],
    "Age": [20,21,20,22,21,
            20,22,21,20,22]
})

print("\nOriginal Student Data:\n")
print(students)

# ==========================================================
# GROUPBY OPERATIONS
# ==========================================================

print("\nAverage GPA by Department:\n")
print(students.groupby("Department")["GPA"].mean())

print("\nMaximum GPA by Department:\n")
print(students.groupby("Department")["GPA"].max())

print("\nNumber of Students in Each Department:\n")
print(students.groupby("Department").size())

print("\nMultiple Aggregations:\n")
print(
    students.groupby("Department")["GPA"].agg(
        ["mean", "max", "min", "count"]
    )
)

# ==========================================================
# PART 2 - MERGE DATAFRAMES
# ==========================================================

marks = pd.DataFrame({
    "ID": [1,2,3,4,5,6,7,8,9,10],
    "Marks": [91,75,95,82,88,79,90,70,93,84]
})

print("\nMarks DataFrame:\n")
print(marks)

merged = pd.merge(
    students,
    marks,
    on="ID",
    how="inner"
)

print("\nMerged DataFrame:\n")
print(merged)

# ==========================================================
# PART 3 - PIVOT TABLE
# ==========================================================

sales = pd.DataFrame({
    "City": ["Lahore","Lahore","Karachi","Karachi",
             "Islamabad","Islamabad"],
    "Product": ["Laptop","Phone","Laptop",
                "Phone","Laptop","Phone"],
    "Sales": [250000,180000,220000,
              160000,270000,190000]
})

print("\nSales Data:\n")
print(sales)

pivot = pd.pivot_table(
    sales,
    values="Sales",
    index="City",
    columns="Product",
    aggfunc="sum"
)

print("\nPivot Table:\n")
print(pivot)

# ==========================================================
# PART 4 - DUPLICATES
# ==========================================================

students_duplicate = pd.concat(
    [students, students.iloc[[0]]],
    ignore_index=True
)

print("\nData with Duplicate Row:\n")
print(students_duplicate)

print("\nNumber of Duplicate Rows:")
print(students_duplicate.duplicated().sum())

students_duplicate = students_duplicate.drop_duplicates()

print("\nAfter Removing Duplicates:\n")
print(students_duplicate)

# ==========================================================
# PART 5 - MISSING VALUES
# ==========================================================

students_missing = students.copy()

students_missing.loc[3, "GPA"] = None

print("\nData with Missing GPA:\n")
print(students_missing)

print("\nMissing Values:\n")
print(students_missing.isnull().sum())

students_missing["GPA"] = students_missing["GPA"].fillna(
    students_missing["GPA"].mean()
)

print("\nAfter Filling Missing Values:\n")
print(students_missing)

# ==========================================================
# BONUS - SORTING
# ==========================================================

print("\nStudents Sorted by GPA:\n")
print(
    students.sort_values(
        by="GPA",
        ascending=False
    )
)

# ==========================================================
# BONUS - FILTERING
# ==========================================================

print("\nStudents with GPA > 3.6:\n")
print(
    students[students["GPA"] > 3.6]
)

# ==========================================================
# BONUS - SAVE TO CSV
# ==========================================================

merged.to_csv(
    "merged_students.csv",
    index=False
)

print("\nMerged DataFrame saved as merged_students.csv")

print("\nAssignment Completed Successfully!")