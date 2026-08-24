#modules
import random

print(random.randint(1,10))

import datetime
print(datetime.datetime.now())

file=open("students.txt","r")
print(file.read())
file.close()

print("\n")
#better method: using with statement
with open("students.txt","r") as file:
    print(file.read())    #now file will be automatically closed after the block of code is executed

with open("notes.txt","w") as file:
    file.write("Applied AI Internship")

with open("notes.txt","a") as file:
    file.write("\nDay 3 Completed")


import pandas as pd

students={

"Name":["Ali","Ahmed","Muhammad","Sara"],

"Marks":[90,65,85,75]

}

df=pd.DataFrame(students)

print(df)

print(df.describe())

print("Average:",df["Marks"].mean())

print("Highest:",df["Marks"].max())

print(df[df["Marks"]>=80])