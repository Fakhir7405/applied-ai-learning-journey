#feature engineering:

import pandas as pd

df=pd.DataFrame({
    "Height":[1.6,1.7,2.6],
    "Weight":[60,70,80]
})

# 1) Numerical feature engineering:
df["BMI"]=df["Weight"]/(df["Height"]**2)
print(df)

# 2) Interaction features:
# it is a combination of two or more features to create a new feature that captures the interaction between them. This can help capture complex relationships 
# in the data that may not be apparent when considering individual features alone.

df=pd.DataFrame({
    "Width":[3,4,5],
    "Length":[7,8,9]
})
df["Area"]=df["Width"]*df["Length"]   #now here length & width interact to form Area which can be more useful for the engineers...
print(df)

# 3) Polynomial features
# they are a type of feature engineering technique that involves creating new features by raising existing features to a power or combining them in polynomial expressions.

# from sklearn.preprocessing import PolynomialFeatures
# poly = PolynomialFeatures(degree=2)
# new_features = poly.fit_transform(df[["Age"]])


# 4) Binning or discretization:
# it is a technique used in data preprocessing and feature engineering to convert continuous numerical features into discrete categories or bins. This can be useful for simplifying the data, reducing noise, and capturing non-linear relationships.   

bins = [0,18,30,50,100]
df=pd.DataFrame({
    "Age":[15,25,35,45,55,65]       })

labels = [
    "Teen",
    "Young Adult",
    "Adult",
    "Senior"
]

df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=bins,
    labels=labels
)

print(df)

#5) Log Transformation:
# it is a mathematical technique used to transform data by applying the logarithm function to the values

#6) Date and Time Features:
# extracting features from date and time data can provide valuable insights and improve the performance of machine learning models. Some common date and time features that can be extracted include:
# Year, Month, Day, Day of the Week, Hour, Minute, Second, Week

df["Date"] = pd.to_datetime(df["Date"])

df["Year"] = df["Date"].dt.year

df["Month"] = df["Date"].dt.month

df["Day"] = df["Date"].dt.day

df["Weekday"] = df["Date"].dt.day_name()

df["Quarter"] = df["Date"].dt.quarter

#7) Text Feature engineering:
# Text feature engineering involves transforming raw text data into numerical representations that can be used as input for
df["WordCount"] = df["Review"].str.split().str.len()
df["CharCount"] = df["Review"].str.len()

#8) Categorical Feature Encoding:
big = ["Lahore","Karachi","Islamabad"]
df["IsBigCity"] = df["City"].isin(big)

#more features does not mean a better model, it can lead to overfitting

#data augmentation means creating new data points from existing data, often used in image processing and NLP to increase the size of the training dataset and improve model generalization.
#for examples if we have 100 pictures of cats, we can create new images by rotating, flipping, or adding noise to the existing images. This helps the model learn to recognize cats in different orientations and conditions,
#instead of getting 1000s more...
#types are image augmentation, text augmentation, audio augmentation, and tabular data augmentation.


