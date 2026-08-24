#there are three types of outliers:
#1) Data entry
#2) Measurement error
#3) Genuine Outliers

import pandas as pd
df=pd.DataFrame({
    "Salary":[1000,2000,3000,4000,5000,6000,7000,8000,9000,10000,11000,12000,13000,14000,15000,16000,17000,18000,19000,200000]
})

#calculate z score for each value in the Salary column
from scipy.stats import zscore
df["Z Score"]=zscore(df["Salary"])
print(df)

#Detecting outliers
outliers=df[abs(df["Z Score"])>3]
print("\nOutliers:\n",outliers)

#now using IQR method
Q1=df["Salary"].quantile(0.25)
Q3=df["Salary"].quantile(0.75)
IQR=Q3-Q1
lower_bound=Q1-1.5*IQR
upper_bound=Q3+1.5*IQR
outliers= df[
    df["Salary"]<lower_bound |
    df["Salary"]>upper_bound

]


#what should we do with outliers??? remove , rectify, winsorize, log transform , or leave if meaningful

#if the data is normally distributed, we can use z score method, otherwise we can use IQR method
#IQR is less sensitive to alr existing outliers as compared to the z score method, which can be affected by extreme values. 
# Therefore, IQR is often preferred for detecting outliers in skewed distributions or datasets with extreme values.