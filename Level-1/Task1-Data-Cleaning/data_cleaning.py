import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
#print(df.head())
#
#print("\nDataset Shape:")
#print(df.shape)
#
#print("\nColumn Names:")
#print(df.columns.to_list())
#
#print("\nDataset Information:")
#print(df.info())

columns = [
    "CRIM", "ZN", "INDUS", "CHAS",
    "NOX", "RM", "AGE", "DIS",
    "RAD", "TAX", "PTRATIO",
    "B", "LSTAT", "MEDV"
]
df=pd.read_csv("4) house Prediction Data Set.csv",sep=r"\s+",header=None,names=columns)
print("First 5 rows:")
print(df.head())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nDuplicate Values:")
print(df.duplicated().sum())

print("\nstatistical summary:")
print(df.describe())

print("\nUnique Values:")
print(df.nunique())

print("\nDatatypes:")
print(df.dtypes)

Q1=df.quantile(0.25)
Q3=df.quantile(0.75)
IQR=Q3-Q1

lower_bound=Q1-1.5*IQR
upper_bound=Q3+1.5*IQR

outliers=(
    (df<lower_bound)|(df>upper_bound)
)
print("\nOutliers per column:")
print(outliers.sum())

plt.figure(figsize=(14,6))
sns.boxplot(data=df)
plt.title("Boston Housing-Outlier Detection")
plt.xlabel("Features")
plt.ylabel("Values")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

crime_outliers=df[outliers["CRIM"]]
print("\nCRIM Outliers Records:")
print(crime_outliers[["CRIM","RM","MEDV"]].head(10))
print("\nTotal CRIM Outliers:")
print(len(crime_outliers))

df.to_csv("cleaned_house_prediction.csv",index=False)
print("Cleaned dataset saved successfully!")