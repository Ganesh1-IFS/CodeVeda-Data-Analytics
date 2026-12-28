import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df=pd.read_csv("cleaned_house_prediction.csv")
print("Dataset Shape:")
print(df.shape)

print("\nMean:")
print(df.mean())

print("\nMedian:")
print(df.median())

print("\nMode:")
print(df.mode())

print("\nStandard deviation:")
print(df.std())

df.hist(figsize=(18,14),bins=20,edgecolor="black")
plt.suptitle("Boston Housing - Data Distribution")
plt.tight_layout()
plt.savefig("histogram.png")
plt.show()

plt.figure(figsize=(18,10))
sns.boxplot(data=df)

plt.title("Boston Housing - Boxplot Analysis")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("boxplot.png")
plt.show()
features=["RM","LSTAT","CRIM"]
for feature in features:
    plt.figure(figsize=(8,5))
    sns.scatterplot(data=df,x=feature,y="MEDV")
    plt.title(f"{feature} vs MEDV")
    plt.xlabel(feature)
    plt.ylabel("House Price (MEDV)")
    plt.tight_layout()
    plt.savefig(f"{feature}_vs_MEDV.png")
    plt.show()

# Correlation analysis
correlation=df.corr(numeric_only=True)
print("\nCorrelation with House Price (MEDV):")
print(correlation["MEDV"].sort_values(ascending=False))
plt.figure(figsize=(14,10))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Boston Housing - Correlation Heatmap")
plt.tight_layout()

plt.savefig("coorelation_heatmap.png")
plt.show()

print("\n====== Final EDA INSIGHTS =====")
print("\nTop 5 features positively correlated with MEDV:")
print(correlation["MEDV"].drop("MEDV").nlargest(5))

print("\nTop 5 features negatively correlated with MEDV:")
print(correlation["MEDV"].drop("MEDV").nsmallest(5))
print("Average number of rooms:", round(df["RM"].mean(), 2))
print("Average house value ($1000s):",
    round(df["MEDV"].mean(), 2))

print("Median house value ($1000s):",
    round(df["MEDV"].median(), 2))

print("\nEDA completed successfully!")