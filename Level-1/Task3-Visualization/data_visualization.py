import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df=pd.read_csv("cleaned_house_prediction.csv")
print("Dataset loaded successfully!")

df["Room_Group"]=df["RM"].round().astype(int)
avg_price=df.groupby("Room_Group")["MEDV"].mean()

plt.figure(figsize=(9,6))
plt.bar(avg_price.index,avg_price.values,color="skyblue",label="Average house value")
plt.title("Average House Value by Room Count")
plt.xlabel("Number of Rooms (Rounded)")
plt.ylabel("Average House Value ($1000s)")
plt.legend()
plt.tight_layout()

plt.savefig("bar_plot.png", dpi=300)
plt.show()
# Line chart
plt.figure(figsize=(9, 6))

plt.plot(avg_price.index, avg_price.values,
        marker="o", color="green",
        linewidth=2, label="Average house value")

plt.title("Average House Value by Room Count")
plt.xlabel("Number of Rooms (Rounded)")
plt.ylabel("Average House Value ($1000s)")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("line_chart.png", dpi=300)
plt.show()

plt.figure(figsize=(9,6))

sns.scatterplot(
    data=df,
    x="RM",
    y="MEDV",
    color="purple",
    alpha=0.6,
    label="Housing records"

)
plt.title("Number of Rooms vs House Value")
plt.xlabel("Average Number of Rooms")
plt.ylabel("Median House Value ($1000s)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("scatter_plot.png",dpi=300)
plt.show()