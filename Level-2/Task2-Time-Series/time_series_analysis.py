import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
# Create monthly dates
dates = pd.date_range(
    start="2022-01-01",
    periods=36,
    freq="MS"
)

# Monthly temperature data
temperature = [
    22, 24, 28, 32, 35, 33,
    29, 28, 28, 27, 24, 22,
    23, 25, 29, 33, 36, 34,
    30, 29, 29, 28, 25, 23,
    24, 26, 30, 34, 37, 35,
    31, 30, 30, 29, 26, 24
]

# Create DataFrame
df = pd.DataFrame({
    "Date": dates,
    "Temperature": temperature
})

# Set Date as index
df.set_index("Date", inplace=True)

# Display dataset
print("Time Series Dataset:")
print(df.head())

print("\nDataset Shape:", df.shape)

plt.figure(figsize=(12,5))
plt.plot(
    df.index,
    df["Temperature"],
    marker='o',
    color='green',
    label='Monthly Temperature'

)
plt.title("Monthly Temperature (2022-2024)")
plt.xlabel("Date")
plt.ylabel("Temperature(C))")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("time_series_plot.png")
plt.show()

result=seasonal_decompose(
    df["Temperature"],
    model="additive",
    period=12

)
fig=result.plot()
fig.set_size_inches(12,9)
plt.tight_layout()
plt.savefig("seasonal_decomposition.png")
plt.show()

df["MA_3"] =df["Temperature"].rolling(window=3).mean()
df["MA_12"]=df["Temperature"].rolling(window=12).mean()
print("\nMoving Average Results:")
print(df.head(15))

plt.figure(figsize=(12,6))
plt.plot(
    df.index,df["Temperature"],
    label="Original Temperature",
    color="Green",marker="o"
)
plt.plot(
    df.index,df["MA_3"],
    label="3-Month Moving Average",
    color="orange"
)
plt.plot(
    df.index,df["MA_12"],
    label="12-Month Moving Average",
    color="red"

)
plt.title("Temperature Moving Average Analysis")
plt.xlabel("Date")
plt.ylabel("Temperature (C)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("moving_average_plot.png")
plt.show()

# Final Observations
print("\n--- Time Series Analysis Conclusion ---")

print("1. Temperature shows an increasing trend.")
print("2. Seasonal patterns repeat every year.")
print("3. Temperature peaks around May.")
print("4. Temperature is lowest around December and January.")
print("5. Moving averages reduce short-term fluctuations.")
print("6. The 12-month moving average reveals the long-term trend.")

print("\nTime Series Analysis Completed Successfully!")