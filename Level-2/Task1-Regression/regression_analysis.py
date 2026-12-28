import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score

df=pd.read_csv("cleaned_house_prediction.csv")
print("Dataset loaded successfully!")
print("Dataset shape:",df.shape)

X=df.drop(columns=["MEDV","Room_Group"],errors="ignore")
y=df["MEDV"]

print("\nInput Features Shape:",X.shape)
print("Target Shape:",y.shape)

X_train,X_test,y_train,y_test=train_test_split(
    X,y,
    test_size=0.2,
    random_state=42
)
print("\nTraining Shape:",X_train.shape)
print("Testing Shape:",X_test.shape)

model=LinearRegression()
model.fit(X_train,y_train)
print("\nModel trained successfully!")

y_pred=model.predict(X_test)
print("\nFirst 5 Actual Values")
print(y_test.head())
print("\nFirst 5 Predicted Values:")
print(y_pred[:5])

mse=mean_squared_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)

print("\nMean Squared Error:",round(mse,2))
print("R-scored Score:",round(r2,4))

coefficients=pd.DataFrame({
    "Features":X.columns,
    "Cofficient":model.coef_
})
coefficients=coefficients.sort_values(
    by="Cofficient",
    ascending=False
)
print("\nFeature Coefficients:")
print(coefficients)

print("\nIntercept:", model.intercept_)

# Final Conclusion
print("\n--- Model Conclusion ---")
print("Linear Regression model trained successfully.")
print("RM and CHAS have positive coefficients.")
print("NOX, LSTAT and CRIM have negative coefficients.")
print(f"Model explains {r2*100:.2f}% of price variation.")
print(f"Mean Squared Error: {mse:.2f}")