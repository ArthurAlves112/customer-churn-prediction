import pandas as pd

df = pd.read_csv("telco_customer_churn.csv")

# Remove customer ID because it doesn't help predict churn
df = df.drop(columns=["customerID"])

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Remove rows with missing values
df = df.dropna()

# Convert churn into numbers
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

print("DATA CLEANING COMPLETE")
print("----------------------")
print("Dataset shape:", df.shape)
print("\nMissing values:", df.isnull().sum().sum())
print("\nTotalCharges type:", df["TotalCharges"].dtype)
print("\nChurn distribution:")
print(df["Churn"].value_counts())
