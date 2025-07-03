import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("car_data.csv")

# View basic info
print("Dataset Head:\n", df.head())
print("\nPresent_Price Column Summary:\n", df['Present_Price'].describe())

# Define features and target
X = df[['Selling_Price', 'Kms_Driven', 'Owner', 'Year']]
y = df['Present_Price']  # Target variable to predict

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Model accuracy
y_pred = model.predict(X_test)
accuracy = r2_score(y_test, y_pred)
print(f"\n✅ Model R² Score (Accuracy): {accuracy:.4f}")

# Check for outliers visually (optional)
plt.boxplot(df['Present_Price'])
plt.title("Outlier Check - Present Price")
plt.show()

# Take user input
try:
    selling_price = float(input("\nEnter the Selling Price (e.g. 6.5): "))
    kms_driven = int(input("Enter the Kms Driven (e.g. 45000): "))
    owner = int(input("Enter the Owner Count (e.g. 0): "))
    year = int(input("Enter the Year (e.g. 2018): "))

    new_data = pd.DataFrame([[selling_price, kms_driven, owner, year]],
                        columns=['Selling_Price', 'Kms_Driven', 'Owner', 'Year'])
    predicted_price = model.predict(new_data)[0]


    # Cap the price if it's abnormally high (safety net)
    if predicted_price > 40:
        print("⚠️ Warning: Predicted price is too high. Possible outlier in input or model.")
        predicted_price = 40

    print(f"\n🚗 Predicted Present Price of Car: ₹{round(predicted_price, 2)} lakhs")

except ValueError:
    print("\n❌ Invalid input. Please enter numbers only.")
