# House Price Prediction using Linear Regression

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("dataset/house_data.csv")

# Input features and output
X = data[['sqft', 'bedrooms', 'bathrooms']]
y = data['price']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# User input
print("HOUSE PRICE PREDICTION")
print("----------------------")

sqft = int(input("Enter square feet: "))
bedrooms = int(input("Enter number of bedrooms: "))
bathrooms = int(input("Enter number of bathrooms: "))

# Predict
input_data = pd.DataFrame(
    [[sqft, bedrooms, bathrooms]],
    columns=['sqft', 'bedrooms', 'bathrooms']
)

price = model.predict(input_data)

print("\nPredicted House Price:", price[0])
