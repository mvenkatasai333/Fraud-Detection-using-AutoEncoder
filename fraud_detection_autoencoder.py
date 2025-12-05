# Import necessary libraries
import pandas as pd
import numpy as np
from pyod.models.auto_encoder import AutoEncoder
from pyod.utils.data import generate_data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report

# Load the dataset from Kaggle
# Make sure to download the dataset and place it in the same directory as this script

# Replace 'credit_card_data.csv' with the actual filename of the dataset
data = pd.read_csv('credit_card_data.csv')

# Display the first few rows of the data
print(data.head())

# Drop the 'Time' and 'Class' columns as 'Class' is the label
X = data.drop(columns=['Class', 'Time'])
y = data['Class']

# Normalize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# Initialize the AutoEncoder model
model = AutoEncoder(contamination=0.1)  # contamination refers to the percentage of outliers in the data

# Train the model on the training data
model.fit(X_train)

# Predict outliers on the test set
y_pred = model.predict(X_test)

# Evaluate the performance of the model
print(classification_report(y_test, y_pred))

# Plotting the results
plt.figure(figsize=(10, 6))
plt.scatter(range(len(y_pred)), y_pred, color='red', label='Outliers')
plt.scatter(range(len(y_test)), y_test, color='blue', label='Inliers')
plt.title('Fraud Detection: Predicted Outliers vs Inliers')
plt.xlabel('Sample Index')
plt.ylabel('Class')
plt.legend()
plt.show()
