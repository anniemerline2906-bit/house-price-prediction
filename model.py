import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import pickle
import warnings
warnings.filterwarnings('ignore')

# Fix CSV parsing - your file has weird formatting
df = pd.read_csv('House Price Prediction Dataset.csv')

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())
print("Sample data:\n", df.head())

# Clean data
df = df.dropna()
df['Garage'] = df['Garage'].fillna('No')

# Encode categoricals
le_location = LabelEncoder()
le_condition = LabelEncoder()
le_garage = LabelEncoder()

df['Location'] = le_location.fit_transform(df['Location'].astype(str))
df['Condition'] = le_condition.fit_transform(df['Condition'].astype(str))
df['Garage'] = le_garage.fit_transform(df['Garage'].astype(str))

X = df.drop(['Id', 'Price'], axis=1, errors='ignore')
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save encoders FIRST (critical for app.py)
pickle.dump(le_location, open('le_location.pkl', 'wb'))
pickle.dump(le_condition, open('le_condition.pkl', 'wb'))
pickle.dump(le_garage, open('le_garage.pkl', 'wb'))
pickle.dump(model, open('model.pkl', 'wb'))

print("✅ Model trained! Files created:")
print("- model.pkl")
print("- le_location.pkl, le_condition.pkl, le_garage.pkl")
print("Locations:", le_location.classes_)
print("Score:", model.score(X_test, y_test))

