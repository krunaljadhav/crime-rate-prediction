"""
retrain_model.py — Retrain the Random Forest model from scratch.
Run this if you update the dataset or encounter model version issues.
Usage: python retrain_model.py
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error
import pickle

print("Loading dataset...")
df = pd.read_excel('Dataset/new_dataset.xlsx')

le_city = LabelEncoder()
le_type = LabelEncoder()
df['City_enc'] = le_city.fit_transform(df['City'])
df['Type_enc'] = le_type.fit_transform(df['Type'])

X = df[['Year', 'City_enc', 'Population (in Lakhs) (2011)+', 'Type_enc']].values
y = df['Crime Rate'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training Random Forest (200 trees)...")
model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
r2  = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
print(f"R² Score : {r2:.4f}")
print(f"MAE      : {mae:.4f}")

pickle.dump(model,   open('Model/model.pkl',   'wb'))
pickle.dump(le_city, open('Model/le_city.pkl', 'wb'))
pickle.dump(le_type, open('Model/le_type.pkl', 'wb'))
print("✅ Model saved to Model/model.pkl, le_city.pkl, le_type.pkl")
