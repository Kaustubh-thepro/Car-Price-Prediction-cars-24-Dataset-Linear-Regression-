# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ===============================
# Load dataset
# ===============================
df = pd.read_csv('cars_24_combined.csv', index_col=0)

# ===============================
# Data Cleaning & Feature Engineering
# ===============================
df.dropna(subset=['Year', 'Location'], inplace=True)
df['Year'] = df['Year'].astype(int)

df['Age'] = 2025 - df['Year']
df['DistancePerYear'] = df['Distance'] / df['Age'].replace(0,1)

# ===============================
# Outlier Removal using IQR
# ===============================
def remove_outliers_iqr_grouped(df, group_col, target_col):
    def iqr_filter(group):
        Q1 = group[target_col].quantile(0.25)
        Q3 = group[target_col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        return group[(group[target_col] >= lower) & (group[target_col] <= upper)]
    return df.groupby(group_col, group_keys=False).apply(iqr_filter)

for col in ['Fuel', 'Drive', 'Type', 'Owner']:
    df = remove_outliers_iqr_grouped(df, col, 'Price')

# ===============================
# Prepare Features & Target
# ===============================
categorical_cols = ['Car Name', 'Location', 'Fuel', 'Drive', 'Type', 'Owner']
numerical_cols = ['Age', 'DistancePerYear']

X = df[categorical_cols + numerical_cols]
y = np.log(df['Price'])  # log-transform target

# ===============================
# Train-Test Split
# ===============================
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# Preprocessing
# ===============================
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline # Import Pipeline

column_trans = ColumnTransformer([
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols) # Corrected sparse
], remainder='passthrough')

# ===============================
# Import Models
# ===============================
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression

# Random Forest
rf = Pipeline([
    ('preprocess', column_trans),
    ('model', RandomForestRegressor(n_estimators=500, max_depth=20, random_state=42))
])

# XGBoost
xgb = Pipeline([
    ('preprocess', column_trans),
    ('model', XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.1, random_state=42, verbosity=0))
])

# Linear Regression
lr = Pipeline([
    ('preprocess', column_trans),
    ('model', LinearRegression())
])

# ===============================
# Fit Models
# ===============================
rf.fit(X_train, y_train)
xgb.fit(X_train, y_train)
lr.fit(X_train, y_train)

# ===============================
# Predict & Blend
# ===============================
y_pred_rf = np.exp(rf.predict(X_test))
y_pred_xgb = np.exp(xgb.predict(X_test))
y_pred_lr = np.exp(lr.predict(X_test))

# Simple average blending
y_pred_ensemble = (y_pred_rf + y_pred_xgb + y_pred_lr) / 3
y_true = np.exp(y_test)

# ===============================
# Evaluate Ensemble
# ===============================
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae = mean_absolute_error(y_true, y_pred_ensemble)
rmse = np.sqrt(mean_squared_error(y_true, y_pred_ensemble))
r2 = r2_score(y_true, y_pred_ensemble)

print(f"Ensemble R2 Score: {r2:.4f}")
print(f"Ensemble MAE: {mae:.2f}")
print(f"Ensemble RMSE: {rmse:.2f}")

# ===============================
# Save Ensemble Models
# ===============================
import pickle
pickle.dump(rf, open('RF_Model.pkl', 'wb'))
pickle.dump(xgb, open('XGB_Model.pkl', 'wb'))
pickle.dump(lr, open('LR_Model.pkl', 'wb'))
