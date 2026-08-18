import os
import json
from datetime import timedelta
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, redirect, url_for, session
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

app = Flask(__name__)
app.secret_key = 'sales_sense_ultra_secure_encryption_token_2026'
app.permanent_session_lifetime = timedelta(days=30) 
app.config['UPLOAD_FOLDER'] = './uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

DATA_FILE = 'local_storage.json'
USERS_DB = {"admin@salessense.com": {"password": "admin123", "name": "System Administrator"}}

# Global state to hold the Champion model after training
SYSTEM_STATE = {
    "best_model": None,
    "model_name": None,
    "accuracy": 0.0,
    "explanation": None,
    "required_inputs": 0
}

DEFAULT_PRODUCTS = [
    {"id": 1, "name": "Stealth Cyber Obsidian Jacket", "price": 189.99, "image": "https://images.unsplash.com/photo-1551028719-00167b16eac5?w=500&q=80", "years": [2023, 2024, 2025, 2026], "sales_history": [420, 580, 710, 890]},
    {"id": 2, "name": "Crimson Speedknit Runners", "price": 125.50, "image": "https://images.unsplash.com/photo-1542291026-7eec264c27ff?w=500&q=80", "years": [2023, 2024, 2025, 2026], "sales_history": [310, 490, 640, 720]},
    {"id": 3, "name": "Matte Core Mechanical Keyboard", "price": 145.00, "image": "https://images.unsplash.com/photo-1587829741301-dc798b83add3?w=500&q=80", "years": [2023, 2024, 2025, 2026], "sales_history": [890, 1050, 1210, 1430]}
]

def load_data():
    if not os.path.exists(DATA_FILE):
        with open(DATA_FILE, 'w') as f: json.dump(DEFAULT_PRODUCTS, f)
    with open(DATA_FILE, 'r') as f: return json.load(f)

def save_data(data):
    with open(DATA_FILE, 'w') as f: json.dump(data, f)

def execute_champion_training(df):
    """Trains Gradient Boosting vs Ridge Regression, compares full matrices, and stores the champion."""
    global SYSTEM_STATE
    
    year_cols = [col for col in df.columns if 'Sales_' in col]
    if not year_cols or len(year_cols) < 2:
        raise ValueError("Dataset requires at least two columns prefixed with 'Sales_' (e.g., Sales_2020).")
        
    X = df[year_cols[:-1]].values 
    y = df[year_cols[-1]].values  
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    # 1. Train Ridge Regression
    ridge_model = Ridge(alpha=1.0)
    ridge_model.fit(X_train, y_train)
    ridge_pred = ridge_model.predict(X_test)
    
    ridge_mae = mean_absolute_error(y_test, ridge_pred)
    ridge_mse = mean_squared_error(y_test, ridge_pred)
    ridge_rmse = np.sqrt(ridge_mse)
    ridge_r2 = r2_score(y_test, ridge_pred)
    
    # 2. Train Gradient Boosting Regressor
    gb_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    gb_model.fit(X_train, y_train)
    gb_pred = gb_model.predict(X_test)
    
    gb_mae = mean_absolute_error(y_test, gb_pred)
    gb_mse = mean_squared_error(y_test, gb_pred)
    gb_rmse = np.sqrt(gb_mse)
    gb_r2 = r2_score(y_test, gb_pred)

    # Champion Selection (Lowest RMSE Wins)
    if gb_rmse < ridge_rmse:
        SYSTEM_STATE["best_model"] = gb_model
        SYSTEM_STATE["model_name"] = "Gradient Boosting Regressor"
        SYSTEM_STATE["accuracy"] = float(gb_r2)
        SYSTEM_STATE["explanation"] = f"Gradient Boosting was selected because it achieved a lower RMSE ({gb_rmse:.2f} vs Ridge's {ridge_rmse:.2f}) and higher accuracy ($R^2$: {gb_r2:.4f}). It successfully identified complex, sequential patterns in your historical matrix."
    else:
        SYSTEM_STATE["best_model"] = ridge_model
        SYSTEM_STATE["model_name"] = "Ridge Regression"
        SYSTEM_STATE["accuracy"] = float(ridge_r2)
        SYSTEM_STATE["explanation"] = f"Ridge Regression was selected because it achieved a lower RMSE ({ridge_rmse:.2f} vs Gradient Boosting's {gb_rmse:.2f}). The applied L2 regularization prevented overfitting, mapping the most mathematically sound baseline."

    SYSTEM_STATE["required_inputs"] = X.shape[1]

    # Subset points for visual Actual vs Predicted evaluation graph
    limit = min(50, len(y_test))
    
    return {
        "metrics": {
            "ridge": {"mae": float(ridge_mae), "mse": float(ridge_mse), "rmse": float(ridge_rmse), "r2": float(ridge_r2)},
            "gb": {"mae": float(gb_mae), "mse": float(gb_mse), "rmse": float(gb_rmse), "r2": float(gb_r2)}
        },
        "chart_data": {
            "actual": y_test[:limit].tolist(),
            "ridge_pred": ridge_pred[:limit].tolist(),
            "gb_pred": gb_pred[:limit].tolist()
        },
        "winner": SYSTEM_STATE["model_name"],
        "required_inputs": SYSTEM_STATE["required_inputs"]
    }

@app.route('/')
def index(): return render_template('index.html', products=load_data())

@app.route('/auth', methods=['GET', 'POST'])
def auth():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        if email in USERS_DB and USERS_DB[email]['password'] == password:
            session.permanent = True 
            session['user'] = email
            session['user_name'] = USERS_DB[email]['name']
            return redirect(url_for('dashboard'))
        return render_template('auth.html', error="Invalid authorization credentials.")
    return render_template('auth.html')

@app.route('/dashboard')
def dashboard():
    if 'user' not in session: return redirect(url_for('auth'))
    return render_template('dashboard.html', products=load_data(), username=session['user_name'])

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

@app.route('/api/predict-catalog/<int:product_id>', methods=['GET'])
def predict_catalog(product_id):
    products = load_data()
    product = next((p for p in products if p['id'] == product_id), None)
    if not product: return jsonify({"error": "Item mismatch"}), 404
    
    y = np.array(product['sales_history'])
    X = np.arange(len(y)).reshape(-1, 1)
    
    model = Ridge(alpha=1.0)
    model.fit(X, y)
    
    future_X = np.arange(len(y), len(y) + 2).reshape(-1, 1)
    future_preds = model.predict(future_X)
    
    return jsonify({
        "name": product['name'],
        "years": product['years'] + [2027, 2028],
        "history": product['sales_history'],
        "forecast": future_preds.tolist()
    })

@app.route('/api/update-product/<int:product_id>', methods=['POST'])
def update_product(product_id):
    if 'user' not in session: return jsonify({"error": "Unauthorized"}), 401
    new_value = request.json.get('new_value')
    year_index = request.json.get('year_index')
    
    products = load_data()
    for p in products:
        if p['id'] == product_id:
            p['sales_history'][int(year_index)] = int(new_value)
            save_data(products)
            return jsonify({"success": True})
    return jsonify({"error": "Product not found"}), 404

@app.route('/api/upload-dataset', methods=['POST'])
def upload_dataset():
    if 'user' not in session: return jsonify({"error": "Unauthorized"}), 401
    file = request.files.get('file')
    if not file: return jsonify({"error": "No file detected"}), 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)
    
    try:
        df = pd.read_csv(filepath)
        results = execute_champion_training(df)
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/custom-predict', methods=['POST'])
def custom_predict():
    if 'user' not in session: return jsonify({"error": "Unauthorized"}), 401
    if SYSTEM_STATE["best_model"] is None:
        return jsonify({"error": "No model trained. Upload a dataset first."}), 400
        
    try:
        data = request.json
        company_name = data.get('company_name', 'Unknown Company')
        product_name = data.get('product_name', 'Unknown Product')
        input_data = data.get('data', '')
        
        values = [float(x.strip()) for x in input_data.split(',')]
        
        if len(values) != SYSTEM_STATE["required_inputs"]:
            return jsonify({"error": f"Dataset established a sequence of {SYSTEM_STATE['required_inputs']} historical years. You provided {len(values)}."}), 400
            
        features = np.array(values).reshape(1, -1)
        prediction = SYSTEM_STATE["best_model"].predict(features)[0]
        
        return jsonify({
            "company_name": company_name,
            "product_name": product_name,
            "prediction": round(prediction, 2),
            "historical_data": values,
            "accuracy_score": SYSTEM_STATE["accuracy"],
            "algorithm_used": SYSTEM_STATE["model_name"],
            "explanation": SYSTEM_STATE["explanation"]
        })
    except ValueError:
        return jsonify({"error": "Invalid format. Enter numbers separated by commas."}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)