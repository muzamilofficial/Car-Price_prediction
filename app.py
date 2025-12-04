import json
import os
import pickle
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, session, flash
from functools import wraps
import numpy as np

# --- Configuration ---
app = Flask(__name__)
# IMPORTANT: Change this secret key in a production environment
app.secret_key = 'a_very_secret_and_complex_key_2023' 
USERS_FILE = 'users.json'
MODEL_FILE = 'price_model.pkl'
CSV_FILE = "Clean_Data_pakwheels.csv"

# --- Global Data and Model Loading ---
MODEL_DATA = {}

def load_model_and_data():
    """Loads the pickled model, encoders, features, and extracts data for dropdowns."""
    global MODEL_DATA
    try:
        # Load the model and encoders
        with open(MODEL_FILE, 'rb') as f:
            MODEL_DATA = pickle.load(f)
        
        print(f"Successfully loaded model, encoders, and features from {MODEL_FILE}")

        # Load the CSV to get unique values for the prediction form's dropdowns
        df_full = pd.read_csv(CSV_FILE)
        
        # Ensure data is clean for dropdown value extraction (handle NaNs for unique lists)
        df_full.fillna('', inplace=True) 
        
        dropdown_data = {}
        for feature in MODEL_DATA['features']:
            # Assume all features except 'Model Year', 'Mileage', 'Engine Capacity' are categorical strings for dropdowns
            if feature not in ['Model Year', 'Mileage', 'Engine Capacity']:
                # Ensure we only extract unique strings, excluding NaNs if not filled above
                unique_values = df_full[feature].astype(str).unique().tolist()
                dropdown_data[feature] = sorted([v for v in unique_values if v])
        
        # Add years range for dropdown
        current_year = pd.Timestamp.now().year
        dropdown_data['Model Year'] = list(range(1990, current_year + 2))[::-1] # 1990 to next year

        MODEL_DATA['dropdown_data'] = dropdown_data

    except FileNotFoundError as e:
        print(f"Error: Required file not found: {e}. Please run 'python train_and_save_model.py' first.")
        MODEL_DATA['model'] = None 
        # Provide dummy data structure for graceful fallback if templates are rendered
        MODEL_DATA['dropdown_data'] = {
            'Company Name': ['Toyota'], 'Model Name': ['Corolla'], 
            'Engine Type': ['Petrol'], 'Color': ['White'], 
            'Body Type': ['Sedan'], 'Transmission Type': ['Automatic'],
            'Location': ['Lahore'], 'Assembly': ['Local'], 'Registration Status': ['Registered'],
            'Model Year': [2020]
        }
        MODEL_DATA['features'] = [
            "Company Name", "Model Name", "Model Year", "Mileage", "Engine Type",
            "Engine Capacity", "Color", "Body Type", "Transmission Type",
            "Location", "Assembly", "Registration Status"
        ]
    except Exception as e:
        print(f"An unexpected error occurred during data loading: {e}")
        MODEL_DATA['model'] = None

load_model_and_data()


# --- Authentication Utility Functions ---

def load_users():
    """Reads the users from the JSON file."""
    try:
        if os.path.exists(USERS_FILE) and os.path.getsize(USERS_FILE) > 0:
            with open(USERS_FILE, 'r') as f:
                content = f.read()
                if content:
                    return json.loads(content)
                else:
                    return {}
        else:
            with open(USERS_FILE, 'w') as f:
                 json.dump({}, f, indent=4)
            return {}
    except json.JSONDecodeError:
        print(f"Warning: '{USERS_FILE}' is corrupted. Reinitializing.")
        with open(USERS_FILE, 'w') as f:
             json.dump({}, f, indent=4)
        return {}


def save_users(data):
    """Writes the user data back to the JSON file."""
    with open(USERS_FILE, 'w') as f:
        json.dump(data, f, indent=4)

def login_required(f):
    """Decorator to protect routes."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'logged_in' not in session or not session['logged_in']:
            flash('You need to log in to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# --- Model Prediction Logic ---

def make_prediction(data):
    """
    Encodes input data and makes a prediction using the loaded model.
    Data is a dict matching the form field names.
    """
    if MODEL_DATA.get('model') is None:
        return 0, "Model not loaded. Please check server logs."
        
    features = MODEL_DATA['features']
    
    # 1. Prepare data structure
    # Mapping form fields to feature names (as defined in train_and_save_model.py)
    input_map = {
        'company_name': 'Company Name', 'model_name': 'Model Name', 'model_year': 'Model Year',
        'mileage': 'Mileage', 'engine_type': 'Engine Type', 'engine_capacity': 'Engine Capacity',
        'color': 'Color', 'body_type': 'Body Type', 'transmission_type': 'Transmission Type',
        'location': 'Location', 'assembly': 'Assembly', 'registration_status': 'Registration Status',
    }

    input_data_dict = {}
    for form_key, feature_name in input_map.items():
        value = data.get(form_key, None)
        
        # Handle numeric types 
        if feature_name in ['Model Year', 'Mileage', 'Engine Capacity']:
            try:
                input_data_dict[feature_name] = [int(value)]
            except (ValueError, TypeError):
                 return 0, f"Invalid value for {feature_name}. Please enter a valid number."
        else:
            # Handle categorical (string) types
            input_data_dict[feature_name] = [str(value)]

    input_df = pd.DataFrame(input_data_dict)
    
    # 2. Apply Label Encoders
    encoders = MODEL_DATA['encoders']
    
    for col, enc in encoders.items():
        if col in input_df.columns:
            input_value = input_df[col].iloc[0]
            
            # Check for unseen label
            if input_value not in enc.classes_:
                # Assign a fallback value (e.g., the index of the first class '0')
                input_df[col] = 0 
                # Flash warning to the user
                flash(f"Unseen value for {col} was detected. Prediction may be less accurate.", 'error')
            else:
                try:
                    input_df[col] = enc.transform(input_df[col])
                except Exception as e:
                    return 0, f"Encoding failed for {col}: {e}"

    # 3. Make Prediction
    try:
        # Ensure the column order matches the training data
        input_df = input_df[features]
        prediction = MODEL_DATA['model'].predict(input_df)[0]
        # Round the price to the nearest integer for cleaner display
        return round(prediction), None 
    except Exception as e:
        # Catch prediction-specific errors
        return 0, f"Prediction failed due to an internal model error: {e}. Check feature consistency."


# --- Routes ---

@app.route('/')
@login_required
def index():
    """Prediction form page."""
    # Pass the unique values for the dropdowns
    return render_template('index.html', dropdown_data=MODEL_DATA.get('dropdown_data', {}))

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    """Handles prediction request."""
    # Get form data
    input_data = request.form.to_dict()
    
    # Simple check for missing fields
    required_fields = ['company_name', 'model_name', 'model_year', 'mileage', 'engine_type', 
                       'engine_capacity', 'color', 'body_type', 'transmission_type', 
                       'location', 'assembly', 'registration_status']
                       
    if not all(input_data.get(field) for field in required_fields):
        flash('Please fill out all required fields.', 'error')
        return redirect(url_for('index'))

    # Make the prediction
    result, error = make_prediction(input_data)

    if error:
        flash(f'Error: {error}', 'error')
    else:
        # Use comma formatting for a clean price display
        flash(f"Estimated Price: PKR {result:,.0f}", 'success')

    # Redirect back to the prediction form
    return redirect(url_for('index'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    """Handles user login."""
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        users = load_users()
        
        if users.get(username) == password:
            session['logged_in'] = True
            session['username'] = username
            flash('Login successful!', 'success')
            return redirect(url_for('index'))
        else:
            flash('Invalid username or password.', 'error')
            
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    """Handles user signup."""
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if not username or not password:
            flash('Username and password cannot be empty.', 'error')
            return redirect(url_for('signup'))
            
        users = load_users()
        
        if username in users:
            flash('Username already exists. Please choose another.', 'error')
        else:
            users[username] = password
            save_users(users)
            flash('Signup successful! Please log in.', 'success')
            return redirect(url_for('login'))
            
    return render_template('signup.html')

@app.route('/logout')
def logout():
    """Handles user logout."""
    session.pop('logged_in', None)
    session.pop('username', None)
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

if __name__ == '__main__':
    if not MODEL_DATA.get('model'):
        print("\n!!! APPLICATION SETUP WARNING !!!")
        print("The model may not be loaded correctly. Please run 'python train_and_save_model.py' first.")
        
    if not os.path.isdir('templates'):
        print("\n!!! TEMPLATES FOLDER MISSING !!!")
        print("Please create a 'templates' folder.")
        
    app.run(debug=True)