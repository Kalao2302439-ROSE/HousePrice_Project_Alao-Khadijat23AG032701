# app.py
from flask import Flask, request, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# Load the trained model
model = joblib.load('model/house_price_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from form
        overall_qual = int(request.form['OverallQual'])
        gr_liv_area = float(request.form['GrLivArea'])
        total_bsmt_sf = float(request.form['TotalBsmtSF'])
        garage_cars = int(request.form['GarageCars'])
        full_bath = int(request.form['FullBath'])
        year_built = int(request.form['YearBuilt'])

        # Create a DataFrame for the model
        input_data = pd.DataFrame({
            'OverallQual': [overall_qual],
            'GrLivArea': [gr_liv_area],
            'TotalBsmtSF': [total_bsmt_sf],
            'GarageCars': [garage_cars],
            'FullBath': [full_bath],
            'YearBuilt': [year_built]
        })

        # Make prediction
        prediction = model.predict(input_data)[0]
        
        return render_template('index.html', 
                               prediction_text=f'Estimated House Price: ${prediction:,.2f}')

    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == '__main__':
    app.run(debug=True)