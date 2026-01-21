import joblib
import os
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# Load the model
model_path = os.path.join(os.path.dirname(__file__), 'model', 'titanic_survival_model.pkl')
model = joblib.load(model_path)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_text = None
    
    if request.method == 'POST':
        try:
            # Get 5 inputs from the form
            pclass = int(request.form['Pclass'])
            sex = int(request.form['Sex']) # 0=Male, 1=Female
            age = float(request.form['Age'])
            fare = float(request.form['Fare'])
            embarked = int(request.form['Embarked']) # 0=C, 1=Q, 2=S
            
            # Create feature array
            features = np.array([[pclass, sex, age, fare, embarked]])
            
            # Predict
            prediction = model.predict(features)
            
            # Interpret result
            if prediction[0] == 1:
                prediction_text = "SURVIVED"
            else:
                prediction_text = "DID NOT SURVIVE"
                
        except Exception as e:
            prediction_text = f"Error: {str(e)}"

    return render_template('index.html', prediction_text=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)