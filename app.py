from flask import Flask, render_template, request
import pickle
import numpy as np
import os

print("🔍 LOADING FILES...")
print("model.pkl:", os.path.getsize('model.pkl'), "bytes")
print("index.html:", os.path.getsize('templates/index.html'), "bytes")

model = pickle.load(open('model.pkl', 'rb'))
le_location = pickle.load(open('le_location.pkl', 'rb'))
le_condition = pickle.load(open('le_condition.pkl', 'rb'))
le_garage = pickle.load(open('le_garage.pkl', 'rb'))

print("✅ ALL LOADED! STARTING SERVER...")

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        data = [
            float(request.form['area']),
            int(request.form['bedrooms']),
            int(request.form['bathrooms']),
            int(request.form['floors']),
            int(request.form['year_built']),
            le_location.transform([request.form['location']])[0],
            le_condition.transform([request.form['condition']])[0],
            le_garage.transform([request.form['garage']])[0]
        ]
        prediction = model.predict([data])[0]
    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True, port=5000)

