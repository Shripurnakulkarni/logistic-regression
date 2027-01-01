
A Flask web app that uses logistic regression to classify a breast tumour sample as benign or malignant.

# Inputs
- Mean radius
- Mean texture
- Mean smoothness
- Mean concavity

# Model
- Algorithm: Logistic Regression with feature scaling (Scikit-learn)
- Dataset: Scikit-learn breast cancer dataset
- Split: 80% training, 20% testing
- Accuracy on test data: 96.5%

# Tech stack
Python, Flask, Pandas, Scikit-learn, HTML, CSS

# Project structure
- train_model.py : trains and saves the model
- app.py : Flask backend
- templates/index.html : web page
- static/style.css : styling

# How to run
pip install flask pandas numpy scikit-learn
python train_model.py
python app.py

Then open http://127.0.0.1:5000

## Note
This is a learning project and not for medical diagnosis.
