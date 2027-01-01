
import pickle
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

FEATURES = ['mean radius', 'mean texture', 'mean smoothness', 'mean concavity']

# Load the data
data = load_breast_cancer(as_frame=True)
X = data.data[FEATURES]
y = data.target  # 0 = malignant, 1 = benign

# model
model = make_pipeline(StandardScaler(), LogisticRegression())
# split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model.fit(X_train, y_train)
score = accuracy_score(y_test, model.predict(X_test))
metric = f"Accuracy on test data: {score:.1%}"
bundle = {"model": model, "metric": metric}

with open("model.pkl", "wb") as file:
    pickle.dump(bundle, file)

print(metric)
print("Saved model.pkl")
