# SMART POWER GRID FAULT DETECTION USING XGBOOST

# This code implements a fault detection system for smart power grids using the XGBoost machine learning algorithm. The system is designed to identify and classify faults in the power grid based on various input features.

# The code includes data preprocessing, model training, and evaluation steps. It utilizes the XGBoost library for building the model and scikit-learn for data manipulation and evaluation metrics.

'''Concepts Used



 Pandas

 DataFrame

 Dataset

 Feature

 Target

 Train-Test Split

 XGBoost

 Boosting

 Decision Trees

 Sequential Learning

 Residual Learning

 Hyperparameters

 Prediction

 Accuracy

 Precision

 Recall

 F1 Score

 Confusion Matrix

 ROC Curve

 AUC Score

 Feature Importance

 New Data Prediction'''


import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import ConfusionMatrixDisplay

from xgboost import XGBClassifier

# Dataset

data = {

"Voltage":[220,225,230,180,175,170,228,222,165,160,
240,245,250,150,155,260,255,248,158,162],

"Current":[5,5.2,5.1,8,8.5,9,5,5.1,9.2,9.5,
4.5,4.8,4.2,10,10.5,4,4.1,4.3,10.2,9.8],

"Temperature":[35,36,34,70,72,75,33,34,78,80,
30,31,29,82,84,28,27,30,83,81],

"Frequency":[50,50,50,48,48,47,50,50,47,46,
50,50,50,46,46,50,50,50,46,46],

"PowerFactor":[0.95,0.96,0.94,0.70,0.68,0.65,
0.97,0.95,0.60,0.58,
0.98,0.99,0.97,0.55,0.54,
0.99,0.98,0.97,0.53,0.52],

"Fault":[0,0,0,1,1,1,0,0,1,1,
0,0,0,1,1,0,0,0,1,1]

}

df = pd.DataFrame(data)

print(df)

# Features
X = df.drop("Fault", axis=1)

# Target
y = df["Fault"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
X,
y,
test_size=0.2,
random_state=42
)

# XGBoost Model
model = XGBClassifier(

n_estimators=100,

learning_rate=0.1,

max_depth=4,

gamma=0.2,

subsample=0.8,

colsample_bytree=0.8,

random_state=42,

eval_metric="logloss"

)

# Training
model.fit(X_train,y_train)

# Prediction
y_pred=model.predict(X_test)

# Accuracy
accuracy=accuracy_score(y_test,y_pred)

print("Accuracy =",accuracy)

# Precision
precision=precision_score(y_test,y_pred)

print("Precision =",precision)

# Recall
recall=recall_score(y_test,y_pred)

print("Recall =",recall)

# F1 Score
f1=f1_score(y_test,y_pred)

print("F1 Score =",f1)

# AUC Score
auc=roc_auc_score(y_test,y_pred)

print("AUC =",auc)

# Confusion Matrix
cm=confusion_matrix(y_test,y_pred)

print(cm)

ConfusionMatrixDisplay(cm).plot()

plt.show()

# Feature Importance
importance=model.feature_importances_

features=X.columns

plt.figure(figsize=(8,5))

plt.bar(features,importance)

plt.title("Feature Importance")

plt.show()

# New Sensor Data

new_data=pd.DataFrame({

"Voltage":[170],

"Current":[9],

"Temperature":[82],

"Frequency":[47],

"PowerFactor":[0.60]

})

prediction=model.predict(new_data)

if prediction[0]==1:

    print("Fault Detected")

else:

    print("System Normal")