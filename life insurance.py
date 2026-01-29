import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn import metrics


life_insurance=pd.read_csv('/content/insurance.csv')

life_insurance.head()

life_insurance['region'].value_counts()

life_insurance.isnull().sum()

life_insurance.shape

Categorical features

* Sex

* Smoker

* Region


life_insurance.describe()

#distribution of age value
sns.set()
sns.distplot(life_insurance['age'])
plt.title('Age Distribution')
plt.figure(figsize=(6,6))
plt.show()

# Gender column
plt.figure(figsize=(6,6))
sns.countplot(x='sex',data=life_insurance)
plt.title('Gender Distribution')
plt.show()

#distribution of age value
sns.set()
sns.distplot(life_insurance['bmi'])
plt.title('BMI Distribution')
plt.figure(figsize=(6,6))
plt.show()

Normal BMI range-->18.5 to 24.9


plt.figure(figsize=(6,6))
sns.countplot(x='children',data=life_insurance)
plt.title(' Children ')
plt.show()

plt.figure(figsize=(6,6))
sns.countplot(x='smoker',data=life_insurance)
plt.title(' smoker ')
plt.show()

plt.figure(figsize=(6,6))
sns.countplot(x='region',data=life_insurance)
plt.title('Region')
plt.show()

plt.figure(figsize=(6,6))
sns.distplot(life_insurance['charges'])
plt.title('Charges')
plt.show()

Data Pre-processing

Encoding the categorical features

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


life_insurance.replace({'sex':{'male':0,'female':1}},inplace=True)

life_insurance.replace({'smoker':{'yes':0,'no':1}},inplace=True)
life_insurance.replace({'region':{'southeast':0,'southwest':1,'northeast':2,'northwest':3}},inplace=True)

life_insurance.head()


Splitting the features and the target

X=life_insurance.drop(columns='charges',axis=1)
Y=life_insurance['charges']

print(X)

print(Y)

Splitting the data into training and testing

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=2)

print(X.shape,X_train.shape,X_test.shape)

#Loading the linear regressor model
model=LinearRegression()

model.fit(X_train,Y_train)

Model Evaluation


# Loading the training data
training_data_prediction=model.predict(X_train)

r2_score=metrics.r2_score(Y_train,training_data_prediction)

print('R squared value=',r2_score)

# Loading the testing data
testing_data_prediction=model.predict(X_test)

#R2 squared value
r2_score=metrics.r2_score(Y_test,testing_data_prediction)

print('R squared value=',r2_score)

Building a predictive system

import pandas as pd

# Create a DataFrame with the correct feature names18,male,33.77,1,no,southeast
input_data = pd.DataFrame([{
    'age': 31,
    'sex': 1,
    'bmi': 25.77,
    'children': 0,
    'smoker': 1,
    'region': 0
}])

# Predict using the model
prediction = model.predict(input_data)
print("The insurance cost in USD",prediction)

