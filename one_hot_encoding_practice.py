import os
import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd
import mglearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

data = pd.read_csv(os.path.join(mglearn.datasets.DATA_PATH,"adult.data"),header=None, index_col=False,names=['age','workclass','fnlwgt','education','education-num','marital-status','occupation','relationship','race','gender','capital-gain','capital-loss','house-per-week','native-country','income'])
data = data[['age','workclass','education','gender','house-per-week','occupation','income']]
'''print(data.head())
print("원본특성:",list(data.columns))
'''
data_dummies = pd.get_dummies(data)
'''
print("범주형 변환 후 특성:",list(data_dummies.columns))
print(data_dummies.head())'''

features = data_dummies.loc[:,'age':'occupation_ Transport-moving']
X = features.values
y = data_dummies['income_ >50K'].values

X_train, X_test, y_train, y_test = train_test_split(X,y,random_state=0)
logreg = LogisticRegression(max_iter=1000)
logreg.fit(X_train,y_train)
print(logreg.score(X_test,y_test))

'''
demo_df = pd.DataFrame({'숫자특성':[0,1,2,1],'범주형특성':['양말','여우','양말','상자']})
ohe = OneHotEncoder(sparse_output=False)

print(ohe.fit_transform(demo_df))
print(ohe.get_feature_names_out())
'''

ct = ColumnTransformer([("scaling",StandardScaler(),['age','house-per-week']),("onehot",OneHotEncoder(sparse_output=False),['workclass','education','gender','occupation'])])

data_feature = data.drop("income",axis=1)
X_train, X_test, y_train, y_test = train_test_split(data_feature,data.income,random_state=0)

ct.fit(X_train)
X_train_trans = ct.transform(X_train)
X_test_trans = ct.transform(X_test)

logreg = LogisticRegression(max_iter=1000)
logreg.fit(X_train_trans,y_train)
print(logreg.score(X_test_trans,y_test))