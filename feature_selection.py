import os
import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd
import mglearn
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectPercentile,f_classif
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE

cancer = load_breast_cancer()
rng = np.random.RandomState(42)
noise = rng.normal(size=(len(cancer.data),50))
X_w_noise = np.hstack([cancer.data, noise])

X_train, X_test, y_train, y_test = train_test_split(X_w_noise,cancer.target,random_state=0,test_size=.5)

select = SelectPercentile(score_func=f_classif,percentile=50)
select.fit(X_train,y_train)
X_train_selected = select.transform(X_train)
X_test_selected = select.transform(X_test)

lr = LogisticRegression(max_iter=5000)
lr.fit(X_train,y_train)
print(lr.score(X_test,y_test))
lr.fit(X_train_selected,y_train)
print(lr.score(X_test_selected,y_test))

select = SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=42),threshold='median')
select.fit(X_train,y_train)
X_train_l1 = select.transform(X_train)
X_test_l1 = select.transform(X_test)
lr = LogisticRegression(max_iter=5000)
lr.fit(X_train_l1,y_train)
print(lr.score(X_test_l1,y_test))

select = RFE(RandomForestClassifier(n_estimators=100,random_state=42),n_features_to_select=40)
select.fit(X_train,y_train)

X_train_rfe = select.transform(X_train)
X_test_rfe = select.transform(X_test)
lr = LogisticRegression(max_iter=5000)
lr.fit(X_train_rfe,y_train)
print(lr.score(X_test_rfe,y_test))
