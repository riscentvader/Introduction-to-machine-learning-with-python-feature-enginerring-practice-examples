import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd
import mglearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge

citibike = mglearn.datasets.load_citibike()
X = citibike.index.astype('int64').values.reshape(-1,1)
y= citibike.values
n_train =184

def eval_on_features(features,target,regressor):
    X_train,X_test = features[:n_train],features[n_train:]
    y_train,y_test = target[:n_train],target[n_train:]
    regressor.fit(X_train,y_train)
    print(regressor.score(X_test,y_test))
    y_pred = regressor.predict(X_test)
    y_pred_train = regressor.predict(X_train)

    plt.figure(figsize=(10,3))
    plt.plot(range(n_train),y_train,label="훈련")
    plt.plot(range(n_train,len(y_test)+n_train),y_test,'-',label='테스트')
    plt.plot(range(n_train),y_pred_train,'--',label='훈련예측')
    plt.plot(range(n_train,len(y_test)+n_train),y_pred,'-',label='테스트예측')
    plt.legend(loc=(1.01,0))
    plt.show()


regressor = RandomForestRegressor(n_estimators=100,random_state=0)
eval_on_features(X,y,regressor)

X_hour =citibike.index.hour.values.reshape(-1,1)
eval_on_features(X_hour,y,regressor)

X_hour_week =np.hstack([citibike.index.dayofweek.values.reshape(-1,1),citibike.index.hour.values.reshape(-1,1)])
eval_on_features(X_hour_week,y,regressor)

X_hour_week_onehot = OneHotEncoder().fit_transform(X_hour_week).toarray()
regressor = LinearRegression()
eval_on_features(X_hour_week_onehot,y,regressor)

poly_transformer = PolynomialFeatures(degree=2,interaction_only=True,include_bias=False)
X_hour_week_onehot_poly = poly_transformer.fit_transform(X_hour_week_onehot)
regressor = Ridge()
eval_on_features(X_hour_week_onehot_poly,y,regressor)


