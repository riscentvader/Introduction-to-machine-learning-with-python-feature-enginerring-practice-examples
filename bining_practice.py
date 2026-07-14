import os
import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd
import mglearn
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.preprocessing import PolynomialFeatures

X,y = mglearn.datasets.make_wave(n_samples=120)
line = np.linspace(-3,3,1000,endpoint=False).reshape(-1,1)
reg = DecisionTreeRegressor(min_samples_leaf=3).fit(X,y)
plt.plot(line,reg.predict(line),label="결정트리")
reg = LinearRegression().fit(X,y)
plt.plot(line,reg.predict(line),label="선형회귀")
plt.plot(X[:,0],y,'o',c='k')
plt.show()

kb = KBinsDiscretizer(n_bins=10,strategy='uniform',encode='onehot-dense')
kb.fit(X)
X_binned = kb.transform(X)
line_binned = kb.transform(line)
reg = DecisionTreeRegressor(min_samples_leaf=3).fit(X_binned,y)
plt.plot(line,reg.predict(line_binned),label="결정트리")
reg = LinearRegression().fit(X_binned,y)
plt.plot(line,reg.predict(line_binned),label="선형회귀")
plt.plot(X[:,0],y,'o',c='k')
plt.show()

X_combined=np.hstack([X,X_binned])
line_combined =np.hstack([line,line_binned])
reg = LinearRegression().fit(X_combined,y)
plt.plot(line,reg.predict(line_combined),label="선형회귀")
plt.plot(X[:,0],y,'o',c='k')
plt.show()

X_product =np.hstack([X_binned, X * X_binned])
line_product =np.hstack([line_binned,line*line_binned])
reg = LinearRegression().fit(X_product,y)
plt.plot(line,reg.predict(line_product),label="선형회귀")
plt.plot(X[:,0],y,'o',c='k')
plt.show()

poly = PolynomialFeatures(degree=10,include_bias=False)
poly.fit(X)
X_poly = poly.transform(X)
line_poly = poly.transform(line)
reg = LinearRegression().fit(X_poly,y)
plt.plot(line,reg.predict(line_poly),label="선형회귀")
plt.plot(X[:,0],y,'o',c='k')
plt.show()

