import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Data logic mentioned by the instructor (500 samples):
# Columns: 'miles per week', 'farthest run', 'qualified for Boston Marathon'
# 'miles per week' ranges 30-120 (mean 55, std 10)
# 'farthest run' ranges 12-26 (mean 18, std 3)
# 'qualified' is the target (1 or 0) based on distance and consistency

# Split into X (features) and y (target)
X = df.iloc[:, 0:2]  # miles per week and farthest run
y = df.iloc[:, 2]    # qualified for Boston Marathon

from sklearn.model_selection import train_test_split

# Split into 80% training and 20% testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=33, test_size=0.2)

from sklearn.svm import SVC

# Initialize and fit the basic model
model = SVC()
model.fit(X_train, y_train)

# Check the baseline score (resulted in 0.75)
print(model.score(X_test, y_test))
'''for C (regularization).
 Higher C values allow for a more "curvy" line to better fit the data points,
 while lower values favor a straighter line'''

# Test low regularization
model_reg0 = SVC(C=0.1)
model_reg0.fit(X_train, y_train)
print(model_reg0.score(X_test, y_test)) # Result: 0.74

# Test standard regularization
model_reg1 = SVC(C=1)
model_reg1.fit(X_train, y_train)
print(model_reg1.score(X_test, y_test)) # Result: 0.75

# Test high regularization
model_reg2 = SVC(C=1000)
model_reg2.fit(X_train, y_train)
print(model_reg2.score(X_test, y_test)) # Result: 0.77
'''5. Tuning Gamma
Gamma affects how much influence individual data points have on the decision boundary. 
High gamma means points must be close to the line to be considered,
 while low gamma means they can be farther away'''

# Test low gamma
gamma0 = SVC(gamma=0.1)
gamma0.fit(X_train, y_train)
print(gamma0.score(X_test, y_test)) # Result: 0.77

# Test medium gamma (this performed best)
gamma1 = SVC(gamma=1)
gamma1.fit(X_train, y_train)
print(gamma1.score(X_test, y_test)) # Result: 0.81

# Test high gamma
gamma2 = SVC(gamma=1000)
gamma2.fit(X_train, y_train)
print(gamma2.score(X_test, y_test)) # Result: 0.80
#6. Comparing Kernels

# Test Linear Kernel
model_linear = SVC(kernel='linear')
model_linear.fit(X_train, y_train)
print(model_linear.score(X_test, y_test)) # Result: 0.74

# Test RBF Kernel (Default)
model_rbf = SVC(kernel='rbf')
model_rbf.fit(X_train, y_train)
print(model_rbf.score(X_test, y_test))   # Result: 0.75