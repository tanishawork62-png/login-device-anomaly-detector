import numpy as np
from sklearn.ensemble import IsolationForest

X = np.array([[1], [2], [1], [2], [50]])  # login counts per window
preds = IsolationForest(contamination=0.2, random_state=42).fit_predict(X)
print("Anomalies (-1 = flag):", preds)