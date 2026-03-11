from sklearn.ensemble import IsolationForest
import pandas as pd

data = pd.DataFrame([[1, 2], [2, 3], [3, 4], [4, 5], [5, 6]], columns=['feature1', 'feature2'])
model = IsolationForest(contamination=0.05, n_estimators=200, random_state=42)
model.fit(data)