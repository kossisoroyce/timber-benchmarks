import xgboost as xgb
from sklearn.datasets import make_classification
import json
import os

os.makedirs('models', exist_ok=True)

X, y = make_classification(n_samples=10000, n_features=30, n_informative=15, random_state=42)

depths = [2, 4, 6, 8, 10]
n_trees = 50

for d in depths:
    print(f"Training depth {d}...")
    model = xgb.XGBClassifier(n_estimators=n_trees, max_depth=d, random_state=42)
    model.fit(X, y)
    model.save_model(f"models/xgb_depth_{d}.json")

print("Done generating scaling models.")
