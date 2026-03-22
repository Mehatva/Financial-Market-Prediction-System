import sys
import os
import pandas as pd
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from models import PyTorchLSTMClassifier

print("Creating fake data...")
X = np.random.rand(2580, 20)
y = np.random.randint(0, 2, 2580)

print("Initializing LSTM...")
model = PyTorchLSTMClassifier(input_size=20)

print("Fitting LSTM...")
try:
    model.fit(X, y)
    print("LSTM Fit complete!")
except Exception as e:
    import traceback
    traceback.print_exc()

print("Testing prediction...")
try:
    preds = model.predict(X)
    print("LSTM Predict complete, preds len:", len(preds))
except Exception as e:
    import traceback
    traceback.print_exc()
