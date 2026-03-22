import pandas as pd
import numpy as np

# Mock data
data = pd.DataFrame({
    'Close': [100, 100, 100, 100, 100, 100],
    'High':  [100, 101, 102, 100, 100, 100],  # hits 1.5% profit at step 2
    'Low':   [100, 100, 99, 90, 100, 100]     # hits 1.0% stop at step 3
})

horizon = 3
profit_target = 0.015
stop_loss = 0.010

future_high_returns = pd.DataFrame({i: (data['High'].shift(-i) - data['Close']) / data['Close'] for i in range(1, horizon+1)})
future_low_returns = pd.DataFrame({i: (data['Low'].shift(-i) - data['Close']) / data['Close'] for i in range(1, horizon+1)})

hit_profit = future_high_returns >= profit_target
hit_stop = future_low_returns <= -stop_loss

profit_hit_step = hit_profit.idxmax(axis=1)
stop_hit_step = hit_stop.idxmax(axis=1)

profit_any = hit_profit.any(axis=1)
stop_any = hit_stop.any(axis=1)

profit_first = profit_any & (~stop_any | (profit_hit_step < stop_hit_step))

print("Hit Profit:\n", hit_profit)
print("Hit Stop:\n", hit_stop)
print("Profit First:\n", profit_first)
