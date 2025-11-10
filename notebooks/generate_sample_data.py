import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Configuration
start_date = datetime(2024, 1, 1)
end_date = datetime(2024, 6, 30) # Approx 6 months of data
frequency = 'H'
output_path = '../data/demand_data.csv' # Goes up one level to data/

# Generate Timestamps
timestamps = pd.date_range(start=start_date, end=end_date, freq=frequency, inclusive='left')
N = len(timestamps)

# 1. Generate Temperature (Simple sine wave + noise)
time_index = np.arange(N)
temp_base = 15 + 10 * np.sin(2 * np.pi * time_index / (365 * 24 * 4)) # Annual cycle for season
temp_noise = np.random.normal(0, 2, N)
temperature = temp_base + temp_noise
temperature = np.clip(temperature, 5, 35) # Keep temperatures realistic

# 2. Generate Demand (Base + Hourly/Daily/Weekly patterns + Noise)
# Base demand centered around 300
demand_base = 300 + 50 * np.sin(2 * np.pi * time_index / (24 * 7)) # Weekly pattern
demand_hourly = 150 * np.sin(2 * np.pi * (timestamps.hour - 12) / 24) # Peak around noon/evening
demand_noise = np.random.normal(0, 15, N)

demand = demand_base + demand_hourly + demand_noise + (temperature * 5) # Temp adds to demand
demand = np.clip(demand, 150, 600) # Keep demand realistic

# 3. Create DataFrame
df = pd.DataFrame({
    'timestamp': timestamps,
    'temperature': temperature.round(1),
    'demand': demand.round(1)
})

# 4. Save to CSV
df.to_csv(output_path, index=False)
print(f"Successfully generated {N} records and saved to {output_path}")