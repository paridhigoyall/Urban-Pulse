import pandas as pd
import os
from datetime import datetime

file_path = "data/traffic_data.csv"

def save_data(density):
    time = datetime.now().strftime("%H:%M:%S")

    df = pd.DataFrame([[time, density]], columns=["time", "density"])

    if not os.path.exists(file_path):
        df.to_csv(file_path, index=False)
    else:
        df.to_csv(file_path, mode='a', header=False, index=False)