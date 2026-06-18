import os
import numpy as np
import pandas as pd
from glob import glob
from sklearn.preprocessing import StandardScaler
from .utils_data import sun_intensity_map

def load_scalers(args, n_files_to_fit=10):
    folder = os.path.join(args.root_path, 'train_data')
    files = sorted(glob(os.path.join(folder, '*.csv')))
    if not files:
        raise FileNotFoundError(f"❌ 找不到文件: {folder}")

    # 采样拟合文件
    step = max(1, len(files) // max(1, n_files_to_fit))
    files = files[::step]

    all_input_data, all_target_data = [], []
    for file in files:
        df = pd.read_csv(file)
        df['sunlight_score'] = df['Weather Code'].map(sun_intensity_map()).fillna(0.5)
        df = df.dropna(subset=['datetime'])
        all_input_data.append(df[args.input_cols].values)
        all_target_data.append(df[args.target_cols].values)

    scaler_x, scaler_y = StandardScaler(), StandardScaler()
    scaler_x.fit(np.concatenate(all_input_data))
    scaler_y.fit(np.concatenate(all_target_data))
    return scaler_x, scaler_y
