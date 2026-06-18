import re
import os
import pandas as pd
from scipy.spatial import cKDTree

def extract_lat_lon(filename: str):
    """从文件名中提取经纬度：...lat{lat}-lon{lon}..."""
    match = re.search(r"lat(-?\d+\.\d+)-lon(-?\d+\.\d+)", os.path.basename(filename))
    return float(match.group(1)), float(match.group(2))

def sun_intensity_map():
    """天气代码 → 光照强度映射"""
    return {
        0: 1.00, 1: 0.90, 2: 0.70, 3: 0.30, 45: 0.25, 48: 0.20,
        51: 0.60, 53: 0.50, 55: 0.40, 56: 0.35, 57: 0.30,
        61: 0.55, 63: 0.45, 65: 0.20, 66: 0.35, 67: 0.15,
        71: 0.35, 73: 0.25, 75: 0.10, 77: 0.20, 80: 0.60,
        81: 0.50, 82: 0.30, 85: 0.30, 86: 0.15,
        95: 0.20, 96: 0.10, 99: 0.05,
    }

def get_koppen_class(lon, lat, df_koppen: pd.DataFrame, kdtree: cKDTree, coords_array):
    """给定经纬度返回最近邻柯本气候带编码"""
    _, index = kdtree.query([lon, lat])
    return df_koppen.iloc[index]['Cls']
