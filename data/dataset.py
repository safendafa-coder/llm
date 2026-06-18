import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from glob import glob
from scipy.spatial import cKDTree
from .utils_data import extract_lat_lon, get_koppen_class, sun_intensity_map

class ImputationDataset(Dataset):
    def __init__(self, args, flag='train', scaler_x=None, scaler_y=None):
        self.args = args
        self.root_path = args.root_path
        self.flag = flag
        self.scaler_x = scaler_x
        self.scaler_y = scaler_y
        self.folder_map = {'train': 'train_data', 'vali': 'vali_data', 'test': 'test_data'}
        self.input_cols = args.input_cols
        self._init_koppen()
        self.meta_info_dict = {"filename": [], "lat": [], "lon": [], "koppen_code": [], "file_idx": [], "weather": []}
        self._load_all_files()

    def _init_koppen(self):
        # path = "/code/dataset/Webnet_earth/Koeppen weather/Koeppen-Geiger-ASCII.txt"
        # 自动适配相对路径
        path = os.path.join(self.args.root_path, "aux_data", "Koeppen-Geiger-ASCII.txt")
        if not os.path.exists(path):
             # 回退尝试在当前目录下找
             path = os.path.join("my_dataset", "aux_data", "Koeppen-Geiger-ASCII.txt")
        
        if not os.path.exists(path):
            print(f"⚠️ 警告: 未找到 Köppen 数据文件: {path}。气候分类功能可能失效。")
            # 创建一个空的 DataFrame 避免报错，或者直接报错
            self.df_koppen = pd.DataFrame(columns=["Latitude", "Longitude", "Cls"])
            self.koppen_tree = None
            self.koppen_coords = None
            return

        df = pd.read_csv(path, sep=r'\s+', names=["Latitude", "Longitude", "Cls"])
        df = df.drop(index=0).dropna().reset_index(drop=True)
        df['Latitude'] = pd.to_numeric(df['Latitude'])
        df['Longitude'] = pd.to_numeric(df['Longitude'])
        self.df_koppen = df
        self.koppen_tree = cKDTree(df[["Longitude", "Latitude"]].to_numpy())
        self.koppen_coords = df[["Longitude", "Latitude"]].to_numpy()

    def _load_all_files(self):
        folder = os.path.join(self.root_path, self.folder_map[self.flag])
        all_files = sorted(glob(os.path.join(folder, '*.csv')))
        if not all_files:
            raise FileNotFoundError(f"❌ 没有找到CSV文件: {folder}")

        # 训练集可按比例抽样
        if self.flag == "train" and getattr(self.args, "train_ratio", 1.0) < 1.0:
            n_select = max(1, int(len(all_files) * self.args.train_ratio))
            mode = getattr(self.args, "sample_mode", "random")
            if mode == "random":
                rng = np.random.RandomState(42)
                all_files = sorted(rng.choice(all_files, n_select, replace=False).tolist())
                print(f"⚡ 使用 {len(all_files)} / {len(glob(os.path.join(folder, '*.csv')))} 训练文件 (随机 {self.args.train_ratio * 100:.0f}%)")
            else:
                all_files = all_files[:n_select]
                print(f"⚡ 使用 {len(all_files)} / {len(glob(os.path.join(folder, '*.csv')))} 训练文件 (顺序 {self.args.train_ratio * 100:.0f}%)")

        self.seq_x_list, self.seq_mask_list, self.seq_x_mark_list, self.seq_x_ture_list = [], [], [], []

        for idx, file in enumerate(tqdm(all_files, desc=f"📦 Loading {self.flag} files")):
            df = self._load_single_file(file)
            if df is None:  # 读失败则跳过
                continue
            lat, lon = extract_lat_lon(file)
            koppen_code = get_koppen_class(lon, lat, self.df_koppen, self.koppen_tree, self.koppen_coords)
            self._append_data(df, idx, lat, lon, koppen_code, file)

        if not self.seq_x_list:
            raise RuntimeError("未成功加载任何样本，请检查数据。")
        self.enc_in = self.seq_x_list[0].shape[1]
        self.meta_info_df = pd.DataFrame(self.meta_info_dict)

    def _load_single_file(self, file):
        try:
            df = pd.read_csv(file, usecols=lambda c: c in self.input_cols or c in ['datetime', 'Weather Code'])
            df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
            df = df.dropna(subset=['datetime'])
            df['sunlight_score'] = df['Weather Code'].map(sun_intensity_map()).fillna(0.5)
            return df
        except Exception:
            return None

    def _append_data(self, df, idx, lat, lon, koppen_code, filename):
        original_input_data = df[self.input_cols].values
        original_target_data = df[self.args.target_cols].values

        hour = df['datetime'].dt.hour
        minute = df['datetime'].dt.minute
        is_observed = (minute == 0) & (hour % 2 == 0)
        mask = (~is_observed).astype(int).values  # 1=需要填充

        scaled_input_data = self.scaler_x.transform(original_input_data) if self.scaler_x else original_input_data
        scaled_target_data = self.scaler_y.transform(original_target_data) if self.scaler_y else original_target_data

        x_with_missing = scaled_input_data.copy()
        x_with_missing[mask == 1] = -999

        df_stamp = np.stack([
            df['datetime'].dt.year,
            df['datetime'].dt.month,
            df['datetime'].dt.day,
            df['datetime'].dt.hour,
            df['datetime'].dt.minute
        ], axis=1)

        for start in range(0, len(df) - self.args.seq_len + 1, self.args.data_stride):
            end = start + self.args.seq_len
            self.seq_x_list.append(x_with_missing[start:end])
            self.seq_x_ture_list.append(scaled_target_data[start:end])
            self.seq_x_mark_list.append(df_stamp[start:end])
            self.seq_mask_list.append(mask[start:end])

            weather = np.array(df['Weather Code'].fillna(-1).astype(int)[start:end])
            self.meta_info_dict["filename"].append(os.path.basename(filename))
            self.meta_info_dict["lat"].append(lat)
            self.meta_info_dict["lon"].append(lon)
            self.meta_info_dict["koppen_code"].append(koppen_code)
            self.meta_info_dict["file_idx"].append(idx)
            self.meta_info_dict["weather"].append(weather)

    def __getitem__(self, index):
        return (
            self.seq_x_list[index],
            self.seq_x_ture_list[index],
            self.seq_x_mark_list[index],
            self.seq_mask_list[index],
            self.meta_info_df.iloc[index]
        )

    def __len__(self):
        return len(self.seq_x_list)

def collate_fn(batch):
    batch_x, batch_x_gt, batch_x_mark, batch_mask, meta_info = zip(*batch)
    return (
        torch.tensor(np.stack(batch_x), dtype=torch.float),
        torch.tensor(np.stack(batch_x_gt), dtype=torch.float),
        torch.tensor(np.stack(batch_x_mark), dtype=torch.float),
        torch.tensor(np.stack(batch_mask), dtype=torch.float),
        pd.DataFrame(meta_info),
    )
