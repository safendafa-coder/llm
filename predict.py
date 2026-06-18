import os
import random
from argparse import ArgumentParser, Namespace
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from accelerate import Accelerator, DistributedDataParallelKwargs
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from data.utils_data import extract_lat_lon, sun_intensity_map, get_koppen_class
from data.scalers import load_scalers
from models.llama_timellm import LLaMA_TIMELLM

# -----------------------
# 通用：随机种子
# -----------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


# -----------------------
# 推理：柯本气候文件加载（简化）
# -----------------------
def load_koppen():
    import pandas as pd
    from scipy.spatial import cKDTree

    path = "/code/dataset/Webnet_earth/Koeppen weather/Koeppen-Geiger-ASCII.txt"
    df = pd.read_csv(path, delim_whitespace=True, names=["Latitude", "Longitude", "Cls"]).dropna().reset_index(drop=True)
    # 数据第一行通常是表头行的残留，丢弃
    df = df.drop(index=0)
    df['Latitude'] = pd.to_numeric(df['Latitude'])
    df['Longitude'] = pd.to_numeric(df['Longitude'])
    tree = cKDTree(df[["Longitude", "Latitude"]].values)
    return df, tree


# -----------------------
# 推理：单文件预测 & 指标
# -----------------------
@torch.no_grad()
def predict_one_file(
    model: torch.nn.Module,
    scaler_x,
    scaler_y,
    args: Namespace,
    file_path: Path,
    save_csv_path: Path,
    metrics_path: Path,
    df_koppen,
    kdtree,
    save_scaled: bool = False,
):
    """
    - 读取 CSV（要求有 datetime 或 date 列、输入特征列、Weather Code）
    - 生成 mask（分钟==0 => 观测点；其他=>需要插补/预测）
    - 模型预测 (按 seq_len 窗口滑动)，拼接后反归一化
    - 非负特征截断
    - 计算指标（默认仅对非整点进行）
    - 可选保存预测 CSV（--save_csv）
    - 保存 _metrics.txt
    """
    if metrics_path.exists():
        # 已经完成，跳过
        return

    # 1) 读数据
    df = pd.read_csv(file_path, engine="pyarrow") if file_path.suffix.lower() == ".csv" else pd.read_csv(file_path)
    if 'date' in df.columns:
        df['datetime'] = pd.to_datetime(df['date'], errors='coerce')
    else:
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    df = df.dropna(subset=['datetime'])

    df['sunlight_score'] = df['Weather Code'].map(sun_intensity_map()).fillna(0.5)

    # 2) 全局标准化（用 train_data 拟合得到的 scaler）
    input_data = scaler_x.transform(df[args.input_cols].values)
    out_data   = scaler_y.transform(df[args.target_cols].values)

    # 3) 掩码：分钟==0 视为观测点，其余时刻为需要预测（1）
    hour = df['datetime'].dt.hour
    minute = df['datetime'].dt.minute
    is_observed = (minute == 0)
    mask = (~is_observed).astype(int).values  # 1=预测目标，0=观测点

    # 4) 时间戳
    df_stamp = np.stack([
        df['datetime'].dt.year,
        df['datetime'].dt.month,
        df['datetime'].dt.day,
        df['datetime'].dt.hour,
        df['datetime'].dt.minute
    ], axis=1)

    # 5) 经纬度 + 柯本气候码
    lat, lon = extract_lat_lon(str(file_path))
    koppen_code = get_koppen_class(lon, lat, df_koppen, kdtree, None)

    # 6) 构造模型输入（把需要预测的点置成 -999）
    input_masked = input_data.copy()
    input_masked[mask == 1] = -999

    # 7) 以 seq_len 为步长切片（尾段补齐）
    seq_len = args.seq_len
    num_rows = len(df)

    windows_x, windows_y, windows_mark, windows_mask = [], [], [], []
    windows_time, windows_weather = [], []

    for start in range(0, num_rows - seq_len + 1, seq_len):
        end = start + seq_len
        windows_x.append(input_masked[start:end])
        windows_y.append(out_data[start:end])
        windows_mark.append(df_stamp[start:end])
        windows_mask.append(mask[start:end])
        windows_time.append(df['datetime'].iloc[start:end])
        windows_weather.append(df['Weather Code'].fillna(-1).astype(int)[start:end])

    remainder = num_rows % seq_len
    default_datetime = pd.Timestamp("2099-01-01 00:00:00")
    if remainder != 0 and num_rows > seq_len:
        start = num_rows - remainder
        padded_input = np.full((seq_len, input_data.shape[1]), -999.0)
        padded_true = np.full((seq_len, out_data.shape[1]), 0.0)
        padded_stamp = np.zeros((seq_len, df_stamp.shape[1]))
        padded_mask = np.ones(seq_len, dtype=int)
        padded_time = pd.Series([default_datetime] * seq_len)
        padded_weather = np.full(seq_len, -1, dtype=int)

        actual_len = num_rows - start
        padded_input[:actual_len] = input_masked[start:]
        padded_true[:actual_len] = out_data[start:]
        padded_stamp[:actual_len] = df_stamp[start:]
        padded_mask[:actual_len] = mask[start:]
        padded_time[:actual_len] = df['datetime'].iloc[start:]
        padded_weather[:actual_len] = df['Weather Code'].fillna(-1).astype(int).iloc[start:]

        windows_x.append(padded_input)
        windows_y.append(padded_true)
        windows_mark.append(padded_stamp)
        windows_mask.append(padded_mask)
        windows_time.append(padded_time)
        windows_weather.append(padded_weather)

    # 8) 前向推理
    preds_scaled_list = []
    device = args.device
    for i in range(len(windows_x)):
        x_input = torch.tensor(windows_x[i]).float().unsqueeze(0).to(device)
        x_mark  = torch.tensor(windows_mark[i]).float().unsqueeze(0).to(device)
        x_mask  = torch.tensor(windows_mask[i]).long().unsqueeze(0).to(device)

        meta_df = pd.DataFrame([{
            'filename': os.path.basename(str(file_path)),
            'lat': lat, 'lon': lon,
            'koppen_code': koppen_code,
            'file_idx': -1,
            'weather': windows_weather[i]
        }])

        pred_scaled = model(x_input, x_mark, x_mask, meta_df).cpu().numpy()[0]
        preds_scaled_list.append(pred_scaled)

    preds_scaled = np.concatenate(preds_scaled_list, axis=0)
    true_scaled  = np.concatenate(windows_y, axis=0)
    masks_full   = np.concatenate(windows_mask, axis=0)
    all_times    = pd.concat(windows_time).values

    # 9) 反归一化
    if save_scaled:
        preds_final, true_final = preds_scaled, true_scaled
    else:
        preds_final = scaler_y.inverse_transform(preds_scaled)
        true_final  = scaler_y.inverse_transform(true_scaled)

    # 10) 非负特征截断
    non_negative_features = {"GHI", "DHI", "DNI", "Wind Speed", "Pressure"}
    for idx, col in enumerate(args.target_cols):
        if col in non_negative_features:
            preds_final[:, idx] = np.maximum(preds_final[:, idx], 0)

    # 11) 组装输出表、把观测点用真值覆盖
    mask_valid = all_times != np.datetime64(default_datetime)
    data = {"time": all_times[mask_valid], "mask": masks_full[mask_valid]}
    for j, col in enumerate(args.target_cols):
        data[f"pred_{col}"] = preds_final[mask_valid, j]
        data[f"true_{col}"] = true_final[mask_valid, j]
    df_results = pd.DataFrame(data)

    if "mask" in df_results.columns:
        observed = df_results["mask"].values == 0
        for col in args.target_cols:
            pcol = f"pred_{col}"
            tcol = f"true_{col}"
            if pcol in df_results.columns and tcol in df_results.columns:
                df_results.loc[observed, pcol] = df_results.loc[observed, tcol].astype(df_results[pcol].dtype)

    # 12) 指标（默认仅评估非整点 minute!=0）
    eval_idx = (pd.to_datetime(df_results['time']).dt.minute != 0)
    eval_true = df_results.loc[eval_idx, [f'true_{c}' for c in args.target_cols]].values
    eval_pred = df_results.loc[eval_idx, [f'pred_{c}' for c in args.target_cols]].values

    feature_means = scaler_y.mean_
    feature_stds  = scaler_y.scale_

    r2_list, mae_list, mse_list, rmse_list, norm_mae_list = [], [], [], [], []
    per_feature_metrics = []
    for i, col in enumerate(args.target_cols):
        y_t, y_p = eval_true[:, i], eval_pred[:, i]
        r2  = r2_score(y_t, y_p)
        mae = mean_absolute_error(y_t, y_p)
        mse = mean_squared_error(y_t, y_p)
        rmse = np.sqrt(mse)
        y_tn = (y_t - feature_means[i]) / feature_stds[i]
        y_pn = (y_p - feature_means[i]) / feature_stds[i]
        nmae = mean_absolute_error(y_tn, y_pn)
        per_feature_metrics.append((col, r2, mae, nmae, mse, rmse, feature_means[i], feature_stds[i]))
        r2_list.append(r2); mae_list.append(mae); mse_list.append(mse); rmse_list.append(rmse); norm_mae_list.append(nmae)

    def _mean_excluding(exclude_cols):
        keep = [i for i, c in enumerate(args.target_cols) if c not in exclude_cols]
        return float(np.mean([r2_list[i] for i in keep])) if keep else float(np.mean(r2_list))

    overall = {
        "R2": float(np.mean(r2_list)),
        "R2_without_GHI": _mean_excluding({"GHI"}),
        "R2_without_DHI": _mean_excluding({"DHI"}),
        "R2_without_DNI": _mean_excluding({"DNI"}),
        "MAE": float(np.mean(mae_list)),
        "Normalized_MAE": float(np.mean(norm_mae_list)),
        "MSE": float(np.mean(mse_list)),
        "RMSE": float(np.mean(rmse_list)),
    }

    # 13) 可选保存 CSV
    if args.save_csv:
        save_csv_path.parent.mkdir(parents=True, exist_ok=True)
        df_results.to_csv(save_csv_path, index=False)

    # 14) 保存 metrics
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("=== Overall Metrics (mean across features) ===\n")
        f.write(f"R2: {overall['R2']:.4f}\n")
        f.write(f"R2_without_GHI: {overall['R2_without_GHI']:.4f}\n")
        f.write(f"R2_without_DHI: {overall['R2_without_DHI']:.4f}\n")
        f.write(f"R2_without_DNI: {overall['R2_without_DNI']:.4f}\n")
        f.write(f"MAE: {overall['MAE']:.4f}\n")
        f.write(f"Normalized MAE (std multiples): {overall['Normalized_MAE']:.4f}\n")
        f.write(f"MSE: {overall['MSE']:.4f}\n")
        f.write(f"RMSE: {overall['RMSE']:.4f}\n\n")
        f.write("=== Per-Feature Metrics ===\n")
        f.write("Feature\tR2\tMAE\tNorm_MAE(stdx)\tMSE\tRMSE\tMean\tStd\n")
        for col, r2_, mae_, nmae_, mse_, rmse_, mean_, std_ in per_feature_metrics:
            f.write(f"{col}\t{r2_:.4f}\t{mae_:.4f}\t{nmae_:.4f}\t{mse_:.4f}\t{rmse_:.4f}\t{mean_:.4f}\t{std_:.4f}\n")


# -----------------------
# 批量推理入口
# -----------------------
def run_inference(args: Namespace):
    # 加载 scaler（和训练一致：从 train_data 统计）
    scaler_x, scaler_y = load_scalers(args, n_files_to_fit=args.n_files_to_fit)

    # 模型
    model = LLaMA_TIMELLM(args).float()
    if not os.path.isfile(args.ckpt_path):
        raise FileNotFoundError(f"未找到模型权重：{args.ckpt_path}")
    state = torch.load(args.ckpt_path, map_location="cpu")
    model.load_state_dict(state, strict=True)

    # 分布式加速设置
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
    args.device = accelerator.device
    model.to(args.device)
    model.eval()

    # 柯本气候
    df_koppen, kdtree = load_koppen()

    test_dir = Path(args.test_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(test_dir.glob("*.csv"))
    print(f"📂 共发现测试数据文件数量: {len(files)}")

    processed, skipped = 0, 0
    for i, f in enumerate(files):
        stem = f.stem
        metrics_path = out_dir / f"{stem}_metrics.txt"
        save_csv_path = out_dir / f"{stem}.csv"

        if metrics_path.exists():
            print(f"⏩ [{i+1}/{len(files)}] 已完成: {metrics_path.name}，跳过。")
            skipped += 1
            continue

        print(f"🚀 [{i+1}/{len(files)}] 处理中: {f.name}")
        predict_one_file(
            model=model,
            scaler_x=scaler_x,
            scaler_y=scaler_y,
            args=args,
            file_path=f,
            save_csv_path=save_csv_path,
            metrics_path=metrics_path,
            df_koppen=df_koppen,
            kdtree=kdtree,
            save_scaled=False,
        )
        processed += 1

    print("\n✅ 推理完成")
    print(f"   📄 总文件数: {len(files)}")
    print(f"   ✅ 处理完成: {processed}")
    print(f"   ⏭️ 跳过文件: {skipped}")


# -----------------------
# CLI
# -----------------------
def build_default_args() -> Namespace:
    ratio = 0.7
    sp_name = f"infer_LLaMA_ratio_{ratio}"
    timestamp = datetime.now().strftime("%Y_%B_%d_%H-%M")
    save_dir = f"pred_results/{sp_name}-{timestamp}"
    return Namespace(
        # 数据
        root_path=r"/code/dataset/Webnet_earth/paper_dataset_80_20_split/",
        test_dir=r"/code/dataset/Webnet_earth/全球数据1x1(10分钟精度)",  # ← 按需改
        output_dir=save_dir,

        # 特征
        input_cols=['Temperature', 'Dew Point', 'Wind Speed', 'Wind Direction', 'GHI', 'DHI', 'DNI', 'Pressure'],
        target_cols=['Temperature', 'Dew Point', 'Wind Speed', 'Wind Direction', 'GHI', 'DHI', 'DNI', 'Pressure'],

        # 模型结构
        seq_len=512,
        data_stride=4096,
        d_model=256,
        n_heads=4,
        dropout=0.0,

        # LLM
        llm_model='Llama',
        llm_dim=3072,
        llama_path="/code/my_model/Llama3.2-Instruct/unpacked",
        content='You are a meteorologist, predicting future meteorological parameters based on the following conditions',

        # scaler
        n_files_to_fit=1000,

        # 权重
        ckpt_path="my_trained_model/best_model.pt",  # ← 传入训练好的 best_model.pt

        # 其他
        device=None,
        save_csv=True,     # 是否导出每个文件的预测 CSV
    )


def parse_cli_args(defaults: Namespace) -> Namespace:
    p = ArgumentParser()
    p.add_argument("--root_path", type=str, default=defaults.root_path)
    p.add_argument("--test_dir", type=str, default=defaults.test_dir)
    p.add_argument("--output_dir", type=str, default=defaults.output_dir)
    p.add_argument("--input_cols", nargs="+", default=defaults.input_cols)
    p.add_argument("--target_cols", nargs="+", default=defaults.target_cols)
    p.add_argument("--seq_len", type=int, default=defaults.seq_len)
    p.add_argument("--d_model", type=int, default=defaults.d_model)
    p.add_argument("--n_heads", type=int, default=defaults.n_heads)
    p.add_argument("--dropout", type=float, default=defaults.dropout)
    p.add_argument("--llama_path", type=str, default=defaults.llama_path)
    p.add_argument("--llm_dim", type=int, default=defaults.llm_dim)
    p.add_argument("--content", type=str, default=defaults.content)
    p.add_argument("--n_files_to_fit", type=int, default=defaults.n_files_to_fit)
    p.add_argument("--ckpt_path", type=str, default=defaults.ckpt_path)
    p.add_argument("--save_csv", action="store_true", default=defaults.save_csv)
    args = p.parse_args([])  # 若命令行运行，改为 p.parse_args()
    # 把没暴露的默认参数也带上
    for k, v in vars(defaults).items():
        if k not in vars(args):
            setattr(args, k, v)
    return args


if __name__ == "__main__":
    set_seed(42)
    defaults = build_default_args()
    args = parse_cli_args(defaults)
    run_inference(args)
