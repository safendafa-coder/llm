import os
# 设置 Hugging Face 镜像站，解决连接超时问题
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import glob
import torch
import argparse
import pandas as pd
from pathlib import Path
from models.llama_timellm import LLaMA_TIMELLM
# from data.scalers import load_scalers # 移除此行，因为与直接加载 pkl 冲突
import joblib 
from predict import predict_one_file, load_koppen
from accelerate import Accelerator

def get_latest_model_path(base_dir="my_trained_model"):
    """自动查找最近一次训练的模型路径"""
    # 查找所有子目录
    subdirs = glob.glob(os.path.join(base_dir, "*"))
    if not subdirs:
        raise FileNotFoundError(f"没有在 {base_dir} 中找到训练好的模型文件夹！")
    
    # 按修改时间排序，最新的在最后
    latest_subdir = max(subdirs, key=os.path.getmtime)
    
    model_path = os.path.join(latest_subdir, "best_model.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"在 {latest_subdir} 中没找到 best_model.pt")
        
    print(f" 自动加载模型: {model_path}")
    return model_path

def main():
    # --------------------------------------------------------------------------
    # 1. 配置参数 (与 train.py 保持一致)
    # --------------------------------------------------------------------------
    parser = argparse.ArgumentParser()
    
    # 模型相关
    parser.add_argument('--llm_model', type=str, default='TinyLlama/TinyLlama-1.1B-Chat-v1.0') # 保持一致
    parser.add_argument('--llm_dim', type=int, default=2048) # TinyLlama 是 2048
    parser.add_argument('--seq_len', type=int, default=1024) # 升级到 1024
    parser.add_argument('--label_len', type=int, default=0)
    parser.add_argument('--pred_len', type=int, default=0) # 这里的 pred_len 在 Time-LLM 架构中通常设为 0，因为是 seq2seq
    parser.add_argument('--d_model', type=int, default=512)  # 升级到 512
    parser.add_argument('--d_ff', type=int, default=128)
    parser.add_argument('--n_heads', type=int, default=8)    # 升级到 8
    parser.add_argument('--enc_in', type=int, default=9)
    parser.add_argument('--c_out', type=int, default=9)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--patch_len', type=int, default=16)
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--prompt_domain', type=int, default=1)
    parser.add_argument('--llm_layers', type=int, default=16) # 升级到 16
    
    # Prompt (必须提供，否则模型初始化报错)
    parser.add_argument('--content', type=str, default='You are a meteorologist, predicting future meteorological parameters based on the following conditions')
    
    # 路径相关
    parser.add_argument('--root_path', type=str, default=os.path.abspath("my_dataset"))
    parser.add_argument('--test_data_path', type=str, default="test_data")
    parser.add_argument('--llama_path', type=str, default='TinyLlama/TinyLlama-1.1B-Chat-v1.0')
    parser.add_argument('--output_dir', type=str, default="inference_results")
    
    # 是否保存 CSV 结果
    parser.add_argument('--save_csv', action='store_true', default=True)

    # 硬件相关
    parser.add_argument('--device', type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = parser.parse_args()
    
    # 修正 args 结构以适配 LLaMA_TIMELLM
    args.task_name = 'imputation'
    args.model_id = 'inference'
    args.model = 'LLaMA_TIMELLM'
    args.is_training = 0 # 推理模式
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # --------------------------------------------------------------------------
    # 2. 加载 Scaler (标准化工具)
    # --------------------------------------------------------------------------
    print("⚖️ 加载 Scaler...")
    scaler_path = os.path.join(args.root_path, "scalers.pkl")
    
    # 定义列名 (必须与 train.py 一致)
    args.input_cols = ["Temperature", "Relative Humidity", "Dew Point", "Wind Speed", 
                       "Wind Direction", "GHI", "DHI", "DNI", "Pressure"]
    args.target_cols = args.input_cols 

    if not os.path.exists(scaler_path):
        print(" 警告: 找不到 scalers.pkl！正在根据训练数据重新计算...")
        from sklearn.preprocessing import StandardScaler
        
        train_dir = os.path.join(args.root_path, "train_data")
        train_files = glob.glob(os.path.join(train_dir, "*.csv"))
        
        if not train_files:
            raise FileNotFoundError(f"无法重建 Scaler: {train_dir} 下没有训练数据！")
            
        # 收集所有训练数据以计算均值和方差
        data_list = []
        for f in train_files:
            try:
                # 尝试不同的读取方式
                df = pd.read_csv(f)
            except:
                continue
            # 确保包含所有列
            if all(col in df.columns for col in args.input_cols):
                data_list.append(df[args.input_cols].values)
        
        if not data_list:
            raise ValueError("训练数据中找不到所需的列，无法计算 Scaler")
            
        all_data = np.concatenate(data_list, axis=0)
        
        scaler_x = StandardScaler()
        scaler_x.fit(all_data)
        scaler_y = StandardScaler()
        scaler_y.fit(all_data) # 假设输入输出同源
        
        # 保存以便下次使用
        joblib.dump((scaler_x, scaler_y), scaler_path)
        print(f" Scaler 已重建并保存至: {scaler_path}")
        
    else:
        # 直接使用 joblib 加载
        print(f" 从 {scaler_path} 加载 Scaler...")
        scaler_x, scaler_y = joblib.load(scaler_path)
    
    # --------------------------------------------------------------------------
    # 3. 加载模型
    # --------------------------------------------------------------------------
    # 自动查找最佳模型路径
    model_path = get_latest_model_path()
    
    print(" 加载模型架构...")
    accelerator = Accelerator()
    
    # 强制修改 llama_path 为本地缓存或在线路径，防止报错
    # 如果您之前修改了 train.py 的 llama_path，这里也要对应
    
    model = LLaMA_TIMELLM(args).float()
    
    print(" 加载权重...")
    # 处理各种可能的 state_dict 键名不匹配问题 (如 module. 前缀)
    state_dict = torch.load(model_path, map_location=args.device)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
            
    model.load_state_dict(new_state_dict, strict=False) # strict=False 允许加载部分权重(如LoRA)
    model.to(args.device)
    model.eval()
    
    # --------------------------------------------------------------------------
    # 4. 准备辅助数据 (Köppen)
    # --------------------------------------------------------------------------
    print(" 加载地理辅助数据...")
    # 临时修正 dataset.py 中的路径问题，如果没改源码的话
    # 这里直接用 download_aux_data.py 生成的路径
    koppen_path = os.path.join(args.root_path, "aux_data", "Koeppen-Geiger-ASCII.txt")
    
    # 重新定义 load_koppen 逻辑以支持自定义路径
    def load_koppen_custom(path):
        from scipy.spatial import cKDTree
        # 处理可能的格式问题
        try:
            df = pd.read_csv(path, sep='\s+', names=["Latitude", "Longitude", "Cls"], on_bad_lines='skip')
        except:
             df = pd.read_csv(path, delim_whitespace=True, names=["Latitude", "Longitude", "Cls"], on_bad_lines='skip')
        
        # 清理非数值行
        df['Latitude'] = pd.to_numeric(df['Latitude'], errors='coerce')
        df['Longitude'] = pd.to_numeric(df['Longitude'], errors='coerce')
        df = df.dropna()
        
        tree = cKDTree(df[["Longitude", "Latitude"]].values)
        return df, tree

    df_koppen, kdtree = load_koppen_custom(koppen_path)
    
    # --------------------------------------------------------------------------
    # 5. 开始推理
    # --------------------------------------------------------------------------
    test_dir = os.path.join(args.root_path, args.test_data_path)
    test_files = glob.glob(os.path.join(test_dir, "*.csv"))
    
    if not test_files:
        print(f" 在 {test_dir} 没找到 CSV 文件！")
        return

    print(f" 开始推理，共 {len(test_files)} 个文件...")
    
    for i, file_path in enumerate(test_files):
        file_name = os.path.basename(file_path)
        print(f"[{i+1}/{len(test_files)}] 处理: {file_name}")
        
        save_csv_path = Path(args.output_dir) / f"pred_{file_name}"
        metrics_path = Path(args.output_dir) / f"metrics_{file_name}.txt"
        
        try:
            predict_one_file(
                model=model,
                scaler_x=scaler_x,
                scaler_y=scaler_y,
                args=args,
                file_path=Path(file_path),
                save_csv_path=save_csv_path,
                metrics_path=metrics_path,
                df_koppen=df_koppen,
                kdtree=kdtree,
                save_scaled=False # 保存原始尺度结果
            )
            print(f"    完成 -> {save_csv_path}")
        except Exception as e:
            print(f"    失败: {e}")
            import traceback
            traceback.print_exc()

    print("\n 推理全部完成！结果保存在:", args.output_dir)

if __name__ == "__main__":
    main()