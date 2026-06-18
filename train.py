import os
# 设置 Hugging Face 镜像站，解决连接超时问题
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import random
import time
from argparse import ArgumentParser, Namespace
from datetime import datetime
import numpy as np
import torch
import transformers
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from accelerate import Accelerator, DistributedDataParallelKwargs
from data.dataset import ImputationDataset, collate_fn
from data.scalers import load_scalers
from models.llama_timellm import LLaMA_TIMELLM
from utils.metrics import get_loss, evaluate_val

transformers.logging.set_verbosity_error()

def set_seed(seed: int = 42):
    """全局设置随机种子，保证可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

def build_default_args() -> Namespace:
    ratio = 1.0
    sp_name = f"Llama_ratio_{ratio}"
    timestamp = datetime.now().strftime("%Y_%B_%d_%H-%M")
    save_dir = f"my_trained_model/{sp_name}-{timestamp}"
    return Namespace(
        # 基本
        log_name="1h-mask-linear",
        train_ratio=ratio,
        model=sp_name,
        timestamp=datetime.now().strftime("%Y--%m--%d__%H--%M"),
        model_save_path=os.path.join(save_dir, "save_model.pt"),
        model_finetune_save_path=os.path.join(save_dir, "best_model.pt"),

        # 数据
        root_path=r"/root/autodl-tmp/LLM4Weather/my_dataset",
        n_files_to_fit=1000,
        device=None,
        input_cols=['Temperature', 'Relative Humidity', 'Dew Point', 'Wind Speed', 'Wind Direction', 'GHI', 'DHI', 'DNI', 'Pressure'],
        target_cols=['Temperature', 'Relative Humidity', 'Dew Point', 'Wind Speed', 'Wind Direction', 'GHI', 'DHI', 'DNI', 'Pressure'],

        # 时序
        seq_len=1024, # 增加序列长度，捕捉更长依赖
        data_stride=4096,

        # 模型
        d_model=512,  # 增加特征维度
        n_heads=8,    # 增加注意力头数
        dropout=0.1,  # 增加一点 Dropout 防止过拟合

        # LLM
        llm_model='Llama',
        llm_dim=2048, 
        # llama_path="/code/my_model/Llama3.2-Instruct/unpacked",
        # 暂时使用 TinyLlama 以确保能跑通，如果您有本地 LLaMA 权重，请改回绝对路径
        llama_path="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        llm_layers=16, # 使用更多 LLM 层 (TinyLlama 共 22 层)

        # Prompt
        content='You are a meteorologist, predicting future meteorological parameters based on the following conditions',

        # 训练
        train_epochs=200,
        batch_size=4,
        learning_rate=1e-4,
        early_stop_patience=500,

        # 采样
        sample_mode="random",
    )

def parse_cli_args(defaults: Namespace) -> Namespace:
    p = ArgumentParser()
    p.add_argument("--root_path", type=str, default=defaults.root_path)
    p.add_argument("--llama_path", type=str, default=defaults.llama_path)
    p.add_argument("--train_ratio", type=float, default=defaults.train_ratio)
    p.add_argument("--batch_size", type=int, default=defaults.batch_size)
    p.add_argument("--train_epochs", type=int, default=defaults.train_epochs)
    p.add_argument("--learning_rate", type=float, default=defaults.learning_rate)
    p.add_argument("--seq_len", type=int, default=defaults.seq_len)
    p.add_argument("--data_stride", type=int, default=defaults.data_stride)
    p.add_argument("--d_model", type=int, default=defaults.d_model)
    p.add_argument("--n_heads", type=int, default=defaults.n_heads)
    p.add_argument("--dropout", type=float, default=defaults.dropout)
    p.add_argument("--n_files_to_fit", type=int, default=defaults.n_files_to_fit)
    p.add_argument("--content", type=str, default=defaults.content)
    p.add_argument("--model_save_path", type=str, default=defaults.model_save_path)
    p.add_argument("--model_finetune_save_path", type=str, default=defaults.model_finetune_save_path)
    p.add_argument("--early_stop_patience", type=int, default=defaults.early_stop_patience)
    p.add_argument("--sample_mode", type=str, default=defaults.sample_mode, choices=["random", "sequential"])
    args = p.parse_args([])  # 若你要命令行运行，改成 p.parse_args()
    # 把没暴露的默认参数也带上
    for k, v in vars(defaults).items():
        if k not in vars(args):
            setattr(args, k, v)
    return args

def main(args: Namespace):
    # 归一化器
    scaler_x, scaler_y = load_scalers(args, n_files_to_fit=args.n_files_to_fit)
    
    # 显式保存 Scaler，以便推理时使用
    import joblib
    scaler_save_path = os.path.join(args.root_path, "scalers.pkl")
    joblib.dump((scaler_x, scaler_y), scaler_save_path)
    print(f" Scaler 已保存至: {scaler_save_path}")

    # 数据
    train_ds = ImputationDataset(args=args, flag="train", scaler_x=scaler_x, scaler_y=scaler_y)
    vali_ds = ImputationDataset(args=args, flag="vali", scaler_x=scaler_x, scaler_y=scaler_y)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    vali_loader = DataLoader(vali_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    # 模型
    model = LLaMA_TIMELLM(args).float()

    # 一个 batch 打印检查
    bx, bgt, bmk, bmsk, meta = next(iter(train_loader))
    print("一个 batch 加载成功：")
    print(f"   输入特征 batch_x.shape: {bx.shape}")
    print(f"   预测特征 batch_x_gt.shape: {bgt.shape}")
    print(f"  时间戳 batch_x_mark.shape: {bmk.shape}")
    print(f"  掩码标记 batch_mask.shape: {bmsk.shape}")
    print(f"  文件名: {meta.iloc[0]['filename']}, 经纬度: ({meta.iloc[0]['lat']}, {meta.iloc[0]['lon']})")

    return args, train_loader, vali_loader, scaler_x, scaler_y, model

def train(args, train_loader, vali_loader, model):
    # 日志
    os.makedirs(os.path.dirname(args.model_save_path), exist_ok=True)
    log_filename = f"{args.model}--{args.log_name}--{args.timestamp}.txt"
    log_path = os.path.join(".", log_filename)
    log_file = open(log_path, "w", encoding="utf-8")
    print("===== Args 参数列表 =====", file=log_file, flush=True)
    for k, v in vars(args).items():
        print(f"{k}: {v}", file=log_file, flush=True)
    print("=" * 50, file=log_file, flush=True)

    # Accelerator
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    frozen_layers, trainable_layers = [], []
    for name, p in model.named_parameters():
        (trainable_layers if p.requires_grad else frozen_layers).append(name)
    print("Frozen layers:\n" + "\n".join(f"- {n}" for n in frozen_layers), file=log_file, flush=True)
    print("\nTrainable layers:\n" + "\n".join(f"- {n}" for n in trainable_layers), file=log_file, flush=True)

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.learning_rate)
    criterion = torch.nn.L1Loss(reduction='none')
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.9, patience=7)

    train_loader, vali_loader, model, optimizer = accelerator.prepare(train_loader, vali_loader, model, optimizer)

    best_vali_loss = float('inf')
    early_stop_counter = 0
    patience = getattr(args, "early_stop_patience", 500)

    model.train()
    print("开始训练")
    for epoch in range(args.train_epochs):
        start_time = time.time()
        total_loss = 0.0
        epoch_start_time = time.time()

        for batch_idx, (batch_x, batch_x_gt, batch_x_mark, batch_mask, meta) in enumerate(train_loader):
            batch_x = batch_x.to(accelerator.device)
            batch_x_gt = batch_x_gt.to(accelerator.device)
            batch_x_mark = batch_x_mark.to(accelerator.device)
            batch_mask = batch_mask.to(accelerator.device).long()

            pred = model(batch_x, batch_x_mark, batch_mask, meta)
            loss = get_loss(pred, batch_x_gt, batch_mask, criterion)

            optimizer.zero_grad()
            accelerator.backward(loss)
            optimizer.step()

            total_loss += loss.item()

            if (batch_idx + 1) % 10 == 0:
                avg_loss = total_loss / (batch_idx + 1)
                elapsed_time = time.time() - epoch_start_time
                remaining_batches = len(train_loader) - (batch_idx + 1)
                remaining_time = (elapsed_time / (batch_idx + 1)) * remaining_batches
                msg = (f"  [Batch {batch_idx + 1}/{len(train_loader)}] "
                       f"Avg Loss: {avg_loss:.6f} | Elapsed: {elapsed_time:.1f}s | Remaining: {remaining_time:.1f}s")
                accelerator.print(msg)

        train_loss = total_loss / max(1, len(train_loader))
        vali_loss, vali_r2 = evaluate_val(model, vali_loader, criterion, accelerator, args)
        scheduler.step(train_loss)
        current_lr = optimizer.param_groups[0]['lr']
        epoch_time = time.time() - start_time

        epoch_msg = (f"Epoch {epoch + 1}/{args.train_epochs} | Time: {epoch_time:.1f}s | "
                     f"Train Loss: {train_loss:.6f} | Vali Loss: {vali_loss:.6f} | R2: {vali_r2:.4f} | LR: {current_lr:.2e}")
        print(epoch_msg)
        print(epoch_msg, file=log_file, flush=True)

        if vali_loss < best_vali_loss:
            best_vali_loss = vali_loss
            early_stop_counter = 0
            if accelerator.is_main_process:
                torch.save(accelerator.unwrap_model(model).state_dict(), args.model_finetune_save_path)
                accelerator.print(f" Best model saved at epoch {epoch + 1} → {args.model_finetune_save_path}")
                print(f" Best model saved at epoch {epoch + 1} → {args.model_finetune_save_path}", file=log_file, flush=True)
        else:
            early_stop_counter += 1
            msg = f" No improvement. Early stop counter: {early_stop_counter}/{patience}"
            accelerator.print(msg)
            print(msg, file=log_file, flush=True)
            if early_stop_counter >= patience:
                accelerator.print(" Early stopping triggered.")
                print(" Early stopping triggered.", file=log_file, flush=True)
                break

        # 移除每轮都保存 save_model.pt 的逻辑
        # if accelerator.is_main_process:
        #     epoch_path = args.model_save_path.replace(".pt", f"_epoch{epoch + 1}.pt")
        #     torch.save(accelerator.unwrap_model(model).state_dict(), epoch_path)

    log_file.close()
    return model, accelerator.device

if __name__ == "__main__":
    set_seed(42)
    defaults = build_default_args()
    args = parse_cli_args(defaults)
    args, train_loader, vali_loader, scaler_x, scaler_y, model = main(args)
    model, device = train(args, train_loader, vali_loader, model)