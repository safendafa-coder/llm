import numpy as np
import torch
from sklearn.metrics import r2_score

def get_loss(pred, batch_x_gt, batch_mask, criterion):
    """仅在 mask==1 的位置计算点对点损失"""
    per_point_loss = criterion(pred, batch_x_gt)
    masked_loss = per_point_loss[batch_mask == 1]
    return masked_loss.mean()

@torch.no_grad()
def evaluate_val(model, vali_loader, criterion, accelerator, args):
    model.eval()
    vali_loss = 0.0
    preds_list, trues_list, masks_list = [], [], []

    for batch_x, batch_x_gt, batch_x_mark, batch_mask, meta in vali_loader:
        batch_x = batch_x.to(accelerator.device)
        batch_x_gt = batch_x_gt.to(accelerator.device)
        batch_x_mark = batch_x_mark.to(accelerator.device)
        batch_mask = batch_mask.to(accelerator.device).long()

        pred = model(batch_x, batch_x_mark, batch_mask, meta)
        loss = get_loss(pred, batch_x_gt, batch_mask, criterion)
        vali_loss += loss.item()

        preds_list.append(pred.detach().cpu().numpy())
        trues_list.append(batch_x_gt.detach().cpu().numpy())
        masks_list.append(batch_mask.detach().cpu().numpy())

    model.train()

    preds_arr = np.concatenate(preds_list, axis=0).reshape(-1, preds_list[0].shape[-1])
    trues_arr = np.concatenate(trues_list, axis=0).reshape(-1, trues_list[0].shape[-1])
    mask_arr = np.concatenate(masks_list, axis=0).reshape(-1)

    valid = mask_arr == 1
    if valid.sum() == 0:
        r2 = float('nan')
    else:
        r2 = r2_score(trues_arr[valid], preds_arr[valid], multioutput='uniform_average')

    return vali_loss / max(1, len(vali_loader)), r2
