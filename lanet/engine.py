import random

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, adjust=None, use_amp=True):
    model.train()
    total_loss = 0.0
    total_n = 0
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            logits = model(x)
            if adjust is not None:
                logits = adjust(logits)
            loss = criterion(logits, y)
        if use_amp and device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * y.size(0)
        total_n += y.size(0)
    return total_loss / max(total_n, 1)


@torch.no_grad()


def predict(model, loader, device, adjust=None, use_amp=True):
    model.eval()
    all_probs, all_y, all_ids = [], [], []
    for x, y, ids in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            logits = model(x)
            if adjust is not None:
                logits = adjust(logits)
            probs = torch.softmax(logits.float(), dim=-1)
        all_probs.append(probs.cpu())
        all_y.append(y)
        all_ids.extend(list(ids))
    y_true = torch.cat(all_y).numpy()
    probs = torch.cat(all_probs).numpy()
    return y_true, probs, all_ids
