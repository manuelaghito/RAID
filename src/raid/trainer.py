import copy
import random

import numpy as np
import torch
from pathlib import Path
from raid.losses import masked_mse


def seed_everything(seed):
    """Seed python, numpy and torch (CPU + all GPUs) so model init is repeatable.

    The crops and shuffle order are seeded separately through the DataLoader generator
    (build_dataloaders). cuDNN is set to deterministic algorithms; a few GPU kernels
    (e.g. some upsampling backward passes) can still differ in the last bits between runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    for x, y, mask in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        optimizer.zero_grad()
        loss = masked_mse(model(x), y, mask)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)

@torch.no_grad()
def forward_full(model, x):
    """model(x) for a full grid, robust to a GPU shared with other jobs: on CUDA out-of-memory, free the cache
    and retry once, then run this one sample on the CPU (same fp32 result, slower). Returns on x's device."""
    try:
        return model(x)
    except torch.OutOfMemoryError:
        pass
    torch.cuda.empty_cache()
    try:
        return model(x)
    except torch.OutOfMemoryError:
        pass
    torch.cuda.empty_cache()
    print(f"  CUDA out of memory for a {tuple(x.shape[-2:])} grid, running it on the CPU", flush=True)
    n = torch.get_num_threads()
    torch.set_num_threads(min(n, 8))          # shared machine
    try:
        return copy.deepcopy(model).cpu()(x.cpu()).to(x.device)
    finally:
        torch.set_num_threads(n)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()              # give back the training batches' cache before full grids
    total = 0.0
    for x, y, mask in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        total += masked_mse(forward_full(model, x), y, mask).item()
    return total / len(loader)

def fit(model, train_loader, val_loader, cfg, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)
    ## decay lr from cfg.train.lr to 0 over the run, stepped once per epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.train.epochs)
    out = Path(cfg.output_dir); out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(cfg.train.epochs):
        tr = train_one_epoch(model, train_loader, optimizer, device)
        lr = scheduler.get_last_lr()[0]
        scheduler.step()
        if val_loader is None:
            print(f"epoch {epoch}: train {tr:.4f}  lr {lr:.2e}")
            continue
        va = validate(model, val_loader, device)
        print(f"epoch {epoch}: train {tr:.4f}  val {va:.4f}  lr {lr:.2e}")
        if va < best:
            best = va
            torch.save(model.state_dict(), out / "best.pt")
    if val_loader is None:
        ## no val years (--fold full): keep the last epoch, where the cosine lr has decayed to 0
        torch.save(model.state_dict(), out / "best.pt")

