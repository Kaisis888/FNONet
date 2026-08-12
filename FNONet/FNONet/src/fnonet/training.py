from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import nn


@dataclass
class TrainerConfig:
    epochs: int = 100
    lr: float = 3e-4
    weight_decay: float = 2e-3
    patience: int = 12
    min_delta: float = 0.0
    grad_clip: float = 1.0
    amp: bool = True


class FNONetTrainer:
    def __init__(self, model: nn.Module, config: Optional[TrainerConfig] = None, device: Optional[str] = None):
        self.model = model
        self.config = config or TrainerConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)

    def _loss(self, logits, target, class_weight=None):
        task = self.model.config.task
        if task == "classification":
            return nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.long().reshape(-1), weight=class_weight)
        if task == "multilabel":
            return nn.functional.binary_cross_entropy_with_logits(logits, target.to(logits.dtype))
        target = target.to(logits.dtype)
        if logits.shape[-1] == 1 and target.shape == logits.shape[:-1]:
            target = target.unsqueeze(-1)
        return nn.functional.mse_loss(logits, target)

    def fit(self, train_loader, val_loader=None, class_weight=None) -> Dict[str, list]:
        cfg = self.config
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
        use_amp = cfg.amp and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        weight = None if class_weight is None else torch.as_tensor(class_weight, dtype=torch.float32, device=self.device)
        best_state, best_loss, wait = None, float("inf"), 0
        history = {"train_loss": [], "val_loss": []}
        for _ in range(cfg.epochs):
            self.model.train()
            total, count = 0.0, 0
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(self.device.type, enabled=use_amp):
                    loss = self._loss(self.model(x), y, weight)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
                total += float(loss.detach()) * len(x)
                count += len(x)
            train_loss = total / max(count, 1)
            val_loss = self.evaluate(val_loader, class_weight=weight)["loss"] if val_loader is not None else train_loss
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            scheduler.step(val_loss)
            if val_loss < best_loss - cfg.min_delta:
                best_loss, wait = val_loss, 0
                best_state = copy.deepcopy(self.model.state_dict())
            else:
                wait += 1
                if val_loader is not None and wait >= cfg.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return history

    @torch.inference_mode()
    def evaluate(self, loader, class_weight=None) -> Dict[str, float]:
        self.model.eval()
        total, count, correct, elements = 0.0, 0, 0, 0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            logits = self.model(x)
            loss = self._loss(logits, y, class_weight)
            total += float(loss) * len(x)
            count += len(x)
            if self.model.config.task == "classification":
                pred = logits.argmax(dim=-1)
                target = y.long()
                correct += int((pred.reshape(-1) == target.reshape(-1)).sum())
                elements += target.numel()
        out = {"loss": total / max(count, 1)}
        if self.model.config.task == "classification":
            out["accuracy"] = correct / max(elements, 1)
        return out

    @torch.inference_mode()
    def predict(self, loader) -> torch.Tensor:
        self.model.eval()
        out = []
        for batch in loader:
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            out.append(self.model.predict(x.to(self.device)).cpu())
        return torch.cat(out, dim=0)
