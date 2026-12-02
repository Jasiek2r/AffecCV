import time
import torch
import torch.nn as nn
from torchvision.transforms import v2
from tqdm import tqdm

from core.ml.model_provider import ModelProvider


class MlEngine:
    def __init__(
        self,
        num_classes: int = 6,
        batch_size: int = 256,
        epochs: int = 10,
        lr: float = 3e-5,
        weight_decay: float = 1e-2,
        debug_batches: int = 5,
    ):
        self.amp_dtype = torch.float16
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.debug_batches = debug_batches

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gpu_transforms = v2.Compose([
            v2.ConvertImageDtype(self.amp_dtype),
            v2.Lambda(lambda x: x / 255.0),
        ])

        model = ModelProvider.get_model(num_classes=self.num_classes)
        self.model = model.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.device.type == "cuda")

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _run_epoch(self, loader, epoch_idx: int, is_train: bool = True):
        self.model.train(is_train)

        total_loss = 0.0
        correct = 0
        total = 0
        steps = len(loader)

        prefix = "Train" if is_train else "Eval"
        pbar = tqdm(loader, desc=f"{prefix} Epoch {epoch_idx + 1}/{self.epochs}", ncols=120)

        ctx = torch.enable_grad() if is_train else torch.no_grad()
        with ctx:
            for step_idx, (x, y) in enumerate(pbar):
                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)

                if x.dtype == torch.uint8:
                    x = self.gpu_transforms(x)
                else:
                    x = x.to(dtype=self.amp_dtype)

                if is_train:
                    self.optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.device.type == "cuda",
                ):
                    logits = self.model(x)
                    loss = self.criterion(logits, y)

                if is_train:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                bs = y.size(0)
                total_loss += loss.item() * bs
                correct += (logits.argmax(dim=1) == y).sum().item()
                total += bs

                if step_idx < self.debug_batches and is_train:
                    pbar.set_postfix(
                        loss=f"{total_loss / total:.4f}",
                        acc=f"{correct / total:.4f}",
                    )

        avg_loss = total_loss / max(total, 1)
        avg_acc = correct / max(total, 1)
        return avg_loss, avg_acc, steps

    def train(self, train_loader, val_loader=None):
        history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "epoch_time_s": [],
            "total_train_time_s": 0.0,
        }

        self._sync()
        train_start = time.perf_counter()

        for epoch in range(self.epochs):
            self._sync()
            epoch_start = time.perf_counter()

            train_loss, train_acc, _ = self._run_epoch(train_loader, epoch, is_train=True)
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)

            msg = f"Epoch {epoch + 1}/{self.epochs} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}"

            if val_loader is not None:
                val_loss, val_acc = self.validate(val_loader, epoch_idx=epoch)
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)
                msg += f" | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"

            self._sync()
            epoch_elapsed = time.perf_counter() - epoch_start
            history["epoch_time_s"].append(epoch_elapsed)
            msg += f" | Time: {epoch_elapsed:.2f}s"

            print(msg, flush=True)

        self._sync()
        total_elapsed = time.perf_counter() - train_start
        history["total_train_time_s"] = total_elapsed
        print(f"Total training time: {total_elapsed:.2f}s", flush=True)

        return history

    def validate(self, val_loader, epoch_idx: int = 0):
        val_loss, val_acc, _ = self._run_epoch(val_loader, epoch_idx, is_train=False)
        return val_loss, val_acc

    def test(self, test_loader):
        self._sync()
        start = time.perf_counter()
        test_loss, test_acc, _ = self._run_epoch(test_loader, epoch_idx=0, is_train=False)
        self._sync()
        elapsed = time.perf_counter() - start
        print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f} | Time: {elapsed:.2f}s", flush=True)
        return {"loss": test_loss, "acc": test_acc, "time_s": elapsed}