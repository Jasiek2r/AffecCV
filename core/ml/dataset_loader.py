from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader

from core.ml.dataset.video_clips_dataset import VideoClipsDataset


class DatasetLoader:
    def __init__(
        self,
        batch_size: int = 8,
        dataset_root: str = "/tmp/s193315/dataset_zadanie3_A",
        num_frames: int = 32,
        num_workers: int = 4,
        cache_in_ram: bool = True,
        seed: int = 42,
    ):
        self.batch_size = batch_size
        self.dataset_root = Path(dataset_root)
        self.num_frames = num_frames
        self.num_workers = num_workers
        self.cache_in_ram = cache_in_ram
        self.seed = seed

        self.csv_path = self.dataset_root / "etykiety.csv"
        self.clips_dir = self.dataset_root / "klipy"

    def _split_by_video(self, df: pd.DataFrame):
        groups = df["video_id"]
        gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=self.seed)
        train_val_idx, test_idx = next(gss_test.split(df, groups=groups))

        train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
        gss_val = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=self.seed)
        train_idx, val_idx = next(gss_val.split(train_val_df, groups=train_val_df["video_id"]))

        return (
            train_val_df.iloc[train_idx].reset_index(drop=True),
            train_val_df.iloc[val_idx].reset_index(drop=True),
            df.iloc[test_idx].reset_index(drop=True),
        )

    def load(self):
        df = pd.read_csv(self.csv_path)
        df = df.dropna(subset=["plik", "emocja"]).reset_index(drop=True)

        emotions = sorted(df["emocja"].astype(str).unique())
        label_to_idx = {emotion: idx for idx, emotion in enumerate(emotions)}

        train_df, val_df, test_df = self._split_by_video(df)

        ds_kwargs = {
            "clips_dir": self.clips_dir,
            "label_to_idx": label_to_idx,
            "num_frames": self.num_frames,
            "size": (224, 224),
            "cache_in_ram": self.cache_in_ram,
        }

        train_ds = VideoClipsDataset(train_df, **ds_kwargs)
        val_ds = VideoClipsDataset(val_df, **ds_kwargs)
        test_ds = VideoClipsDataset(test_df, **ds_kwargs)

        common_loader_kwargs = {
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "pin_memory": True,
            "persistent_workers": self.num_workers > 0,
            "prefetch_factor": 2 if self.num_workers > 0 else None,
        }

        train_loader = DataLoader(
            train_ds,
            shuffle=True,
            drop_last=len(train_ds) >= self.batch_size,
            **common_loader_kwargs,
        )
        val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **common_loader_kwargs)
        test_loader = DataLoader(test_ds, shuffle=False, drop_last=False, **common_loader_kwargs)

        return train_loader, val_loader, test_loader