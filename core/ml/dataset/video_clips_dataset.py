from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2
from tqdm import tqdm


class VideoClipsDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        clips_dir: Path,
        label_to_idx: dict[str, int],
        num_frames: int = 16,
        size: tuple[int, int] = (224, 224),
        cache_in_ram: bool = True,
        split_name: str = "clips",
    ):
        self.df = df.reset_index(drop=True)
        self.clips_dir = Path(clips_dir)
        self.label_to_idx = label_to_idx
        self.num_frames = num_frames
        self.resize = v2.Resize(size, antialias=True)
        self.cache_in_ram = cache_in_ram
        self.split_name = split_name

        self._labels: list[torch.Tensor] = [
            torch.tensor(self.label_to_idx[str(emocja)], dtype=torch.long)
            for emocja in self.df["emocja"]
        ]
        self._cached_frames: list[torch.Tensor] | None = None

        if self.cache_in_ram:
            self._preload_to_ram()

    def __len__(self) -> int:
        return len(self.df)

    def _sample_indices(self, total_frames: int) -> np.ndarray:
        if total_frames <= 0:
            return np.zeros(self.num_frames, dtype=np.int64)
        if total_frames >= self.num_frames:
            return np.linspace(0, total_frames - 1, num=self.num_frames, dtype=np.int64)
        base = np.arange(total_frames, dtype=np.int64)
        pad = np.full(self.num_frames - total_frames, total_frames - 1, dtype=np.int64)
        return np.concatenate([base, pad])

    def _read_sampled_frames(self, video_path: Path) -> torch.Tensor:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Nie udało się otworzyć pliku wideo: {video_path}")

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            target_indices = self._sample_indices(total_frames)
            wanted = set(int(i) for i in target_indices)
            max_idx = max(wanted) if wanted else -1

            decoded: dict[int, np.ndarray] = {}
            idx = 0
            while idx <= max_idx:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if idx in wanted:
                    decoded[idx] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                idx += 1
        finally:
            cap.release()

        if not decoded:
            return torch.zeros((self.num_frames, 3, *self.resize.size), dtype=torch.uint8)

        last_valid = decoded[max(decoded.keys())]
        frames = [decoded.get(int(i), last_valid) for i in target_indices]
        arr = np.stack(frames, axis=0)  # (T, H, W, C), uint8
        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()  # (T, C, H, W), uint8
        return self.resize(tensor)

    def _preload_to_ram(self) -> None:
        cached: list[torch.Tensor] = []
        pbar = tqdm(
            self.df["plik"],
            desc=f"Preloading ({self.split_name})",
            ncols=120,
        )
        for plik in pbar:
            video_path = self.clips_dir / str(plik)
            cached.append(self._read_sampled_frames(video_path))
        self._cached_frames = cached

    def __getitem__(self, idx: int):
        label = self._labels[idx]
        if self._cached_frames is not None:
            return self._cached_frames[idx], label

        row = self.df.iloc[idx]
        video_path = self.clips_dir / str(row["plik"])
        frames = self._read_sampled_frames(video_path)
        return frames, label