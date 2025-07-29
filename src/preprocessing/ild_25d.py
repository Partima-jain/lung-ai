import numpy as np
import pydicom
from PIL import Image
import torch
from torch.utils.data import Dataset

from preprocessing.load_dicom import normalize_img, IMG_SIZE, WINDOW_MIN, WINDOW_MAX


class ILD2_5D(Dataset):
    """
    2.5D ILD Dataset: loads k adjacent slices (z-axis) centered on (pid, slice_idx),
    applies lung windowing + normalization, stacks them as [k, H, W], and returns
    (tensor, label).
    """

    def __init__(
        self,
        pairs,
        label_map,
        file_map,
        transforms=None,
        k: int = 5,
        cache: bool = False,
    ):
        assert k % 2 == 1, "k must be odd"
        self.pairs = pairs
        self.label_map = label_map
        self.file_map = file_map
        self.transforms = transforms
        self.k = k
        self.half = k // 2
        self.cache_enabled = cache

        # If caching, preload all arrays into RAM
        if self.cache_enabled:
            self.cache = {}
            for key, val in self.file_map.items():
                self.cache[key] = self._read_slice(val)

    def __len__(self):
        return len(self.pairs)

    def _read_slice(self, val):
        """Read a DICOM or image slice into a numpy array."""
        try:
            if isinstance(val, np.ndarray):
                return val
            elif val.lower().endswith(('.tif', '.tiff', '.png', '.jpg')):
                return np.array(Image.open(val).convert("L"), dtype=np.float32)
            else:
                ds = pydicom.dcmread(val, force=True)
                return ds.pixel_array.astype(np.float32)
        except Exception:
            return None

    def load_slice(self, key):
        if self.cache_enabled:
            return self.cache.get(key)

        val = self.file_map.get(key)
        if val is None:
            return None
        return self._read_slice(val)

    def __getitem__(self, idx):
        pid, slice_idx = self.pairs[idx]
        slices = []

        for offset in range(-self.half, self.half + 1):
            key = (pid, slice_idx + offset)
            arr = self.load_slice(key)

            if arr is None:
                fallback_shape = next(iter(self.file_map.values()))
                if isinstance(fallback_shape, str):
                    fallback_shape = self._read_slice(fallback_shape)
                arr = np.zeros_like(fallback_shape, dtype=np.float32)

            arr = np.clip(arr, WINDOW_MIN, WINDOW_MAX)
            tensor = normalize_img(arr)  # → [1, H, W]

            if self.transforms:
                tensor = self.transforms(tensor)
            slices.append(tensor)

        x = torch.cat(slices, dim=0)  # Shape: [k, H, W]
        y = self.label_map.get((pid, slice_idx), 0)
        return x, y