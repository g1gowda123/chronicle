"""Appearance embeddings for Re-ID, with an offline colour fallback.

The production backend is OpenCLIP ViT-B-32 (512-D). The colour backend
computes a spatial HSV histogram projected into the same dimensionality, which
keeps the demo and the unit tests completely offline.
"""

from __future__ import annotations

import logging
import threading

import cv2
import numpy as np

from chronicle.perception.config import EmbedderConfig, PerceptionConfig
from chronicle.perception.utils import crop_image, import_available, normalize, resolve_device
from chronicle.types import BBox

LOGGER = logging.getLogger(__name__)


class BaseEmbedder:
    name = "base"
    dimension = 512
    available = True

    def embed_image(self, image: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def embed_images(self, images: list[np.ndarray] | tuple[np.ndarray, ...]) -> np.ndarray:
        """Embed a sequence of whole-frame images cleanly."""
        if not images:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.stack([self.embed_image(img) for img in images])

    def embed_crops(self, frame: np.ndarray, boxes: list[BBox]) -> np.ndarray:
        vectors = []
        for bbox in boxes:
            crop = crop_image(frame, bbox)
            vectors.append(
                np.zeros(self.dimension, dtype=np.float32)
                if crop is None
                else self.embed_image(crop)
            )
        return np.stack(vectors) if vectors else np.zeros((0, self.dimension), np.float32)

    def embed_text(self, text: str) -> np.ndarray | None:
        return None

    def close(self) -> None:
        pass


class ColorEmbedder(BaseEmbedder):
    """Spatial HSV histogram projected to 512 dimensions.

    Deterministic and fast, but only an appearance proxy: useful for the
    synthetic demo and tests, not for production Re-ID.
    """

    name = "color-512"
    dimension = 512

    def __init__(self, config: EmbedderConfig) -> None:
        self.config = config
        self.dimension = int(config.dimension)
        self.grid = 4
        self._bins = (8, 4, 4)
        self._per_cell = int(np.prod(self._bins))
        rng = np.random.default_rng(7)
        self._projection = (
            rng.normal(0.0, 1.0, size=(self._per_cell * self.grid * self.grid, self.dimension))
            / np.sqrt(self.dimension)
        ).astype(np.float32)
        self._cache: dict[bytes, np.ndarray] = {}
        self._lock = threading.Lock()

    def _descriptor(self, image: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        height, width = hsv.shape[:2]
        cells: list[np.ndarray] = []
        for gy in range(self.grid):
            for gx in range(self.grid):
                y1, y2 = int(gy * height / self.grid), int((gy + 1) * height / self.grid)
                x1, x2 = int(gx * width / self.grid), int((gx + 1) * width / self.grid)
                cell = hsv[y1:y2, x1:x2]
                if cell.size == 0:
                    cells.append(np.zeros(self._per_cell, dtype=np.float32))
                    continue
                histogram = cv2.calcHist(
                    [cell], [0, 1, 2], None, list(self._bins), [0, 180, 0, 256, 0, 256]
                )
                flat = histogram.reshape(-1).astype(np.float32)
                norm = float(np.linalg.norm(flat))
                cells.append(flat / norm if norm > 0 else flat)
        descriptor = np.concatenate(cells)
        vector = normalize(descriptor @ self._projection)
        return vector if vector is not None else np.zeros(self.dimension, np.float32)

    def embed_image(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            return np.zeros(self.dimension, dtype=np.float32)
        thumb = cv2.resize(image, (96, 96), interpolation=cv2.INTER_AREA)
        key = thumb.tobytes()
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return cached.copy()
        vector = self._descriptor(thumb)
        with self._lock:
            if len(self._cache) >= max(16, int(self.config.cache_size)):
                self._cache.clear()
            self._cache[key] = vector
        return vector.copy()


class OpenClipEmbedder(BaseEmbedder):
    """OpenCLIP ViT-B-32 adapter (lazy-loaded on first embedding)."""

    name = "openclip"
    dimension = 512

    def __init__(self, config: EmbedderConfig, device: str = "auto") -> None:
        self.config = config
        self.dimension = int(config.dimension)
        self.requested_device = device
        self._model: object | None = None
        self._preprocess: object | None = None
        self._tokenizer: object | None = None
        self._torch: object | None = None
        self._device = "cpu"
        self._fast_prep_spec: tuple[int, tuple[float, float, float], tuple[float, float, float]] | None = None
        self._mean_t: object | None = None
        self._std_t: object | None = None
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            try:
                import open_clip
                import torch
            except Exception as exc:  # pragma: no cover - optional dependency
                raise RuntimeError(
                    "OpenCLIP is not installed. Install perception dependencies with "
                    "`uv sync`, or run with --embedder color."
                ) from exc
            self._device = resolve_device(self.requested_device)
            LOGGER.info(
                "Loading OpenCLIP %s/%s on %s",
                self.config.model,
                self.config.pretrained,
                self._device,
            )
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.config.model,
                pretrained=self.config.pretrained,
                device=self._device,
            )
            model.eval()
            self._model = model
            self._preprocess = preprocess
            self._tokenizer = open_clip.get_tokenizer(self.config.model)
            self._torch = torch
            out_dim = getattr(getattr(model, "visual", None), "output_dim", None)
            if isinstance(out_dim, int) and out_dim > 0:
                self.dimension = out_dim
            else:
                mcfg = open_clip.get_model_config(self.config.model) or {}
                edim = mcfg.get("embed_dim")
                if isinstance(edim, int) and edim > 0:
                    self.dimension = edim
            self._init_fast_prep(preprocess, torch)

    def _init_fast_prep(self, preprocess: object, torch: object) -> None:
        """Extract standard Resize+CenterCrop+Normalize params to bypass PIL overhead."""
        self._fast_prep_spec = None
        self._mean_t = None
        self._std_t = None
        transforms = getattr(preprocess, "transforms", None)
        if not transforms:
            return
        size: int | None = None
        mean: tuple[float, float, float] | None = None
        std: tuple[float, float, float] | None = None
        for t in transforms:
            cname = type(t).__name__
            if cname == "Resize":
                s = getattr(t, "size", None)
                if isinstance(s, int):
                    size = s
            elif cname == "CenterCrop":
                s = getattr(t, "size", None)
                if isinstance(s, (tuple, list)) and len(s) == 2 and s[0] == s[1]:
                    size = int(s[0])
                elif isinstance(s, int):
                    size = s
            elif cname == "Normalize":
                m = tuple(float(v) for v in t.mean)
                sd = tuple(float(v) for v in t.std)
                if len(m) == 3 and len(sd) == 3:
                    mean, std = m, sd
            elif cname not in {"_convert_to_rgb", "MaybeConvertMode", "ToTensor", "MaybeToTensor"}:
                # Callable lambda (_convert_to_rgb) is safe; unknown geometric transforms fall back
                if not callable(t):
                    return
        if size is not None and mean is not None and std is not None:
            self._fast_prep_spec = (size, mean, std)
            self._mean_t = torch.tensor(mean, device=self._device, dtype=torch.float32).view(1, 3, 1, 1)
            self._std_t = torch.tensor(std, device=self._device, dtype=torch.float32).view(1, 3, 1, 1)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _preprocess_batch(self, images: list[np.ndarray]):
        assert self._torch is not None and self._preprocess is not None
        if self._fast_prep_spec is not None and self._mean_t is not None and self._std_t is not None:
            target = self._fast_prep_spec[0]
            if str(self._device).startswith("cuda"):
                import torch.nn.functional as F

                tensors_gpu = []
                for image in images:
                    h, w = image.shape[:2]
                    if h <= w:
                        nh, nw = target, max(target, int(round(w * (target / max(1, h)))))
                    else:
                        nw, nh = target, max(target, int(round(h * (target / max(1, w)))))
                    t = self._torch.from_numpy(np.ascontiguousarray(image)).to(
                        self._device, non_blocking=True
                    )
                    t = t[:, :, [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
                    if nh != h or nw != w:
                        t = F.interpolate(
                            t, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True
                        )
                    y0 = max(0, (nh - target) // 2)
                    x0 = max(0, (nw - target) // 2)
                    tensors_gpu.append(t[:, :, y0 : y0 + target, x0 : x0 + target])
                x = self._torch.cat(tensors_gpu, dim=0)
                return (x - self._mean_t) / self._std_t

            resized: list[np.ndarray] = []
            for image in images:
                h, w = image.shape[:2]
                if h <= w:
                    nh, nw = target, max(target, int(round(w * (target / max(1, h)))))
                else:
                    nw, nh = target, max(target, int(round(h * (target / max(1, w)))))
                interp = cv2.INTER_AREA if (nh < h and nw < w) else cv2.INTER_CUBIC
                res = image if (h == nh and w == nw) else cv2.resize(image, (nw, nh), interpolation=interp)
                y0 = max(0, (nh - target) // 2)
                x0 = max(0, (nw - target) // 2)
                resized.append(res[y0 : y0 + target, x0 : x0 + target])
            arr = np.ascontiguousarray(np.stack(resized))
            x = self._torch.from_numpy(arr).to(self._device, non_blocking=True)
            x = x[:, :, :, [2, 1, 0]].permute(0, 3, 1, 2).float().div_(255.0)
            return (x - self._mean_t) / self._std_t

        from PIL import Image

        tensors = []
        for image in images:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            tensors.append(self._preprocess(Image.fromarray(rgb)))
        return self._torch.stack(tensors).to(self._device)

    def _embed_arrays(self, images: list[np.ndarray]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dimension), dtype=np.float32)
        self.load()
        assert self._torch is not None and self._model is not None
        batch = self._preprocess_batch(images)
        use_fp16 = str(self._device).startswith("cuda")
        with self._lock, self._torch.no_grad():
            if use_fp16:
                with self._torch.amp.autocast("cuda", dtype=self._torch.float16):
                    features = self._model.encode_image(batch)
            else:
                features = self._model.encode_image(batch)
            features = features.float()
            features = features / features.norm(dim=-1, keepdim=True)
        return features.detach().cpu().numpy().astype(np.float32)

    def embed_image(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            return np.zeros(self.dimension, dtype=np.float32)
        return self._embed_arrays([image])[0]

    def embed_images(
        self,
        images: list[np.ndarray] | tuple[np.ndarray, ...],
        *,
        batch_size: int = 32,
    ) -> np.ndarray:
        """Batch-embed whole frames using FP16 CUDA inference when available."""
        if not images:
            return np.zeros((0, self.dimension), dtype=np.float32)
        step = max(1, int(batch_size))
        chunks = [self._embed_arrays(list(images[i : i + step])) for i in range(0, len(images), step)]
        return np.vstack(chunks) if chunks else np.zeros((0, self.dimension), dtype=np.float32)

    def embed_crops(self, frame: np.ndarray, boxes: list[BBox]) -> np.ndarray:
        if not boxes or frame is None or frame.size == 0:
            return np.zeros((len(boxes), self.dimension), dtype=np.float32)
        self.load()
        assert self._torch is not None and self._model is not None
        if (
            str(self._device).startswith("cuda")
            and self._fast_prep_spec is not None
            and self._mean_t is not None
            and self._std_t is not None
        ):
            import torch.nn.functional as F

            fh, fw = frame.shape[:2]
            target = self._fast_prep_spec[0]
            frame_gpu = self._torch.from_numpy(np.ascontiguousarray(frame)).to(
                self._device, non_blocking=True
            )
            frame_rgb = frame_gpu[:, :, [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            tensors_gpu = []
            positions: list[int] = []
            for index, bbox in enumerate(boxes):
                clipped = bbox.clipped(fw, fh)
                x1, y1, x2, y2 = clipped.int_xyxy
                if x2 <= x1 or y2 <= y1:
                    continue
                crop_t = frame_rgb[:, :, y1:y2, x1:x2]
                ch, cw = int(y2 - y1), int(x2 - x1)
                if ch <= cw:
                    nh, nw = target, max(target, int(round(cw * (target / max(1, ch)))))
                else:
                    nw, nh = target, max(target, int(round(ch * (target / max(1, cw)))))
                if nh != ch or nw != cw:
                    crop_t = F.interpolate(
                        crop_t, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True
                    )
                y0 = max(0, (nh - target) // 2)
                x0 = max(0, (nw - target) // 2)
                tensors_gpu.append(crop_t[:, :, y0 : y0 + target, x0 : x0 + target])
                positions.append(index)
            output = np.zeros((len(boxes), self.dimension), dtype=np.float32)
            if not tensors_gpu:
                return output
            batch = (self._torch.cat(tensors_gpu, dim=0) - self._mean_t) / self._std_t
            with self._lock, self._torch.no_grad(), self._torch.amp.autocast(
                "cuda", dtype=self._torch.float16
            ):
                features = self._model.encode_image(batch).float()
                features = features / features.norm(dim=-1, keepdim=True)
            vectors = features.detach().cpu().numpy().astype(np.float32)
            for position, vector in zip(positions, vectors, strict=False):
                output[position] = vector
            return output

        images: list[np.ndarray] = []
        positions = []
        output = np.zeros((len(boxes), self.dimension), dtype=np.float32)
        for index, bbox in enumerate(boxes):
            crop = crop_image(frame, bbox)
            if crop is not None and crop.size:
                images.append(crop)
                positions.append(index)
        if not images:
            return output
        vectors = self._embed_arrays(images)
        for position, vector in zip(positions, vectors, strict=False):
            output[position] = vector
        return output

    def embed_text(self, text: str) -> np.ndarray | None:
        if not text:
            return None
        self.load()
        assert self._torch is not None and self._model is not None and self._tokenizer is not None
        tokens = self._tokenizer([text]).to(self._device)
        with self._lock, self._torch.no_grad():
            features = self._model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.detach().cpu().numpy().astype(np.float32)[0]

    def close(self) -> None:
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._fast_prep_spec = None
        self._mean_t = None
        self._std_t = None


class EmbeddingService:
    """Backend selection plus crop/scene embedding helpers."""

    def __init__(self, config: PerceptionConfig, *, source_name: str = "") -> None:
        self.config = config
        backend = config.embedder.backend.lower()
        if backend == "auto":
            if config.is_demo_source(source_name):
                backend = "color"
            elif import_available("open_clip") and import_available("torch"):
                backend = "openclip"
            else:
                LOGGER.warning("OpenCLIP unavailable; using the colour embedding fallback.")
                backend = "color"
        if backend == "color":
            self._embedder: BaseEmbedder = ColorEmbedder(config.embedder)
        elif backend == "openclip":
            self._embedder = OpenClipEmbedder(config.embedder, config.device)
        else:
            raise ValueError(f"unknown embedder backend: {config.embedder.backend}")

    @property
    def backend(self) -> str:
        return self._embedder.name

    @property
    def dimension(self) -> int:
        return self._embedder.dimension

    @property
    def available(self) -> bool:
        return True

    @property
    def embedder(self) -> BaseEmbedder:
        return self._embedder

    def embed_image(self, image: np.ndarray) -> np.ndarray:
        return self._embedder.embed_image(image)

    def embed_crops(self, frame: np.ndarray, boxes: list[BBox]) -> np.ndarray:
        return self._embedder.embed_crops(frame, boxes)

    def embed_text(self, text: str) -> np.ndarray | None:
        try:
            return self._embedder.embed_text(text)
        except Exception:
            return None

    def embed_scene(self, frame: np.ndarray) -> np.ndarray:
        return self._embedder.embed_image(frame)

    def embed_scenes(
        self,
        frames: list[np.ndarray] | tuple[np.ndarray, ...],
        *,
        batch_size: int = 32,
    ) -> np.ndarray:
        """Batch-embed uniform scene frames cleanly across backends."""
        if isinstance(self._embedder, OpenClipEmbedder):
            return self._embedder.embed_images(frames, batch_size=batch_size)
        return self._embedder.embed_images(frames)

    def close(self) -> None:
        self._embedder.close()


def build_embedder(config: PerceptionConfig, *, source_name: str = "") -> EmbeddingService:
    return EmbeddingService(config, source_name=source_name)
