"""Dense self-supervised visual matching for label-free visual queries (VQ2D).

Uses DINOv2 spatial patch tokens with interior query-patch Chamfer matching and
connected-component box extraction, plus optional bidirectional 5 fps local track
expansion around a winning timestamp.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from typing import Any

import cv2
import numpy as np

from chronicle.types import BBox


def _hsv_histogram(crop: np.ndarray) -> np.ndarray:
    """Compact normalised HSV colour histogram for instance tie-breaking."""
    if crop is None or crop.size == 0:
        return np.zeros(1, dtype=np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).reshape(-1)
    hist = np.asarray(hist, dtype=np.float32)
    norm = float(np.linalg.norm(hist))
    return hist / norm if norm > 1e-8 else hist


def _hsv_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0
    return float(np.dot(a, b))


def box_from_heatmap(
    hmap: np.ndarray,
    py: int,
    px: int,
    frame_w: int,
    frame_h: int,
    query_aspect: float,
    *,
    thresh_ratio: float = 0.78,
) -> BBox:
    """Grow a connected component around ``(py, px)`` in a patch heatmap."""
    gh, gw = hmap.shape
    peak = float(hmap[py, px])
    thresh = max(0.15, peak * thresh_ratio)
    visited = np.zeros_like(hmap, dtype=bool)
    queue: deque[tuple[int, int]] = deque([(py, px)])
    visited[py, px] = True
    min_y, max_y, min_x, max_x = py, py, px, px
    max_rad_y = max(3, gh // 3)
    max_rad_x = max(3, gw // 3)
    while queue:
        cy, cx = queue.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < gh and 0 <= nx < gw and not visited[ny, nx]:
                if abs(ny - py) <= max_rad_y and abs(nx - px) <= max_rad_x and hmap[ny, nx] >= thresh:
                    visited[ny, nx] = True
                    queue.append((ny, nx))
                    min_y = min(min_y, ny)
                    max_y = max(max_y, ny)
                    min_x = min(min_x, nx)
                    max_x = max(max_x, nx)

    if max_x == min_x and max_y == min_y:
        aspect = min(2.0, max(0.5, query_aspect))
        bw = max(frame_w / gw * 1.6, (frame_h / gh * 1.6) * aspect)
        bh = max(frame_h / gh * 1.6, bw / aspect)
        cx_p = (px + 0.5) * (frame_w / gw)
        cy_p = (py + 0.5) * (frame_h / gh)
        return BBox(cx_p - bw / 2.0, cy_p - bh / 2.0, cx_p + bw / 2.0, cy_p + bh / 2.0).clipped(frame_w, frame_h)

    x1 = max(0.0, (min_x - 0.15) * (frame_w / gw))
    y1 = max(0.0, (min_y - 0.15) * (frame_h / gh))
    x2 = min(float(frame_w), (max_x + 1.15) * (frame_w / gw))
    y2 = min(float(frame_h), (max_y + 1.15) * (frame_h / gh))
    return BBox(x1, y1, x2, y2).clipped(frame_w, frame_h)


def is_available() -> bool:
    """Return True when ``timm`` and ``torch`` can be imported."""
    try:
        import timm  # noqa: F401
        import torch  # noqa: F401
    except Exception:
        return False
    return True


class DenseVisualMatcher:
    """Lazy DINOv2 dense patch-token matcher with bounded LRU frame cache."""

    def __init__(
        self,
        model_name: str = "vit_small_patch14_dinov2.lvd142m",
        *,
        target_height: int = 448,
        target_width: int = 798,
        cache_frames: int = 128,
    ) -> None:
        import timm
        import torch

        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = (
            timm.create_model(model_name, pretrained=True, dynamic_img_size=True)
            .to(self.device)
            .eval()
        )
        cfg = timm.data.resolve_model_data_config(self.model)
        self._mean = torch.tensor(cfg["mean"], device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(cfg["std"], device=self.device).view(1, 3, 1, 1)
        self.target_height = target_height
        self.target_width = target_width
        self.cache_frames = max(0, int(cache_frames))
        self._frame_cache: OrderedDict[int, tuple[Any, int, int, np.ndarray]] = OrderedDict()
        self._route_cache: dict[int, Any] = {}

    def close(self) -> None:
        self._frame_cache.clear()
        self._route_cache.clear()
        self.model = None  # type: ignore[assignment]

    def _preprocess(self, bgr: np.ndarray, hw: tuple[int, int]) -> Any:
        torch = self._torch
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tensor = (
            torch.from_numpy(rgb)
            .to(device=self.device, dtype=torch.float32)
            .permute(2, 0, 1)
            .unsqueeze(0)
            / 255.0
        )
        tensor = torch.nn.functional.interpolate(tensor, size=hw, mode="bicubic", align_corners=False)
        return (tensor - self._mean) / self._std

    def embed_dense(self, bgr: np.ndarray, target_h: int, target_w: int) -> tuple[Any, int, int]:
        torch = self._torch
        th = max(42, (target_h // 14) * 14)
        tw = max(42, (target_w // 14) * 14)
        x = self._preprocess(bgr, (th, tw))
        with torch.inference_mode():
            toks = self.model.forward_features(x)[:, self.model.num_prefix_tokens :, :]
            gh, gw = th // 14, tw // 14
            fmap = toks.view(1, gh, gw, -1).permute(0, 3, 1, 2)
            fmap = torch.nn.functional.normalize(fmap, dim=1)
        return fmap, gh, gw

    def encode_query(self, crop: np.ndarray) -> tuple[Any, np.ndarray, float, int]:
        """Return ``(q_center_tokens, q_hsv, q_aspect, topk_k)`` for a query crop."""
        q_aspect = float(crop.shape[1]) / max(1.0, float(crop.shape[0]))
        if q_aspect >= 1.0:
            qw_t = min(140, max(56, int(round(84 * min(2.0, q_aspect)))))
            qh_t = max(56, int(round(qw_t / min(2.0, q_aspect))))
        else:
            qh_t = min(140, max(56, int(round(84 / max(0.5, q_aspect)))))
            qw_t = max(56, int(round(qh_t * max(0.5, q_aspect))))
        qfmap, qgh, qgw = self.embed_dense(crop, qh_t, qw_t)
        y0, y1 = (1, qgh - 1) if qgh >= 4 else (0, qgh)
        x0, x1 = (1, qgw - 1) if qgw >= 4 else (0, qgw)
        q_center = qfmap[0, :, y0:y1, x0:x1].reshape(qfmap.shape[1], -1).T
        topk_k = max(2, min(int(q_center.shape[0]), max(3, int(q_center.shape[0]) // 3)))
        return q_center, _hsv_histogram(crop), q_aspect, topk_k

    def frame_features(
        self, frame_index: int | None, frame: np.ndarray
    ) -> tuple[Any, int, int, np.ndarray]:
        if frame_index is not None and self.cache_frames > 0 and frame_index in self._frame_cache:
            self._frame_cache.move_to_end(frame_index)
            return self._frame_cache[frame_index]
        fmap, gh, gw = self.embed_dense(frame, self.target_height, self.target_width)
        entry = (fmap, gh, gw, frame)
        if frame_index is not None and self.cache_frames > 0:
            self._frame_cache[frame_index] = entry
            if len(self._frame_cache) > self.cache_frames:
                self._frame_cache.popitem(last=False)
        return entry

    def score_frame(
        self,
        frame: np.ndarray,
        q_center: Any,
        q_hsv: np.ndarray,
        q_aspect: float,
        topk_k: int,
        *,
        frame_index: int | None = None,
        thresh_ratio: float = 0.78,
        near_box: BBox | None = None,
    ) -> tuple[float, BBox | None]:
        """Score a frame against ``encode_query`` outputs and extract best BBox."""
        fmap, gh, gw, cf = self.frame_features(frame_index, frame)
        fh, fw = cf.shape[:2]
        ftoks = fmap[0].reshape(fmap.shape[1], -1)
        topk_vals, _ = (q_center @ ftoks).topk(topk_k, dim=0)
        hmap = topk_vals.mean(dim=0).view(gh, gw).cpu().numpy()

        if near_box is not None:
            cx_n = 0.5 * (near_box.x1 + near_box.x2) / fw * gw
            cy_n = 0.5 * (near_box.y1 + near_box.y2) / fh * gh
            rad_x = max(6.0, near_box.width / fw * gw * 2.5)
            rad_y = max(6.0, near_box.height / fh * gh * 2.5)
            yy, xx = np.ogrid[:gh, :gw]
            mask = ((yy - cy_n) / rad_y) ** 2 + ((xx - cx_n) / rad_x) ** 2 <= 1.5
            if mask.any():
                hmap = np.where(mask, hmap, hmap * 0.5)

        flat_order = np.argsort(hmap.ravel())[::-1]
        peaks: list[tuple[int, int]] = []
        for idx in flat_order:
            py, px = int(idx // gw), int(idx % gw)
            if all(abs(py - oy) > 3 or abs(px - ox) > 3 for oy, ox in peaks):
                peaks.append((py, px))
            if len(peaks) >= 3:
                break

        best_score = -1.0
        best_box: BBox | None = None
        for py, px in peaks:
            box = box_from_heatmap(hmap, py, px, fw, fh, q_aspect, thresh_ratio=thresh_ratio)
            bx1 = max(0, int(box.x1 / fw * gw))
            bx2 = min(gw, max(bx1 + 1, int(np.ceil(box.x2 / fw * gw))))
            by1 = max(0, int(box.y1 / fh * gh))
            by2 = min(gh, max(by1 + 1, int(np.ceil(box.y2 / fh * gh))))
            reg_toks = fmap[0, :, by1:by2, bx1:bx2].reshape(fmap.shape[1], -1)
            sim_sub = q_center @ reg_toks
            # Bidirectional Chamfer penalizes oversized clutter boxes that inflate q2r alone.
            q2r = float(sim_sub.max(dim=1).values.mean().item())
            r2q = float(sim_sub.max(dim=0).values.mean().item())
            chamfer = 0.65 * q2r + 0.35 * r2q
            sub = cf[int(box.y1) : int(box.y2), int(box.x1) : int(box.x2)]
            hsv_s = _hsv_similarity(q_hsv, _hsv_histogram(sub)) if sub.size > 0 else 0.0
            combined = 0.88 * chamfer + 0.12 * hsv_s
            if combined > best_score:
                best_score = combined
                best_box = box
        return best_score, best_box

    def route_contexts(
        self,
        contexts: list[Any],
        q_center: Any,
        *,
        candidate_frames: int = 16,
        max_timestamp: float | None = None,
        min_gap_s: float = 1.0,
    ) -> list[Any]:
        """Rank causally eligible ``ContextFrame``s via cached 224x224 DINOv2 patch similarity."""
        torch = self._torch
        eligible = [
            ctx
            for ctx in contexts
            if ctx.image_jpeg and (max_timestamp is None or ctx.timestamp <= max_timestamp)
        ]
        if not eligible:
            return []
        missing = [ctx for ctx in eligible if ctx.frame_index not in self._route_cache]
        if missing:
            n_pre = int(getattr(self.model, "num_prefix_tokens", 1))
            use_fp16 = str(self.device).startswith("cuda")
            for start in range(0, len(missing), 64):
                chunk = missing[start : start + 64]
                tensors = []
                valid_chunk = []
                for ctx in chunk:
                    img = ctx.image()
                    if img is None:
                        continue
                    valid_chunk.append(ctx)
                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    t = (
                        torch.from_numpy(rgb)
                        .to(device=self.device, dtype=torch.float32)
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        / 255.0
                    )
                    t = torch.nn.functional.interpolate(
                        t, size=(224, 224), mode="bicubic", align_corners=False, antialias=True
                    )
                    tensors.append(t)
                if not tensors:
                    continue
                batch = (torch.cat(tensors, dim=0) - self._mean) / self._std
                with torch.inference_mode():
                    if use_fp16:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            toks = self.model.forward_features(batch)[:, n_pre:, :]
                    else:
                        toks = self.model.forward_features(batch)[:, n_pre:, :]
                    toks = torch.nn.functional.normalize(toks.float(), dim=-1)
                    if use_fp16:
                        toks = toks.half()
                for idx, ctx in enumerate(valid_chunk):
                    self._route_cache[ctx.frame_index] = toks[idx]

        indexed = [(ctx, self._route_cache[ctx.frame_index]) for ctx in eligible if ctx.frame_index in self._route_cache]
        if not indexed:
            return []
        bank = torch.stack([tok for _, tok in indexed], dim=0).float()  # (M, 256, D)
        with torch.inference_mode():
            sim = torch.einsum("qd,mpd->mqp", q_center.float(), bank)
            scores = sim.max(dim=-1).values.mean(dim=-1).cpu().numpy()
        order = np.argsort(-scores)
        k_target = max(1, int(candidate_frames))
        chosen: list[Any] = []
        picked_ids: set[int] = set()
        for pos in order:
            ctx = indexed[int(pos)][0]
            if all(abs(ctx.timestamp - prev.timestamp) >= min_gap_s for prev in chosen):
                chosen.append(ctx)
                picked_ids.add(ctx.frame_index)
                if len(chosen) >= k_target:
                    break
        if len(chosen) < k_target:
            for pos in order:
                ctx = indexed[int(pos)][0]
                if ctx.frame_index not in picked_ids:
                    chosen.append(ctx)
                    picked_ids.add(ctx.frame_index)
                    if len(chosen) >= k_target:
                        break
        chosen.sort(key=lambda item: item.timestamp)
        return chosen

    def expand_track(
        self,
        source_path: str,
        query_crop: np.ndarray,
        center_fno: int,
        seed_box: BBox,
        seed_score: float,
        *,
        max_fno: int,
        ann_fps: float,
        video_fps: float,
        scale: float,
        max_steps: int = 25,
        keep_ratio: float = 0.80,
        thresh_ratio: float = 0.78,
        patience: int = 2,
    ) -> tuple[list[tuple[int, BBox]], int]:
        """Expand a winning detection bidirectionally at ``ann_fps`` with gap patience."""
        q_center, q_hsv, q_aspect, topk_k = self.encode_query(query_crop)
        track: dict[int, BBox] = {int(center_fno): seed_box}
        accessed = 0
        score_thresh = float(seed_score) * float(keep_ratio)
        cap = cv2.VideoCapture(source_path)
        try:
            for direction in (-1, 1):
                prev_box = seed_box
                misses = 0
                for step in range(1, max_steps + 1):
                    fno = int(center_fno) + direction * step
                    if fno < 0 or fno > max_fno:
                        break
                    vf = int(round(fno * (video_fps / max(1e-6, ann_fps))))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, vf)
                    ok, raw_f = cap.read()
                    if not ok:
                        break
                    accessed += 1
                    rh, rw = raw_f.shape[:2]
                    cf = (
                        cv2.resize(
                            raw_f,
                            (int(round(rw * scale)), int(round(rh * scale))),
                            interpolation=cv2.INTER_AREA,
                        )
                        if scale < 1.0
                        else raw_f
                    )
                    sc, bx = self.score_frame(
                        cf,
                        q_center,
                        q_hsv,
                        q_aspect,
                        topk_k,
                        frame_index=None,
                        thresh_ratio=thresh_ratio,
                        near_box=prev_box,
                    )
                    if bx is None or sc < score_thresh:
                        misses += 1
                        if misses > patience:
                            break
                        continue
                    misses = 0
                    # Light EMA on box size around detected center to suppress 1-frame jitter.
                    cx = 0.5 * (bx.x1 + bx.x2)
                    cy = 0.5 * (bx.y1 + bx.y2)
                    bw = 0.70 * bx.width + 0.30 * prev_box.width
                    bh = 0.70 * bx.height + 0.30 * prev_box.height
                    smoothed = BBox(cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh).clipped(
                        cf.shape[1], cf.shape[0]
                    )
                    track[fno] = smoothed
                    prev_box = smoothed
        finally:
            cap.release()
        ordered = sorted(track.items())
        if len(ordered) <= 1:
            return ordered, accessed
        # Interpolate across bridged patience gaps so tracks remain contiguous.
        contiguous: list[tuple[int, BBox]] = []
        for idx in range(len(ordered) - 1):
            fno_a, box_a = ordered[idx]
            fno_b, box_b = ordered[idx + 1]
            contiguous.append((fno_a, box_a))
            gap = fno_b - fno_a
            for step in range(1, gap):
                alpha = step / gap
                contiguous.append(
                    (
                        fno_a + step,
                        BBox(
                            box_a.x1 + alpha * (box_b.x1 - box_a.x1),
                            box_a.y1 + alpha * (box_b.y1 - box_a.y1),
                            box_a.x2 + alpha * (box_b.x2 - box_a.x2),
                            box_a.y2 + alpha * (box_b.y2 - box_a.y2),
                        ),
                    )
                )
        contiguous.append(ordered[-1])
        return contiguous, accessed
