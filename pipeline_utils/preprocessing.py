"""Frame preprocessing: rotation, cropping, contrast enhancement, tensor conversion."""

import cv2
import numpy as np
import torch


def rotate_frame(frame, center, angle_deg):
    """
    Rotate a frame around a centre point.

    Args:
        frame: (H, W) or (H, W, C) array.
        center: (y, x) rotation centre in pixels.
        angle_deg: degrees, positive = counter-clockwise.
    """
    h, w = frame.shape[:2]
    cv2_center = (float(center[1]), float(center[0]))
    matrix = cv2.getRotationMatrix2D(cv2_center, angle_deg, 1.0)
    return cv2.warpAffine(frame, matrix, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def crop_frame(frame, roi):
    """Crop to ``(y_start, y_end, x_start, x_end)``; -1 means 'to the end'."""
    y_start, y_end, x_start, x_end = roi
    y_slice = slice(y_start, y_end if y_end != -1 else None)
    x_slice = slice(x_start, x_end if x_end != -1 else None)
    return frame[y_slice, x_slice]


def scale_to_8bit_range(frame, bit_depth=None):
    """
    Scale raw sensor counts to the 0-255 range **as float32**, without quantising.

    High-speed cameras store 10-, 12- or 14-bit samples in a uint16 container.
    Optical flow models and OpenCV's CLAHE expect data on a 0-255 scale, but
    rounding to uint8 at this point would discard the extra dynamic range that
    makes an uncompressed recording worth keeping in the first place.  Returning
    float32 preserves it.

    Args:
        frame: array of raw counts.
        bit_depth: sensor bit depth.  If None, inferred from the dtype and the
            observed maximum -- correct for the common 8/10/12/14/16-bit cases,
            but pass it explicitly if the recording is unusual.
    """
    if frame.dtype == np.uint8:
        return frame.astype(np.float32)

    if bit_depth is None:
        observed_max = int(frame.max()) if frame.size else 0
        for candidate in (8, 10, 12, 14, 16):
            if observed_max < (1 << candidate):
                bit_depth = candidate
                break
        else:
            bit_depth = 16

    full_scale = float((1 << int(bit_depth)) - 1)
    scaled = frame.astype(np.float32) * (255.0 / full_scale)
    return np.clip(scaled, 0.0, 255.0)


def _clahe_float_2d(gray, clip_limit=2.0, tile_size=8, n_bins=256):
    """
    Bit-depth-independent 256-bin CLAHE operating in float32 on [0, 255].

    OpenCV's 16-bit CLAHE uses histSize=65536, so ``clipLimit=2.0`` collapses
    to 1 pixel/bin on typical Venturi ROIs (336x1280 or 200x1280, 8x8 tiles).
    Binning onto 256 levels over [0, 255] gives consistent clip behaviour
    across 8/10/12/14-bit recordings, while linear interpolation between
    adjacent bin LUT entries preserves smooth float32 precision.
    """
    arr = np.clip(np.asarray(gray, dtype=np.float32), 0.0, 255.0)
    h, w = arr.shape
    nt = max(int(tile_size), 1)
    y_edges = np.linspace(0, h, nt + 1).round().astype(int)
    x_edges = np.linspace(0, w, nt + 1).round().astype(int)

    # Build normalized CDF LUT (shape: nt, nt, n_bins) on [0, 255]
    luts = np.empty((nt, nt, n_bins), dtype=np.float32)
    q = np.clip(arr * ((n_bins - 1) / 255.0), 0.0, n_bins - 1).astype(np.int32)
    for ty in range(nt):
        y0, y1 = y_edges[ty], y_edges[ty + 1]
        for tx in range(nt):
            x0, x1 = x_edges[tx], x_edges[tx + 1]
            tile = q[y0:y1, x0:x1]
            n_px = tile.size
            if n_px == 0:
                luts[ty, tx] = np.linspace(0.0, 255.0, n_bins, dtype=np.float32)
                continue
            hist = np.bincount(tile.ravel(), minlength=n_bins).astype(np.float64)
            clip_val = max(1, int(clip_limit * n_px / n_bins))
            excess = np.maximum(hist - clip_val, 0.0).sum()
            if excess > 0.0:
                hist = np.minimum(hist, clip_val)
                avg_inc = excess / n_bins
                upper = clip_val - avg_inc
                # Redistribute clipped mass uniformly (Zuiderveld 1994)
                hist += avg_inc
                overflow = np.maximum(hist - clip_val, 0.0).sum()
                if overflow > 0.0:
                    hist = np.minimum(hist, clip_val)
                    free = hist < upper
                    n_free = int(free.sum())
                    if n_free > 0:
                        hist[free] += overflow / n_free
            cdf = np.cumsum(hist)
            total = cdf[-1] if cdf[-1] > 0.0 else 1.0
            luts[ty, tx] = (cdf * (255.0 / total)).astype(np.float32)

    # Bilinear interpolation across tile centres and linear across bins
    ys = np.clip((np.arange(h, dtype=np.float32) + 0.5) * nt / max(h, 1) - 0.5, 0.0, nt - 1)
    xs = np.clip((np.arange(w, dtype=np.float32) + 0.5) * nt / max(w, 1) - 0.5, 0.0, nt - 1)
    ty0 = np.floor(ys).astype(np.int32)
    ty1 = np.minimum(ty0 + 1, nt - 1)
    wy = (ys - ty0)[:, None]
    tx0 = np.floor(xs).astype(np.int32)
    tx1 = np.minimum(tx0 + 1, nt - 1)
    wx = (xs - tx0)[None, :]

    vf = arr * ((n_bins - 1) / 255.0)
    b0 = np.clip(np.floor(vf).astype(np.int32), 0, n_bins - 1)
    b1 = np.minimum(b0 + 1, n_bins - 1)
    bf = vf - b0

    def _lut_interp(ty, tx):
        return luts[ty, tx, b0] * (1.0 - bf) + luts[ty, tx, b1] * bf

    ty0_g = ty0[:, None]
    ty1_g = ty1[:, None]
    tx0_g = tx0[None, :]
    tx1_g = tx1[None, :]

    top = _lut_interp(ty0_g, tx0_g) * (1.0 - wx) + _lut_interp(ty0_g, tx1_g) * wx
    bot = _lut_interp(ty1_g, tx0_g) * (1.0 - wx) + _lut_interp(ty1_g, tx1_g) * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def apply_clahe(frame, clip_limit=2.0, tile_size=8, is_grayscale=False):
    """
    Contrast Limited Adaptive Histogram Equalization.

    Uses a consistent 256-bin float32 CLAHE implementation for grayscale frames
    and monochrome 3-channel frames (avoiding OpenCV's 16-bit histSize=65536
    clipLimit collapse and avoiding nonlinear LAB conversion on monochrome
    AVI containers).  Genuine color frames continue to equalize the LAB L
    channel via OpenCV.

    Note that CLAHE is computed independently per frame.  That is a non-linear,
    spatially varying intensity map, so it weakens the brightness-constancy
    assumption both the tracker and the uncertainty estimator rely on -- most
    noticeably in flows whose global brightness genuinely fluctuates.  Compare
    results with and without it before adopting it.
    """
    if is_grayscale:
        out = _clahe_float_2d(frame, clip_limit=clip_limit, tile_size=tile_size)
        if frame.dtype == np.uint8:
            return np.clip(np.rint(out), 0, 255).astype(np.uint8)
        return out

    # Monochrome 3-channel video (e.g. high-speed AVI decoded as BGR where B==G==R)
    if (frame.ndim == 3 and frame.shape[2] == 3
            and np.array_equal(frame[..., 0], frame[..., 1])
            and np.array_equal(frame[..., 1], frame[..., 2])):
        out = _clahe_float_2d(frame[..., 0], clip_limit=clip_limit, tile_size=tile_size)
        if frame.dtype == np.uint8:
            out_u8 = np.clip(np.rint(out), 0, 255).astype(np.uint8)
            return np.repeat(out_u8[..., None], 3, axis=2)
        return np.repeat(out[..., None], 3, axis=2)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    lab_clahe = cv2.merge((clahe.apply(l), a, b))
    return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)


def prepare_bgr_to_tensor(frame, is_grayscale=False):
    """
    Convert a frame on the 0-255 scale to a (3, H, W) float tensor.

    Grayscale input is replicated across three channels, which is what the
    RAFT encoders expect.
    """
    if is_grayscale:
        frame_f = frame.astype(np.float32)
        img = np.stack([frame_f] * 3, axis=-1)
        return torch.from_numpy(img).permute(2, 0, 1)

    img = frame[..., ::-1].copy()
    return torch.from_numpy(img).permute(2, 0, 1).float()
