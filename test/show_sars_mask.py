"""Visualize event binary mask + SLIC superpixels + active regions and points.

Inputs: one RGB image and one event .npz/.npy file. URLs and local paths work.
Events: separate x/y arrays, or an Nx4 array in (x,y,t,p) order.
Raw event coordinates are floor-divided by 32 by default before creating the mask.
"""
import argparse
import sys
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse, unquote
from urllib.request import urlopen

import cv2
import matplotlib
if '--show' not in sys.argv:
    matplotlib.use('Agg')  # save figures on headless servers
import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import slic, find_boundaries


def load_bytes(path_or_url):
    parsed = urlparse(path_or_url)
    if parsed.scheme in ('http', 'https'):
        with urlopen(path_or_url, timeout=30) as f:
            return f.read()
    if parsed.scheme == 'file':
        return Path(unquote(parsed.path)).read_bytes()
    return Path(path_or_url).read_bytes()


def read_rgb(path):
    data = np.frombuffer(load_bytes(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f'Could not decode RGB image: {path}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_event_xy(path, swap_xy=False):
    source = np.load(BytesIO(load_bytes(path)), allow_pickle=False)
    try:
        if isinstance(source, np.lib.npyio.NpzFile):
            keys = set(source.files)
            if {'x', 'y'} <= keys:
                x, y = source['x'], source['y']
            elif {'xs', 'ys'} <= keys:
                x, y = source['xs'], source['ys']
            else:
                key = 'events' if 'events' in keys else 'arr_0' if 'arr_0' in keys else None
                if key is None:
                    raise ValueError(f'Unsupported event keys: {sorted(keys)}; expected x/y, xs/ys or events')
                arr = source[key]
                x, y = event_array_xy(arr)
        else:
            x, y = event_array_xy(source)
        x, y = np.asarray(x).reshape(-1), np.asarray(y).reshape(-1)
        if len(x) != len(y):
            raise ValueError('x and y array lengths differ')
        return (y, x) if swap_xy else (x, y)
    finally:
        if isinstance(source, np.lib.npyio.NpzFile):
            source.close()


def event_array_xy(arr):
    if arr.dtype.names:
        keys = set(arr.dtype.names)
        if {'x', 'y'} <= keys:
            return arr['x'], arr['y']
    if arr.ndim == 2 and arr.shape[1] >= 2:
        # Default array convention: (x, y, t, p)
        return arr[:, 0], arr[:, 1]
    raise ValueError(f'Unsupported event array shape: {arr.shape}, dtype: {arr.dtype}')


def main():
    ap = argparse.ArgumentParser(description='Event binary mask + SARS-style region demonstration')
    ap.add_argument('--image', required=True, help='RGB image path or URL (I0 or I1)')
    ap.add_argument('--events', required=True, help='Events .npz/.npy path or URL')
    ap.add_argument('--outdir', default='sars_demo', help='Output folder')
    ap.add_argument('--segments', type=int, default=400, help='Approximate SLIC region count')
    ap.add_argument('--compactness', type=float, default=12.0)
    ap.add_argument('--pixel-threshold', type=int, default=1, help='Events needed to activate a pixel')
    ap.add_argument('--region-ratio', type=float, default=0.03, help='Minimum fraction of active pixels per region')
    ap.add_argument('--region-min-pixels', type=int, default=3, help='Minimum active pixels per region')
    ap.add_argument('--close-kernel', type=int, default=3, help='Morphological close kernel size (0 disables)')
    ap.add_argument('--swap-xy', action='store_true', help='Swap event x/y for datasets using row/column order')
    ap.add_argument('--coord-divisor', type=int, default=32,
                    help='Floor-divide raw event x and y by this value before rasterization (default: 32; use 1 to disable)')
    ap.add_argument('--show', action='store_true', help='Display the figure interactively')
    args = ap.parse_args()

    if args.segments < 1 or args.pixel_threshold < 1 or not (0 <= args.region_ratio <= 1) or args.coord_divisor < 1:
        ap.error('Require segments >= 1, pixel-threshold >= 1, coord-divisor >= 1, and region-ratio in [0,1]')
    rgb = read_rgb(args.image)
    h, w = rgb.shape[:2]
    ex, ey = read_event_xy(args.events, swap_xy=args.swap_xy)
    valid = np.isfinite(ex) & np.isfinite(ey)
    # IMPORTANT: events contain coordinates scaled by 32 (e.g., x_raw = x_pixel * 32).
    # Convert to image pixel coordinates BEFORE checking against image width/height.
    ex = np.floor_divide(ex[valid], args.coord_divisor).astype(np.int64)
    ey = np.floor_divide(ey[valid], args.coord_divisor).astype(np.int64)
    valid = (0 <= ex) & (ex < w) & (0 <= ey) & (ey < h)
    ex, ey = ex[valid], ey[valid]
    counts = np.bincount(ey * w + ex, minlength=h * w).reshape(h, w)

    binary = (counts >= args.pixel_threshold).astype(np.uint8)
    if args.close_kernel >= 2:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (args.close_kernel, args.close_kernel))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    labels = slic(rgb, n_segments=args.segments, compactness=args.compactness,
                  start_label=0, channel_axis=-1, convert2lab=True)
    n_regions = int(labels.max()) + 1
    sizes = np.bincount(labels.ravel(), minlength=n_regions)
    active_counts = np.bincount(labels.ravel(), weights=binary.ravel(), minlength=n_regions)
    active = (active_counts >= args.region_min_pixels) & (active_counts / np.maximum(sizes, 1) >= args.region_ratio)
    selected = active[labels]

    boundaries = find_boundaries(labels, mode='outer')
    outlined = rgb.copy()
    outlined[boundaries] = (255, 230, 0)  # yellow superpixel boundary
    highlighted = (rgb.astype(np.float32) * 0.65).astype(np.uint8)
    highlighted[selected] = (0.55 * rgb[selected] + 0.45 * np.array([20, 205, 95])).astype(np.uint8)
    highlighted[boundaries] = (255, 230, 0)

    n_points = 0
    for k in np.flatnonzero(active):
        ys, xs = np.where((labels == k) & (binary > 0))
        if not len(xs):
            continue
        weights = counts[ys, xs].astype(np.float64) + 1
        cx, cy = np.average(xs, weights=weights), np.average(ys, weights=weights)
        j = np.argmin((xs - cx) ** 2 + (ys - cy) ** 2)
        cv2.circle(highlighted, (int(xs[j]), int(ys[j])), 3, (255, 40, 40), -1)
        n_points += 1

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(outdir / '01_event_binary_mask.png'), binary * 255)
    cv2.imwrite(str(outdir / '02_active_superpixel_mask.png'), selected.astype(np.uint8) * 255)
    cv2.imwrite(str(outdir / '03_slic_boundaries.png'), cv2.cvtColor(outlined, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(outdir / '04_regions_with_points.png'), cv2.cvtColor(highlighted, cv2.COLOR_RGB2BGR))

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    panels = [
        (rgb, '1. Original RGB'),
        (np.log1p(counts), '2. Event count (log scale)'),
        (binary, '3. Binary event mask'),
        (outlined, f'4. SLIC ({n_regions} regions)'),
        (selected, f'5. Active superpixels ({int(active.sum())})'),
        (highlighted, f'6. Region representatives ({n_points})'),
    ]
    for ax, (data, title) in zip(axes.flat, panels):
        if data.ndim == 2:
            ax.imshow(data, cmap='inferno' if 'Event count' in title else 'gray', interpolation='nearest')
        else:
            ax.imshow(data)
        ax.set_title(title)
        ax.axis('off')
    plt.tight_layout()
    fig.savefig(outdir / 'overview.png', dpi=170, bbox_inches='tight')
    if args.show:
        plt.show()
    plt.close(fig)
    print(f'Image: {w}x{h} | Coordinates: x//{args.coord_divisor}, y//{args.coord_divisor} | Valid events: {len(ex)} | SLIC regions: {n_regions} | Active regions: {active.sum()} | Points: {n_points}')
    print(f'Saved results in: {outdir.resolve()}')


if __name__ == '__main__':
    main()
