import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import label, binary_erosion
from PIL import Image

THRESHOLD = 100


# =============================================================
# 1. Low-level morphology
# =============================================================
def _create_kernel(size, circular=True):
    """Create a circular or square kernel."""
    if size <= 0:
        raise ValueError("Kernel size must be positive")
    if not circular:
        return np.ones((size, size), dtype=np.uint8)

    x = np.linspace(-1, 1, size)
    y = np.linspace(-1, 1, size)
    xx, yy = np.meshgrid(x, y)
    return (np.sqrt(xx**2 + yy**2) <= 0.9).astype(np.uint8)


def _shrink_mask(mask, radius=3, min_square=100):
    """Apply erosion with a kernel depending on mask area."""
    kernel = _create_kernel(radius, circular=mask.sum() < min_square)
    return binary_erosion(mask, structure=kernel)


# =============================================================
# 2. Border and region utilities
# =============================================================
def _extract_borders(mask):
    """Get border regions as separate connected components."""
    border = mask - _shrink_mask(mask)
    labeled, n = label(border)
    return [(labeled == i).astype(np.uint8) for i in range(1, n + 1)]


def _filter_borders_by_size(borders, min_rel_size=0.3):
    """Keep only large-enough borders (relative to largest one)."""
    if not borders:
        return [], []
    sizes = [b.sum() for b in borders]
    max_size = max(sizes)
    filtered, discarded = [], []
    for b, s in zip(borders, sizes):
        (filtered if s >= min_rel_size * max_size else discarded).append(b)
    return filtered, discarded


def _merge_masks(masks):
    """Combine list of masks into a single array."""
    masks = [m for m in masks if m is not None]
    if not masks:
        return None
    base_shape = masks[0].shape
    if any(m.shape != base_shape for m in masks):
        raise ValueError("All masks must have same shape")
    out = np.zeros(base_shape, dtype=np.uint8)
    for m in masks:
        out |= m.astype(bool)
    return out.astype(np.uint8)


# =============================================================
# 3. Core optimization logic
# =============================================================
def _invert_incorrect_areas(mask, discarded):
    """Remove misclassified regions based on discarded borders."""
    if discarded is None:
        return mask
    inv = np.logical_not(mask).astype(np.uint8)
    shrunk = _shrink_mask(inv)
    composite = 2 * shrunk + discarded
    labeled, n = label(composite)

    has_border = np.zeros(n + 1, dtype=bool)
    for i in range(1, n + 1):
        region = labeled == i
        has_border[i] = np.any(np.logical_and(region, composite == 1))

    excess = np.zeros_like(mask)
    for i in range(1, n + 1):
        if has_border[i]:
            excess[labeled == i] = 1

    return np.logical_and(mask, np.logical_not(excess)).astype(np.uint8)


def _clean_borderless_islands(mask):
    """Remove disconnected regions without borders."""
    labeled, n = label(mask > 0)
    has_border = np.zeros(n + 1, dtype=bool)
    for i in range(1, n + 1):
        region = labeled == i
        has_border[i] = np.any(np.logical_and(region, mask == 1))

    cleaned = mask.copy()
    for i in range(1, n + 1):
        if not has_border[i]:
            cleaned[labeled == i] = 0
    return cleaned


def _reduce_false_negatives(mask, min_ratio=1e-5, max_ratio=0.3):
    """Fill medium-sized holes inside main regions."""
    labeled_obj, n_obj = label(mask)
    if n_obj == 0:
        return mask

    areas = [np.sum(labeled_obj == i) for i in range(1, n_obj + 1)]
    max_area = max(areas)
    min_size = int(max_area * min_ratio)
    max_size = int(max_area * max_ratio)

    inverted = np.logical_not(mask).astype(np.uint8)
    labeled_holes, n_holes = label(inverted)
    fill_mask = np.zeros_like(mask)

    for i in range(1, n_holes + 1):
        hole = labeled_holes == i
        if min_size <= hole.sum() <= max_size:
            fill_mask |= hole
    return (mask | fill_mask).astype(np.uint8)


# =============================================================
# 4. High-level pipeline
# =============================================================
def optimize_mask(mask, default_shape=(320, 480)):
    """Main function performing all optimization steps."""
    full_black = np.zeros(default_shape, dtype=np.uint8)
    full_white = np.ones(default_shape, dtype=np.uint8)

    if np.sum(mask) == 0:
        return full_black
    if np.all(mask == 1):
        return full_white

    borders = _extract_borders(mask)
    if len(borders) == 0:
        print("⚠️  No borders detected — returning black mask.")
        return full_black

    filtered, discarded = _filter_borders_by_size(borders)

    if len(filtered) == 0:
        return full_black
    if len(discarded) == 0:
        return mask

    f_border = _merge_masks(filtered)
    d_border = _merge_masks(discarded)

    filtered_mask = _invert_incorrect_areas(mask, d_border)
    inner = _shrink_mask(filtered_mask)
    combined = 2 * inner + f_border
    cleaned = _clean_borderless_islands(combined)
    return _reduce_false_negatives(cleaned)


# =============================================================
# 5. Visualization helpers
# =============================================================
def show_optimization(img, raw_mask, opt_mask):
    fig, axs = plt.subplots(1, 3, figsize=(12, 5))
    axs[0].imshow(img)
    axs[0].set_title("Original")
    axs[1].imshow(raw_mask, cmap="gray")
    axs[1].set_title("Raw Mask")
    axs[2].imshow(opt_mask, cmap="gray")
    axs[2].set_title("Optimized Mask")
    for ax in axs: ax.axis("off")
    plt.tight_layout()
    plt.show()


def fix_mask_values(mask):
    """Normalize mask to binary 0/1 values."""
    mask = np.array(mask).astype(np.float32)
    if np.array_equal(np.unique(mask), [1, 2]):
        #return Image.fromarray(mask - 1)
        return (mask - 1).astype(np.uint8)
    elif np.array_equal(np.unique(mask), [0, 2]):
        #return Image.fromarray(mask // 2)
        return (mask // 2).astype(np.uint8)
    else:
        #return Image.fromarray((mask > 0.5).astype(np.uint8))
        return (mask > 0.5).astype(np.uint8)