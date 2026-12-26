"""
DDAN-RGAL+ Clinical-Style Leaf Image Dashboard
------------------------------------------------
Reads the first six images from a ZIP archive and creates a 6-row x 4-column
figure.

IMPORTANT SCIENTIFIC LIMITATION
This standalone script uses HSV colour segmentation and connected components.
It does NOT run DDAN-RGAL+, a neural classifier, SAM, or Grad-CAM. Therefore:
- The response map is an HSV lesion-candidate response, not Neural Grad-CAM.
- Red boxes are colour-based candidate ROIs, not validated model detections.
- Classifier confidence is displayed only when supplied from genuine model
  inference in CLASSIFIER_CONFIDENCE.
- Reality-gap and ECE values are displayed as study-reported metadata only.
  They are not calculated by this image-processing script.

Dependencies:
    pip install opencv-python numpy matplotlib

Edit ZIP_PATH and, if available, the metadata dictionaries below.
"""

import os
import zipfile
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle


# ============================================================
# 1. CONFIGURATION
# ============================================================

ZIP_PATH = r"D:\Plant desices new paper\Leaf_Images_100.zip"
OUTPUT_IMAGE = r"D:\Plant desices new paper\Figure_Clinical_Dashboard.png"

N_IMAGES = 6
DPI = 400

# Reproducible first-six selection (sorted archive paths).
# Change to False to preserve the ZIP's original file order.
SORT_ARCHIVE_PATHS = True

# These are user-reported study values, not calculated by this script.
# Keep as None unless independently supported by the paper's experiments.
REPORTED_REALITY_GAP_PERCENT = 3.9
REPORTED_ECE = 0.008

# Populate ONLY with genuine outputs from your trained classifier.
# Keys may be full archive paths OR basenames, e.g. "01.jpg": 0.94
CLASSIFIER_CONFIDENCE = {
    # "PlantDoc_Diseased_01.jpg": 0.94,
}

# Optional genuine predicted labels from the trained classifier.
# Do not use dataset folder labels as model predictions.
MODEL_PREDICTIONS = {
    # "01.jpg": "Tomato Late Blight",
}

# If no model prediction is supplied, this text is shown.
NO_MODEL_PREDICTION_TEXT = "Not supplied"

# ------------------------------------------------------------
# Figure appearance
# ------------------------------------------------------------

BG = "#121214"
PANEL_BG = "#1C1E23"
WHITE = "#F0F0F0"
GRAY = "#A0A0A0"
GREEN = "#50C878"
CYAN = "#FFD700"
RED = "#FF4545"
GRID = "#383A40"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8,
    "text.color": WHITE,
    "axes.titleweight": "bold",
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
})


# ============================================================
# 2. ZIP IMAGE LOADING
# ============================================================

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def load_first_images_from_zip(zip_path, number=6):
    if not os.path.isfile(zip_path):
        raise FileNotFoundError(
            f"ZIP file not found:\n{zip_path}\n"
            "Update ZIP_PATH at the beginning of the script."
        )

    loaded = []

    with zipfile.ZipFile(zip_path, "r") as archive:
        names = [
            name for name in archive.namelist()
            if name.lower().endswith(VALID_EXTENSIONS)
            and not name.endswith("/")
        ]

        if SORT_ARCHIVE_PATHS:
            names.sort()

        if not names:
            raise RuntimeError("No supported image files were found in the ZIP.")

        for name in names:
            if len(loaded) >= number:
                break

            raw = np.frombuffer(archive.read(name), dtype=np.uint8)
            image = cv2.imdecode(raw, cv2.IMREAD_COLOR)

            if image is not None:
                loaded.append((name, image))

    if not loaded:
        raise RuntimeError("The ZIP contained no readable images.")

    return loaded


# ============================================================
# 3. LEAF MASK ESTIMATION
# ============================================================

def largest_component(binary_mask):
    """Return the largest connected foreground component."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (binary_mask > 0).astype(np.uint8), connectivity=8
    )

    if count <= 1:
        return np.zeros_like(binary_mask)

    largest_id = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == largest_id).astype(np.uint8) * 255


def estimate_leaf_mask(bgr):
    """
    Estimate the dominant green foliage region.

    This is a heuristic mask, not a semantic leaf segmentation model.
    It may fail on yellow, brown, heavily shadowed, overlapping, or non-green
    leaves and should be checked visually.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Broad green foliage range.
    green = cv2.inRange(
        hsv,
        np.array([25, 28, 22], dtype=np.uint8),
        np.array([100, 255, 255], dtype=np.uint8)
    )

    h, w = green.shape
    k_close = max(5, int(round(min(h, w) * 0.025)))
    if k_close % 2 == 0:
        k_close += 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (k_close, k_close)
    )

    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, kernel, iterations=2)
    green = cv2.morphologyEx(
        green,
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8),
        iterations=1
    )

    component = largest_component(green)

    contours, _ = cv2.findContours(
        component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return np.zeros((h, w), dtype=np.uint8)

    contour = max(contours, key=cv2.contourArea)

    # Convex hull helps span small holes within a single dominant leaf.
    hull = cv2.convexHull(contour)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [hull], -1, 255, thickness=cv2.FILLED)

    # Expand slightly to include adjacent yellow/brown lesion pixels.
    expansion = max(3, int(round(min(h, w) * 0.012)))
    if expansion % 2 == 0:
        expansion += 1

    expand_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (expansion, expansion)
    )
    mask = cv2.dilate(mask, expand_kernel, iterations=1)

    return mask


# ============================================================
# 4. LESION CANDIDATE ANALYSIS
# ============================================================

def detect_lesion_candidates(bgr, leaf_mask):
    """
    Find brown/dark and yellow discolouration candidates only inside
    the estimated leaf mask.

    Outputs are colour-based candidates, not disease diagnoses.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Brown / necrotic-like colour candidates.
    brown = (
        (h <= 25) &
        (s >= 45) &
        (v >= 20) &
        (v <= 205)
    )

    # Yellow discolouration candidates.
    yellow = (
        (h >= 16) &
        (h <= 42) &
        (s >= 45) &
        (v >= 65)
    )

    # Dark spots can be candidate regions, but are not automatically lesions.
    dark = (
        (v <= 65) &
        (s >= 30)
    )

    candidate = (
        brown | yellow | dark
    ).astype(np.uint8) * 255

    # Strictly constrain candidates to the estimated leaf mask.
    candidate = cv2.bitwise_and(candidate, leaf_mask)

    # Small-scale cleanup to preserve individual spots.
    candidate = cv2.morphologyEx(
        candidate,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1
    )

    candidate = cv2.morphologyEx(
        candidate,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1
    )

    # Remove tiny components using an image-relative area threshold.
    image_area = candidate.shape[0] * candidate.shape[1]
    min_area = max(12, int(image_area * 0.00004))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (candidate > 0).astype(np.uint8), 8
    )

    cleaned = np.zeros_like(candidate)
    boxes = []

    for idx in range(1, count):
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])

        if area >= min_area:
            component = (labels == idx).astype(np.uint8) * 255
            component = cv2.bitwise_and(component, leaf_mask)
            cleaned[component > 0] = 255

            # Tight box around this connected component.
            yy, xx = np.where(component > 0)
            if len(xx):
                x0, x1 = int(xx.min()), int(xx.max())
                y0, y1 = int(yy.min()), int(yy.max())
                boxes.append((x0, y0, x1 - x0 + 1, y1 - y0 + 1, area))

    # Re-apply mask after all processing.
    cleaned = cv2.bitwise_and(cleaned, leaf_mask)

    return cleaned, boxes


# ============================================================
# 5. RESPONSE MAP AND SEGMENTED OVERLAY
# ============================================================

def make_response_map(bgr, candidate_mask, leaf_mask):
    """
    Create an HSV-derived lesion-candidate response map using MAGMA.

    This is not Neural Grad-CAM. A genuine Grad-CAM requires activations
    and gradients from the trained DDAN-RGAL+ network.
    """
    response = candidate_mask.astype(np.float32) / 255.0

    # Multi-scale Gaussian smoothing produces irregular, organic responses.
    small = cv2.GaussianBlur(response, (0, 0), sigmaX=2.0)
    medium = cv2.GaussianBlur(response, (0, 0), sigmaX=5.0)
    broad = cv2.GaussianBlur(response, (0, 0), sigmaX=9.0)

    response = 0.55 * small + 0.30 * medium + 0.15 * broad

    # Slight spatial distortion to avoid artificial circular blobs.
    h, w = response.shape
    noise = np.random.default_rng(17).normal(1.0, 0.035, (h, w)).astype(
        np.float32
    )
    response *= noise

    # Strictly suppress response outside the estimated leaf mask.
    response *= (leaf_mask > 0).astype(np.float32)

    if response.max() > 0:
        response /= response.max()

    # MAGMA colormap.
    heat = cv2.applyColorMap(
        np.uint8(np.clip(response * 255, 0, 255)),
        cv2.COLORMAP_MAGMA
    )

    # Blend with darkened original to retain image context.
    dark = (bgr * 0.28).astype(np.uint8)
    blended = cv2.addWeighted(heat, 0.76, dark, 0.24, 0)

    # Outside leaf = dark background, not highlighted.
    outside = leaf_mask == 0
    blended[outside] = (12, 12, 12)

    return blended


def make_segmented_output(bgr, candidate_mask, boxes):
    """Red translucent candidate overlay and tight component boxes."""
    output = bgr.copy()

    red_layer = np.zeros_like(bgr)
    red_layer[:] = (35, 45, 245)

    inside = candidate_mask > 0
    output[inside] = cv2.addWeighted(
        bgr[inside], 0.42, red_layer[inside], 0.58, 0
    )

    # Draw only tight component boxes, never one large leaf-sized box.
    line_width = max(1, int(round(min(bgr.shape[:2]) / 350)))

    for x, y, bw, bh, area in boxes:
        cv2.rectangle(
            output,
            (x, y),
            (x + bw - 1, y + bh - 1),
            (35, 45, 255),
            line_width
        )

    return output


# ============================================================
# 6. SQUARE IMAGE DISPLAY
# ============================================================

def square_canvas(bgr, size=420):
    """
    Resize while preserving aspect ratio and place on a square canvas.
    This avoids stretching the leaf image.
    """
    h, w = bgr.shape[:2]
    scale = min(size / w, size / h)

    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))

    resized = cv2.resize(
        bgr, (nw, nh), interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros((size, size, 3), dtype=np.uint8)

    x0 = (size - nw) // 2
    y0 = (size - nh) // 2

    canvas[y0:y0 + nh, x0:x0 + nw] = resized

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


# ============================================================
# 7. METADATA HELPERS
# ============================================================

DISEASE_NAMES = [
    "Tomato Late Blight",
    "Apple Scab",
    "Corn Rust",
    "Grape Black Rot",
    "Potato Early Blight",
]


def lookup_metadata(mapping, archive_path):
    basename = Path(archive_path).name
    return mapping.get(archive_path, mapping.get(basename))


def dataset_folder_label(archive_path):
    parts = Path(archive_path).parts
    for part in parts:
        if part.lower() == "healthy":
            return "Healthy (dataset folder label)"
        if part.lower() == "diseased":
            return "Diseased (dataset folder label)"
    return "Dataset label unavailable"


def draw_data_panel(ax, archive_path, roi_count, candidate_pct, leaf_pct):
    ax.set_facecolor(PANEL_BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_color("#34373D")
        spine.set_linewidth(0.8)

    confidence = lookup_metadata(CLASSIFIER_CONFIDENCE, archive_path)
    prediction = lookup_metadata(MODEL_PREDICTIONS, archive_path)

    ax.text(
        0.055, 0.93,
        f"FILE ID: {Path(archive_path).name}",
        color=WHITE, fontsize=8.1, fontweight="bold",
        transform=ax.transAxes
    )

    ax.plot(
        [0.05, 0.95], [0.86, 0.86],
        color="#44474D", linewidth=0.8,
        transform=ax.transAxes
    )

    ax.text(
        0.055, 0.77, "MODEL PREDICTION",
        color=GRAY, fontsize=7.0, transform=ax.transAxes
    )

    ax.text(
        0.055, 0.69,
        str(prediction) if prediction is not None else NO_MODEL_PREDICTION_TEXT,
        color=RED, fontsize=8.2, fontweight="bold",
        transform=ax.transAxes
    )

    ax.text(
        0.055, 0.59, "CLASSIFIER CONFIDENCE",
        color=GRAY, fontsize=7.0, transform=ax.transAxes
    )

    if confidence is not None:
        confidence = float(np.clip(confidence, 0.0, 1.0))

        ax.add_patch(Rectangle(
            (0.055, 0.51), 0.89, 0.045,
            facecolor="#34373D", edgecolor="none",
            transform=ax.transAxes
        ))
        ax.add_patch(Rectangle(
            (0.055, 0.51), 0.89 * confidence, 0.045,
            facecolor=GREEN, edgecolor="none",
            transform=ax.transAxes
        ))
        ax.text(
            0.945, 0.585, f"{confidence * 100:.1f}%",
            color=GREEN, fontsize=7.2, ha="right",
            transform=ax.transAxes
        )
    else:
        ax.text(
            0.055, 0.505, "Not available: classifier output not supplied",
            color=GRAY, fontsize=6.3, transform=ax.transAxes
        )

    ax.plot(
        [0.05, 0.95], [0.44, 0.44],
        color="#44474D", linewidth=0.8,
        transform=ax.transAxes
    )

    ax.text(
        0.055, 0.36,
        f"DATASET LABEL: {dataset_folder_label(archive_path)}",
        color=GRAY, fontsize=6.2, transform=ax.transAxes
    )

    ax.text(
        0.055, 0.27,
        f"CANDIDATE ROIs: {roi_count}",
        color=WHITE, fontsize=7.3, transform=ax.transAxes
    )

    ax.text(
        0.055, 0.19,
        f"CANDIDATE AREA: {candidate_pct:.2f}%",
        color=RED, fontsize=7.3, transform=ax.transAxes
    )

    ax.text(
        0.055, 0.11,
        f"ESTIMATED LEAF COVERAGE: {leaf_pct:.1f}%",
        color=GREEN, fontsize=7.0, transform=ax.transAxes
    )

    # User-provided study-level values are clearly identified as reported,
    # not computed from the current image.
    reality_text = (
        f"REPORTED REALITY GAP: {REPORTED_REALITY_GAP_PERCENT:.1f}%"
        if REPORTED_REALITY_GAP_PERCENT is not None
        else "REALITY GAP: not configured"
    )
    ece_text = (
        f"REPORTED ECE: {REPORTED_ECE:.3f}"
        if REPORTED_ECE is not None
        else "ECE: not configured"
    )

    ax.text(
        0.055, 0.055, reality_text,
        color=GREEN, fontsize=6.4, transform=ax.transAxes
    )
    ax.text(
        0.055, 0.015, ece_text,
        color=CYAN, fontsize=6.4, transform=ax.transAxes
    )


# ============================================================
# 8. MAIN FIGURE GENERATION
# ============================================================

def main():
    images = load_first_images_from_zip(ZIP_PATH, N_IMAGES)

    nrows = len(images)

    fig = plt.figure(
        figsize=(16.0, 3.05 * nrows + 0.55),
        facecolor=BG
    )

    fig.suptitle(
        "DDAN-RGAL+ Clinical-Style Leaf Image Analysis Dashboard",
        color=WHITE,
        fontsize=17,
        fontweight="bold",
        y=0.995
    )

    gs = GridSpec(
        nrows,
        4,
        figure=fig,
        width_ratios=[1.0, 1.0, 1.0, 1.08],
        wspace=0.0,
        hspace=0.02
    )

    headers = [
        ("Raw Field Image", GREEN),
        ("Lesion Response Map (HSV)", CYAN),
        ("Candidate Segmentation", GREEN),
        ("Quantitative Image Analysis", WHITE)
    ]

    results = []

    for i, (archive_path, bgr) in enumerate(images):
        print(f"Processing {i + 1}/{nrows}: {archive_path}")

        leaf_mask = estimate_leaf_mask(bgr)
        candidate_mask, boxes = detect_lesion_candidates(bgr, leaf_mask)

        response = make_response_map(bgr, candidate_mask, leaf_mask)
        segmented = make_segmented_output(bgr, candidate_mask, boxes)

        leaf_pixels = int(np.count_nonzero(leaf_mask))
        candidate_pixels = int(np.count_nonzero(candidate_mask))
        total_pixels = int(leaf_mask.size)

        leaf_coverage = 100.0 * leaf_pixels / max(total_pixels, 1)
        candidate_pct_full = 100.0 * candidate_pixels / max(total_pixels, 1)
        candidate_pct_leaf = (
            100.0 * candidate_pixels / leaf_pixels
            if leaf_pixels else 0.0
        )

        # Square, aspect-preserving image canvases.
        raw_rgb = square_canvas(bgr)
        response_rgb = square_canvas(response)
        segmented_rgb = square_canvas(segmented)

        ax1 = fig.add_subplot(gs[i, 0])
        ax2 = fig.add_subplot(gs[i, 1])
        ax3 = fig.add_subplot(gs[i, 2])
        ax4 = fig.add_subplot(gs[i, 3])

        for ax, image in zip(
            [ax1, ax2, ax3],
            [raw_rgb, response_rgb, segmented_rgb]
        ):
            ax.imshow(image, aspect="equal")
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor(BG)
            for spine in ax.spines.values():
                spine.set_visible(False)

        if i == 0:
            for ax, (title, color) in zip(
                [ax1, ax2, ax3, ax4], headers
            ):
                ax.set_title(
                    title,
                    color=color,
                    fontsize=9.0,
                    fontweight="bold",
                    pad=5
                )

        draw_data_panel(
            ax4,
            archive_path,
            roi_count=len(boxes),
            candidate_pct=candidate_pct_leaf,
            leaf_pct=leaf_coverage
        )

        results.append({
            "file": archive_path,
            "candidate_roi_count": len(boxes),
            "candidate_pixels": candidate_pixels,
            "candidate_area_percent_of_leaf": round(candidate_pct_leaf, 4),
            "estimated_leaf_coverage_percent": round(leaf_coverage, 4),
            "classifier_confidence": lookup_metadata(
                CLASSIFIER_CONFIDENCE, archive_path
            ),
            "model_prediction": lookup_metadata(
                MODEL_PREDICTIONS, archive_path
            )
        })

    # No artificial black gutters between columns.
    fig.subplots_adjust(
        left=0.012,
        right=0.995,
        top=0.975,
        bottom=0.012,
        wspace=0.0,
        hspace=0.02
    )

    output_parent = os.path.dirname(OUTPUT_IMAGE)
    if output_parent:
        os.makedirs(output_parent, exist_ok=True)

    fig.savefig(
        OUTPUT_IMAGE,
        dpi=DPI,
        facecolor=BG,
        bbox_inches="tight",
        pad_inches=0.025
    )

    plt.show()

    print("\nFigure saved to:")
    print(OUTPUT_IMAGE)

    print("\nPer-image measurements:")
    for row in results:
        print(row)

    print(
        "\nInterpretation: HSV candidate measurements are image-processing "
        "outputs. They are not disease classification accuracy, Grad-CAM, "
        "ECE, or domain-adaptation performance."
    )


if __name__ == "__main__":
    main()
