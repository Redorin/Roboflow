"""
Motorcycle Helmet Detection
============================
Connects to your Roboflow Serverless Hosted API, runs inference on
one or more images, draws colour-coded bounding boxes, and saves the
annotated results.

Usage
-----
    python helmet_detection.py image.jpg
    python helmet_detection.py image.jpg --output result.jpg
    python helmet_detection.py *.jpg --output-dir results/
    python helmet_detection.py image.jpg --show          # open preview window
    python helmet_detection.py image.jpg --confidence 0.4

Requirements
------------
    pip install inference-sdk opencv-python
"""

import argparse
import os
import sys
import json
from pathlib import Path

import cv2
from inference_sdk import InferenceHTTPClient

# ── ✏️  Edit these three lines with your credentials ──────────────────────────
API_KEY     = "99duzQIXuhXGXxu6keFb"                         # your Roboflow API key
WORKSPACE   = "redorins-workspace"
WORKFLOW_ID = "motorcycle-helmet-detection-1779375570898"
# ─────────────────────────────────────────────────────────────────────────────

API_URL = "https://serverless.roboflow.com"

# Colour palette  (BGR for OpenCV)
# Keys should match whatever class labels your model returns.
# Add / rename entries to match your model's exact class names.
CLASS_COLORS = {
    "with helmet":    (50,  200,  80),   # green
    "without helmet": (30,   60, 220),   # red-ish (BGR)
    "helmet":         (50,  200,  80),
    "no helmet":      (30,   60, 220),
    # fallback for unexpected labels
    "_default":       (200, 160,  30),
}

FONT       = cv2.FONT_HERSHEY_DUPLEX
FONT_SCALE = 0.65
THICKNESS  = 2


# ── helpers ──────────────────────────────────────────────────────────────────

def get_color(label: str):
    label_lower = label.lower()
    for key, color in CLASS_COLORS.items():
        if key in label_lower:
            return color
    return CLASS_COLORS["_default"]


def extract_predictions(result) -> list[dict]:
    """
    Roboflow returns a list of dicts whose shape depends on the workflow.
    Walk the structure until we find a list that looks like predictions.
    """
    data = result[0] if isinstance(result, list) else result

    # Common keys used by different Roboflow workflow outputs
    for key in ("predictions", "output", "outputs", "results"):
        if key in data:
            value = data[key]
            if isinstance(value, list):
                return value
            if isinstance(value, dict):
                # some workflows nest under another key
                for v in value.values():
                    if isinstance(v, list):
                        return v

    # Last resort — return raw so the caller can print it
    return []


def draw_annotations(image: "cv2.Mat", predictions: list[dict]) -> "cv2.Mat":
    """Draw bounding boxes + labels on a copy of the image."""
    annotated = image.copy()
    h, w = annotated.shape[:2]

    for pred in predictions:
        label      = pred.get("class", pred.get("label", "unknown"))
        confidence = pred.get("confidence", 0)

        # Roboflow returns centre-based coords by default
        cx = pred.get("x", 0)
        cy = pred.get("y", 0)
        bw = pred.get("width", 0)
        bh = pred.get("height", 0)

        x1 = int(cx - bw / 2)
        y1 = int(cy - bh / 2)
        x2 = int(cx + bw / 2)
        y2 = int(cy + bh / 2)

        # Clamp to image bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        color = get_color(label)

        # Bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, THICKNESS)

        # Label background pill
        tag = f"{label}  {confidence * 100:.1f}%"
        (tw, th), baseline = cv2.getTextSize(tag, FONT, FONT_SCALE, 1)
        pad = 4
        tag_y1 = max(y1 - th - pad * 2, 0)
        tag_y2 = tag_y1 + th + pad * 2
        cv2.rectangle(annotated, (x1, tag_y1), (x1 + tw + pad * 2, tag_y2),
                      color, cv2.FILLED)

        # Label text (white)
        cv2.putText(annotated, tag, (x1 + pad, tag_y2 - pad - baseline // 2),
                    FONT, FONT_SCALE, (255, 255, 255), 1, cv2.LINE_AA)

    return annotated


def summarise(predictions: list[dict]) -> None:
    """Print a tidy console summary."""
    if not predictions:
        print("  ⚠  No detections returned.")
        return

    counts: dict[str, int] = {}
    for p in predictions:
        label = p.get("class", p.get("label", "unknown"))
        counts[label] = counts.get(label, 0) + 1

    print(f"\n  {'CLASS':<25} {'COUNT':>5}")
    print("  " + "-" * 32)
    for label, n in sorted(counts.items()):
        print(f"  {label:<25} {n:>5}")
    print(f"  {'TOTAL':<25} {len(predictions):>5}\n")


# ── core ─────────────────────────────────────────────────────────────────────

def process_image(
    client: InferenceHTTPClient,
    image_path: str,
    output_path: str | None,
    min_confidence: float,
    show: bool,
) -> None:
    path = Path(image_path)
    print(f"\n{'─'*60}")
    print(f"  Image : {path.name}")

    if not path.is_file():
        print(f"  ✗  File not found, skipping.")
        return

    # Run inference
    print("  ➜  Sending to Roboflow API …")
    try:
        result = client.run_workflow(
            workspace_name=WORKSPACE,
            workflow_id=WORKFLOW_ID,
            images={"image": str(path)},
            use_cache=True,
        )
    except Exception as exc:
        print(f"  ✗  API error: {exc}")
        return

    predictions = extract_predictions(result)

    # Filter by confidence
    predictions = [
        p for p in predictions
        if p.get("confidence", 1) >= min_confidence
    ]

    print(f"  ✓  Detections after confidence filter ({min_confidence:.0%}): "
          f"{len(predictions)}")
    summarise(predictions)

    # Load & annotate
    image = cv2.imread(str(path))
    if image is None:
        print("  ✗  Could not read image with OpenCV, skipping.")
        return

    annotated = draw_annotations(image, predictions)

    # Determine save path
    if output_path is None:
        stem   = path.stem
        suffix = path.suffix or ".jpg"
        output_path = str(path.parent / f"{stem}_detected{suffix}")

    cv2.imwrite(output_path, annotated)
    print(f"  💾  Saved → {output_path}")

    if show:
        cv2.imshow(f"Helmet Detection — {path.name}", annotated)
        print("  (Press any key in the image window to continue…)")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Motorcycle Helmet Detection via Roboflow Serverless API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "images",
        nargs="+",
        metavar="IMAGE",
        help="One or more image files (jpg, png, …)",
    )
    p.add_argument(
        "--output", "-o",
        metavar="FILE",
        help="Output file path (single-image mode only). "
             "Defaults to <name>_detected.<ext>",
    )
    p.add_argument(
        "--output-dir", "-d",
        metavar="DIR",
        help="Directory to save annotated images when processing multiple files.",
    )
    p.add_argument(
        "--confidence", "-c",
        type=float,
        default=0.35,
        metavar="0-1",
        help="Minimum confidence threshold (default: 0.35)",
    )
    p.add_argument(
        "--show", "-s",
        action="store_true",
        help="Open a preview window for each result (requires a display).",
    )
    p.add_argument(
        "--json",
        action="store_true",
        dest="raw_json",
        help="Also print the raw JSON API response.",
    )
    return p


def main():
    args = build_parser().parse_args()

    client = InferenceHTTPClient(api_url=API_URL, api_key=API_KEY)

    images = args.images

    # Expand simple glob patterns that the shell might not expand (Windows)
    if len(images) == 1 and "*" in images[0]:
        import glob
        images = glob.glob(images[0])
        if not images:
            sys.exit(f"  ✗  No files matched: {args.images[0]}")

    # Output directory
    out_dir = None
    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    for img_path in images:
        p = Path(img_path)

        if out_dir:
            out = str(out_dir / f"{p.stem}_detected{p.suffix or '.jpg'}")
        elif args.output and len(images) == 1:
            out = args.output
        else:
            out = None   # auto-name beside the source

        process_image(
            client      = client,
            image_path  = img_path,
            output_path = out,
            min_confidence = args.confidence,
            show        = args.show,
        )

    print(f"\n{'─'*60}")
    print(f"  Done — processed {len(images)} image(s).")
    print(f"{'─'*60}\n")


if __name__ == "__main__":
    main()