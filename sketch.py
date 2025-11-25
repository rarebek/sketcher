import cv2
import numpy as np
from pathlib import Path
import argparse


def dodge_blend(image, mask):
    """color dodge blend for pencil effect"""
    return cv2.divide(image, 255 - mask, scale=256)


def pencil_sketch(image, blur_sigma=21):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    inverted = 255 - gray
    blurred = cv2.GaussianBlur(inverted, (blur_sigma, blur_sigma), 0)
    return dodge_blend(gray, blurred)


def detailed_sketch(image, sigma_s=60, sigma_r=0.07):
    gray_sketch, _ = cv2.pencilSketch(image, sigma_s=sigma_s, sigma_r=sigma_r, shade_factor=0.02)
    return gray_sketch


def charcoal_sketch(image, blur_sigma=21, noise_intensity=0.1):
    sketch = pencil_sketch(image, blur_sigma)

    noise = np.random.normal(0, 25, sketch.shape).astype(np.float32)
    charcoal = sketch.astype(np.float32) + noise * noise_intensity
    charcoal = np.clip(charcoal, 0, 255).astype(np.uint8)

    return cv2.normalize(charcoal, None, 0, 255, cv2.NORM_MINMAX)


def edge_sketch(image, low_threshold=50, high_threshold=150):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    edges = cv2.Canny(filtered, low_threshold, high_threshold)
    return 255 - edges


def artistic_sketch(image):
    pencil = pencil_sketch(image, blur_sigma=21)
    edges = edge_sketch(image, low_threshold=30, high_threshold=100)
    combined = cv2.addWeighted(pencil, 0.7, edges, 0.3, 0)
    return cv2.normalize(combined, None, 0, 255, cv2.NORM_MINMAX)


STYLES = {
    "pencil": pencil_sketch,
    "detailed": detailed_sketch,
    "charcoal": charcoal_sketch,
    "edge": edge_sketch,
    "artistic": artistic_sketch,
}


def convert(input_path, output_path=None, style="pencil", blur_sigma=21):
    image = cv2.imread(input_path)
    if image is None:
        raise ValueError(f"could not read image: {input_path}")

    if style not in STYLES:
        raise ValueError(f"unknown style: {style}. available: {list(STYLES.keys())}")

    if style in ("pencil", "charcoal"):
        sketch = STYLES[style](image, blur_sigma)
    else:
        sketch = STYLES[style](image)

    if output_path:
        cv2.imwrite(output_path, sketch)
        print(f"saved: {output_path}")

    return sketch


def main():
    parser = argparse.ArgumentParser(description="convert image to sketch")
    parser.add_argument("input", help="input image path")
    parser.add_argument("-o", "--output", help="output path (default: input_sketch.png)")
    parser.add_argument("-s", "--style", choices=list(STYLES.keys()), default="pencil", help="sketch style")
    parser.add_argument("-b", "--blur", type=int, default=21, help="blur intensity (must be odd)")

    args = parser.parse_args()

    blur = args.blur if args.blur % 2 == 1 else args.blur + 1

    if args.output:
        output_path = args.output
    else:
        p = Path(args.input)
        output_path = str(p.parent / f"{p.stem}_sketch.png")

    convert(args.input, output_path, args.style, blur)


if __name__ == "__main__":
    main()
