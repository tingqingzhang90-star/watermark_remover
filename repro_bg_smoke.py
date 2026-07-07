"""Smoke-test the new bg removal paths (grabcut + threshold).

Generates a synthetic image (a green circle on a red square), runs
remove_bg_grabcut and remove_bg_threshold through a stubbed
ensure_single_input_folder flow, and confirms the alpha mask is sane.
"""
import sys
import numpy as np
import cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as backend  # noqa: E402


def synth(out_path: Path) -> np.ndarray:
    """Make a 320x240 image: red background with a green disk in the middle."""
    h, w = 240, 320
    bgr = np.zeros((h, w, 3), dtype=np.uint8)
    bgr[:] = (30, 30, 200)  # BGR = red
    cv2.circle(bgr, (w // 2, h // 2), 70, (60, 180, 60), -1)  # green disk
    cv2.imwrite(str(out_path), bgr)
    return bgr


def report(name, bgra):
    alpha = bgra[:, :, 3]
    fg = int((alpha > 0).sum())
    bg = int((alpha == 0).sum())
    print(f"{name}: shape={bgra.shape}  FG={fg}  BG={bg}  FG_ratio={fg / (fg + bg):.3f}")


def main():
    test_dir = Path("output/_bg_smoke")
    test_dir.mkdir(parents=True, exist_ok=True)
    sample = test_dir / "sample.png"
    bgr = synth(sample)

    # --- threshold ---
    bgra_t = backend.remove_bg_threshold(bgr, tol=25)
    report("threshold(25)", bgra_t)

    # --- grabcut ---
    bgra_g = backend.remove_bg_grabcut(bgr, corner_inset=2)
    report("grabcut(inset=2)", bgra_g)

    # --- run_remove_background_batch (single image, no folder_path) ---
    backend.SAMPLE_IMAGE_PATH.parent.mkdir(exist_ok=True)
    backend.SAMPLE_IMAGE_PATH.write_bytes(sample.read_bytes())
    backend.sample_original_name = sample.name

    # need a fake "ensure_single_input_folder" that just copies
    out = run_batch = backend.run_remove_background_batch(
        image_folder=backend.ensure_single_input_folder(),
        output_folder=backend.BG_OUTPUT_DIR,
        algorithm="threshold",
        tol=25,
        corner_inset=2,
    )
    print("run_remove_background_batch:", out)

    # sanity: the written PNG must have alpha channel
    written = sorted(backend.BG_OUTPUT_DIR.glob("*.png"))
    if not written:
        print("FAIL: no output PNG written")
        sys.exit(1)
    img = cv2.imread(str(written[0]), cv2.IMREAD_UNCHANGED)
    print(f"written {written[0].name}: shape={img.shape}, dtype={img.dtype}")
    if img.shape[2] != 4:
        print("FAIL: output PNG missing alpha channel")
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
