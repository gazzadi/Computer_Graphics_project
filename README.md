# Image Cloning

Seamless blending of a selected region (foreground) from a source image into a target image, adapting colors and illumination to the target without visible boundary seams.

Implemented in **Python** using Mean Value Coordinates (no Poisson image editing), with NumPy/SciPy/PIL/scikit-image.

## Requirements

- Python 3
- `numpy`, `scipy`, `pillow`, `scikit-image`

Install:

```bash
pip install numpy scipy pillow scikit-image
```

> OpenCV (`cv2`) is not used.

## Usage

```bash
python src/main.py --source data/source.png --target data/target.png --mask data/mask.png --out out/result.png
```

## Project structure

```
.
├── src/          # implementation
├── data/         # test inputs (source, target, masks)
├── out/          # generated results
└── report/       # PDF report
```

## Author

- Student: <!-- full name -->
