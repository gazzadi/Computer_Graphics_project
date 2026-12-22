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

Optional flags: `--src-offset row,col` / `--tgt-offset row,col` (patch placement, default = mask bbox), `--feather` (edge feather width in px, default 4; `<= 0` disables), `--linear` (blend in linear light).

## Tests

Generate the synthetic test cases and run the correctness suite:

```bash
python tools/make_testdata.py      # writes data/testcases/<name>/{source,target,mask}.png
python tools/run_tests.py          # invariants + previews under out/tests/
```

`make_testdata.py` accepts `--only name1,name2` to (re)generate selected cases.
`run_tests.py` auto-scans every `data/testcases/*/` folder containing
`source.png`/`target.png`/`mask.png`; flags: `--json-only` (skip PNG previews),
`--no-bench` (skip the n x m timing matrix written to `out/tests/bench.json`).
Cases marked `perf` in `manifest.json` are measured, not pass/fail.

## Project structure

```
.
â”œâ”€â”€ src/          # implementation
â”œâ”€â”€ data/         # test inputs (source, target, masks)
â”œâ”€â”€ out/          # generated results
â””â”€â”€ report/       # PDF report
```

## Author

- Student: <!-- full name -->
