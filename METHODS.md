# Reproduction and evidence limits

The project uses published meshes and deterministic numerical solvers. No learned model is involved. Test the software in a copy of the package. Results scripts rewrite the corresponding local reports. The ZIP omits mesh coordinates, CT data, and images.

## Run the checks

The basic package uses Python 3.12, NumPy, SciPy and Pillow. Install pyceres 2.6 for the baseline and Jacobian test. The original six tests and five additional tests ran on macOS arm64. The benchmark uses Ceres 2.2.0. The source comparison is [InpaintSurface.cpp at a546cf2](https://github.com/ScrollPrize/villa/blob/a546cf25691a1349053e6cca87c2fa86c13c1dac/volume-cartographer/core/src/InpaintSurface.cpp). No build of VC3D was linked or opened.

```sh
python -m pip install -r requirements.txt pyceres==2.6
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest -v test_mend test_repair
python acquire.py work
python development.py work
python evaluate.py work
python audit.py work
python overlap.py work
python sections.py work
python ct_demo.py work
```

Run without Python's optimization flag to retain assertions. Use just the single `work` argument for acquisition. It retrieves 116 inputs, 18,724,982 bytes, serially from the public archive and verifies pinned SHA-256 values. Small patch arrays and per-case measurements are written under `work`. The frozen scripts are library references. Run the replay through evaluate.py instead of their legacy entry points, which require files from a full historical cache. The source solver, original benchmark and cohort match the three original [frozen hashes](freeze.sha256). Current source hashes are [recorded separately](inputs.json). The current run uses the original mask and placement algorithm for the six additional scrolls. The 31-mesh original development benchmark is outside this replay.

The two visual checks are optional. The section viewer reads 45 native CT byte ranges totaling 737,280 bytes plus metadata and writes `work/sections.html`. Open it offline. Each row shows a real gap through three depths. Switch traces off to see underlying papyrus. The surface comparison retrieves 36 chunks totaling 72 MiB and writes `ct_examples.png`. Its columns show prior coverage, the SciPy implementation of the VC3D loss, **original adaptive Mend**, and axial intersections. Only the section viewer includes third order. These demonstrations use three selected July segments of PHerc. 1447, 8.64 µm sampling. Each was selected for compactness and a useful hole. The demos do not verify continuity across an entire repair.

## Solvers

Use a two-cell collar of known vertices. Let s be the median known axial edge length. Compute r as the ratio of the median column to row second-difference magnitudes, adding 0.01 s to both and clipping the ratio to [1/8, 8]. The original adaptive plate minimizes

```
r ||Dxx||² + 2 ||Dxy||² + (1/r) ||Dyy||²
```

Each difference operates on 3D positions. A higher observed bend in one direction lowers its penalty. The isotropic control fixes r at 1. Third order adds a penalty on changes in this curvature, using all supported finite-difference stencils and a fixed multiplier of 30.

```
30 × (r^1.5 ||Dxxx||² + 3 r^0.5 ||Dxxy||² + 3 r^-0.5 ||Dxyy||² + r^-1.5 ||Dyyy||²)
```

A development screen on 4,936 hidden vertices in PHerc. 1447 compared multipliers 0, 0.025, 0.1, 0.5, 1, 3 and 30. Mean error fell from 0.04466 to 0.04199. Other exploratory checks considered rim weights and local edge-length corrections. The multiplier and decision rule were fixed in [precheck.md](precheck.md) before evaluating the extension on the additional scrolls. Aggregate historical results on those scrolls were known. This is a repeated algorithm comparison. It is not a sealed benchmark.

The Ceres reconstruction uses the upper median spacing, a direct harmonic start, a grouped analytic Jacobian, sparse normal Cholesky, and up to 2,000 iterations. VC3D uses iterative harmonic initialization, a different block structure and automatic derivatives. The SciPy comparison uses the conventional median and 300 L-BFGS-B iterations. Nine of 264 and 18 of 132 SciPy solves hit limits. Ceres converged on all evaluated holes. The nearest baseline in the first test apart from the earlier Mend solver is the isotropic plate.

## Allocation and failure cases

Take 211 actual enclosed hole shapes of 4 to 128 vertices from 18 PHerc. 1447 meshes. Sample with seed 16122027 into intact regions of the other 11 meshes, replacing every hidden coordinate by −1 before prediction. Each mesh contributes 24 nonoverlapping rectangles including collars. The second set uses 12 new rectangles per mesh on the same surfaces. Both sets inherit any existing segmentation error. The two sets overlap at 79 hidden vertices in nine holes. Removing all 25 intersecting test boxes, including collars, leaves the third row in the README. This sensitivity check was computed after seeing the results.

| Scroll | Original Mend | Third order | Original Mend, rectangles | Third order, rectangles |
|---|---:|---:|---:|---:|
| PHerc. 9B | 0.04496 | 0.03570 | 0.05527 | 0.05298 |
| PHerc. 306B | 0.04875 | 0.06507 | 0.22038 | 0.22832 |
| PHerc. 343 | 0.07564 | 0.07523 | 0.06628 | 0.06846 |
| PHerc. 814 | 0.11535 | 0.10847 | 0.07359 | 0.05646 |
| PHerc. 841 | 0.08378 | 0.07865 | 0.15587 | 0.15055 |
| PHerc. 1667 | 0.10394 | 0.08939 | 0.12766 | 0.10761 |

The earlier screen used the vertex-weighted metric. Its tentative default did not survive a later transfer check. Third order lowered pooled error by 6.81% and 5.86%. It improved five of six and four of six scroll means. The 95th percentiles fell from 0.22585 to 0.21340 and from 0.33440 to 0.30244. Worst single errors increased from 13.06 to 14.18 and from 8.61 to 9.55 steps. Both extreme holes were refused by both methods. Equally weighting holes gives 1.15% and 3.46% lower errors. The former misses a 2% target under that different metric.

Third order approved 235 of 264 and 119 of 132 holes for review. Of approved vertices, 34 of 3,921 and 66 of 3,403 remained over a quarter step from the hidden location. The two solvers both approved 234 and 117 holes. On this matched subset third order reduced mean error by 15.51% and 11.63%. This selected subset is secondary. [Float32 gate replay](audit.json) found zero decision changes relative to the higher-precision checks. [Full metrics](results.json) and [overlap checks](overlap.json) give the breakdown. No independent human review or community adoption is claimed.


## Why the default changed

A subsequent check used 90 public segments from the [ATLAS-15k dataset](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f). Ten acquisition IDs include related parts. The locations were selected for coverage before this solver comparison. This secondary study reports [aggregate evidence](transfer.json) only. The private coordinates and per-case records are excluded, so the exact atlas samples cannot be reproduced from this archive. The earlier benchmark and PHerc. 1447 examples can be replayed with the commands above.

Use a binary mask sampled from the 264 earlier deletion outlines. For each segment, choose up to three intact, nonoverlapping regions that will fit the coarser grid, including each two-cell rim. Place the same mask at the same center within half a node on both grids. Native step is approximately two voxels. The coarser version strides by nine or ten nodes to target 172.8 µm. This changes the physical size of the covered hole. There were 266 paired omissions and 3,336 hidden vertices at each pitch. The solver hashes and regularization were fixed. Only the isotropic plate, adaptive plate and third-order extension were compared. No CT data entered the solution.

Third order increased mean error relative to adaptive by 17.21% at native spacing and 4.54% on the coarser grid. The 95th percentiles increased from 0.19761 to 0.23076 and from 0.20774 to 0.22679. Third order lost on ten of ten native and seven of ten coarser acquisition means. Among holes accepted by all three methods its error was 18.91% and 1.60% higher than adaptive. Equal weighting by hole yields increases of 14.78% and 0.16%. These failures changed the release default to adaptive.

The adaptive method improved the mean versus isotropic in 10 of 10 native and 7 of 10 coarser acquisition IDs. Its 95th percentiles were also lower. However, adaptive had 97 vertices above a quarter step on the coarser set versus 96 for isotropic. The adaptive gate accepted 243 of 266 native and 254 of 266 coarser holes for review. Of those accepted vertices, 26 of 3,017 native and 86 of 3,112 coarser remained above a quarter-step error. Always inspect repairs against the actual CT.
