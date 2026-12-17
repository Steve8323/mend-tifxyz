# Mend · selective repair for tifxyz

A small, enclosed gap in a flattened papyrus mesh can hide CT evidence. Mend estimates the missing 3D coordinates from the rim. It leaves the original UV grid in place and lets the operator export selected repairs after checking the scan.

**Use a copy.** Physical tears, bad segmentations and genuinely missing papyrus can all look like empty vertices. Even a smooth estimate can cross a sheet. Mend cannot determine whether a gap should be closed.

## Walk through one gap

Use Python 3.12. The solver runs on CPU. Run from this directory with a fresh output directory and a scratch environment. The example retrieves one public mesh of roughly 169 KB and checks its hashes.

```sh
python -m pip install -r requirements.txt
python example.py 20250702235910 example.tifxyz
python repair.py inspect example.tifxyz review.json
```

Open `review.json`. Each record gives a one-based ID, its zero-based upper-left grid row and column, size, outcome and applicable geometric checks. Gap 5 begins at row 91 and column 131. It contains 27 missing vertices. Its two proposals differ by as much as 0.0895 local steps. Inspect the CT on either side and throughout the gap. The two methods can agree and still follow the wrong layer.

After review, this example writes just gap 5 to a **new** folder. It keeps every other hole unchanged. Multiple reviewed IDs can follow `--ids`.

```sh
python repair.py export example.tifxyz review.json selected.tifxyz --ids 5
```

For other meshes use `python repair.py inspect INPUT.tifxyz REVIEW.json` then `python repair.py export INPUT.tifxyz REVIEW.json NEW.tifxyz --ids 1 3` with your own IDs. Keep the report outside the mesh. Export recomputes the review, checks the input digest, declines rejected IDs and reads the saved mesh back. Regenerate the report if your software or data change. Preserve the original metadata separately.

### Format and safety checks

The input directory must contain only `meta.json`, `x.tif`, `y.tif` and `z.tif`. Use one float32 plane per axis, a common grid up to four million vertices, and (−1, −1, −1) for missing values. Use only metadata with type `seg`, format `tifxyz` and a positive two-element scale. The export writes the four files, preserving the UV scale and deriving a fresh UUID and bounding box. Ancillary metadata such as fit history is omitted. Inputs with auxiliary channels are refused. No existing folder is replaced.

Mend examines eight-connected interior holes up to 128 vertices and at most 32 grid positions per axis. It requires a full two-cell collar, proposed nonnegative finite coordinates, axial edge lengths from 82% to 118% of local spacing and adjacent checked triangle normals with dot product at least 0.75. It does not validate scan bounds or global self-intersection. The report gives the maximum disagreement over every proposed vertex in a hole. **Adaptive Mend is the default.** Use `--method third` at inspection only to study the experimental solver. It performed worse on additional atlas meshes. Existing review files keep their recorded solver. Create a fresh inspection file to switch methods.

## Independent transfer check

The original adaptive solver beat the isotropic control on a further 90 atlas segments across ten acquisition IDs. At native spacing, the mean normalized vertex error was 5.63% lower. On the same segments resampled near the historical grid step, the gain shrank to 2.22%. The third-order extension increased error compared with the adaptive solver in both conditions.

| Atlas exercise | Isotropic plate | Adaptive Mend | Experimental third order |
|---|---:|---:|---:|
| Native grid · median step 17.44 µm | 0.07304 | **0.06892** | 0.08079 |
| Subsampled · median step 171.60 µm | 0.07923 | **0.07747** | 0.08099 |

Both conditions hide 3,336 vertices at 266 paired placements. They share segment locations and gap outlines. At coarser spacing adaptive Mend's worst error and count over a quarter step were slightly higher than the isotropic control. The included [aggregate transfer results](transfer.json) omit the segment locations. The independent Ceres comparison below was only run on the earlier meshes.

## Earlier benchmark

| Test on 11 public meshes | Gaps | Vertices | Third order | Original Mend | Isotropic plate | Ceres comparison |
|---|---:|---:|---:|---:|---:|---:|
| Transplanted hole shapes | 264 | 4,668 | 0.07141 | 0.07663 | 0.08550 | 0.12780 |
| Rectangular deletions | 132 | 4,043 | 0.10623 | 0.11285 | 0.12777 | 0.16750 |
| Rectangles outside prior test boxes and collars | 107 | 3,044 | 0.09492 | 0.10236 | 0.12155 | 0.15532 |

The metric is mean Euclidean displacement divided by the local grid step, averaged over **all hidden vertices** including refused proposals. Ceres evaluates an independent implementation of the [VC3D objective](https://github.com/ScrollPrize/villa/blob/a546cf25691a1349053e6cca87c2fa86c13c1dac/volume-cartographer/core/src/InpaintSurface.cpp). No VC3D executable was tested.

Adaptive Mend reduced mean error by 10.38% versus the isotropic control and 40.04% versus the Ceres comparator in the first row. Third order improved the first mean by another 6.81% against original Mend. Equal weighting by hole reduces that additional gain to 1.15%. PHerc. 306B got worse. The largest error rose to 14.18 steps on a rejected hole. The tests hide known positions in existing meshes. Their results do not establish physical truth in natural gaps or recovery of text.

The [methods and checks](METHODS.md) include per-scroll results, overlaps, and reproduction commands. The [three natural export records](examples.json) show selective writeback on PHerc. 1447. [Source and license notes](ATTRIBUTION.md) apply. Original software is available under the [MIT license](LICENSE).
