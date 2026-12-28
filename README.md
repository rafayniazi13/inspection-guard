# inspection-guard

Visual inspection with release tests, human review, drift alarms and rollback. Work in progress.

## Baseline (VisA pcb1)

PatchCore, ResNet-18, 256x256 input, 1% coreset, seed 42. The threshold was set on 180 normal training images held out from the memory bank.

| Measure | Result |
|---|---|
| Missed defects | 26 / 100 |
| False rejects | 9 / 100 (target about 5%) |
| Image AUROC | 0.916 |
| Median model time, RTX 2050 | 16.9 ms (excludes image loading) |

Run: `python scripts/baseline.py`

Data: [VisA](https://github.com/amazon-science/spot-diff), CC BY 4.0.