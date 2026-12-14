# Replay V2 attribution failures

Run from the project root on the original CPU environment with the four local 720p clips,
yolov8n.pt and the uncompressed V2 results. Install Matplotlib if absent.
The default run replays video 4 frame 180. Use a new output folder for each run (automatic).

```powershell
py -3.15 diagnose_xai.py
py -3.15 diagnose_xai.py --all --sensitivity
```

Use --source runs/your_folder to specify another V2 results directory containing video2 through video5.
The six selected cases are 4/180, 4/30, 2/70, 2/160, 3/0 and 5/0.
These are selected examples. Do not pool them as a representative benchmark.

## Reading the output

The local PNGs contain source imagery. Keep them private. The separate metrics.zip contains
only scores.csv and curves.csv. A blank score means unavailable. Inspect the check column
before interpreting a difference. The gray run checks status and the insertion minus deletion
score against V2 within 0.0001. Score or status changes need investigation. The replay
checks input hashes, anchor index and intact confidence against the archived target.
It does not independently validate the original detector or the person's identity.

Fixed uses the same raw index throughout. Dynamic uses maximum person confidence
among predicted centres inside the original target box. Both use identical heatmaps,
cell orders and perturbed inputs. Each divides by its own intact score. Dynamic can
switch people or proposals. It reproduces the V1 scoring rule only, not the V1 pipeline.
Switch rate excludes missing candidates from the numerator. Both rates use all
interior steps of both curves as the denominator, averaged over seeds for random.
The optional blur condition changes deletion from gray to Gaussian blur while
keeping blurred insertion fixed. The charts show the gray condition only.

On video 4 frame 180, compare Auto with Random using each scoring rule and baseline.
If the ranking changes only under dynamic scoring, inspect switches and candidate losses.
If the ranking changes under blurred deletion, inspect sensitivity to the replacement pixels.
If neither changes the ranking, inspect the local maps for competing objects and background.
None of these checks by itself establishes the cause of a failure.
