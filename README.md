# Factory vision · Which prediction does Grad-CAM explain?

I built a CPU-only prototype that detects people with YOLOv8n and flags entries into a user-defined zone. While testing Grad-CAM, I found that my evaluator could switch to a different prediction as I removed or restored image regions.

**On one frame, the same heatmap scored 0.17 or 0.58 depending on which prediction I followed.** Both scores use insertion AUC minus deletion AUC. They measure different behavior.

[Inspect the results](docs/findings.md) · [Check the numbers](docs/check_results.py) · [Replay diagnostics](DIAGNOSTICS.md)

| YOLOv8n detection · Video 4, frame 30 | Grad-CAM · Layer 21 |
|---|---|
| ![Selected person marked in cyan](docs/v4-f30-box.png) | ![Heatmap over the person and machinery](docs/v4-f30-cam.png) |

These examples use [Pexels stock footage](https://www.pexels.com/license/). I masked faces for display after inference. The scenes illustrate model behavior. No actual safety incident or endorsement is implied.

![Video 4 frame 30. During insertion, the original proposal stayed near zero at 30 percent restoration while the strongest in-box proposal recovered almost completely.](docs/target-switch.png)

## What changed when I fixed the target?

A detector can produce several boxes for one person. I matched the selected box to a raw prediction in the intact image and kept its index fixed across layers and perturbations. I also scored the same perturbed images using the strongest person prediction whose centre fell inside the original box.

On video 4, frame 30, the dynamic rule picked a different index at **34 of 38** intermediate steps. Changing indices can mean another box for the same person. The experiment cannot establish whether the person's identity changed.

## Where did the heatmap fall?

| Selected detection | Automatic Grad-CAM · Layer 18 |
|---|---|
| ![Video 2 frame 70 detection](docs/v2-f70-box.png) Video 2, frame 70 | ![Heat concentrated inside the box](docs/v2-f70-cam.png) **95.4%** of heatmap mass inside the box |
| ![Video 4 frame 180 detection](docs/v4-f180-box.png) Video 4, frame 180 | ![Heat concentrated outside the box](docs/v4-f180-cam.png) **4.4%** of heatmap mass inside the box |

These two selected frames show how much localization can vary even at the same layer. Overlap alone cannot tell us what caused the detection. See the [replay discrepancy on frame 180](docs/findings.md#reproducibility-and-open-issues).

## How often could each layer produce a map?

The four stock clips contributed 32 detector-selected frames. Coverage counts nonempty maps from connected layers. It says nothing about whether a person was correctly detected or whether a map is faithful.

| Grad-CAM configuration | Valid maps | Disconnected | Empty | Coverage |
|---|---:|---:|---:|---:|
| Layer 15 | 31 | 0 | 1 | 96.9% |
| Layer 18 | 30 | 0 | 2 | 93.8% |
| Layer 21 | 9 | 23 | 0 | 28.1% |
| Automatic head matching | 30 | 0 | 2 | 93.8% |

Layer 21 had the highest mean score in my [earlier evaluation](https://github.com/megzin11/Factory_Safety_Detection_System/tree/8fbf423c77d51df8dbda38d965df8aed95af3e95). That implementation allowed layer choice to change the prediction being explained. Under the revised protocol only nine frames supported all four methods, eight from one video. I no longer use the original ranking to recommend a layer.

**Scope.** This exploratory prototype has no independently annotated breach-accuracy benchmark. Grad-CAM explains a person score. A separate polygon rule determines zone entry. The project has not been validated for operational safety decisions.

## Verify the published numbers

Run this from the repository root with Python 3.10 or newer. It uses the standard library and the included numeric exports. No videos, model downloads or GPU are required.

```bash
python docs/check_results.py
```

## Run on your own footage

Use a virtual environment. The original clips and model weights are excluded. Supply a local YOLOv8n checkpoint or allow Ultralytics to retrieve it. Review the [Ultralytics project](https://github.com/ultralytics/ultralytics) for model and software terms.

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python main.py --video clip.mp4 --pick-zone
```

Replace the example polygon below with the coordinates printed by the zone picker. Foot mode checks the bottom centre of the detected box. Use unique filenames and output directories for new trials.

```bash
python main.py --video clip.mp4 --zone "420,300;780,300;780,620;420,620" --mode foot --device cpu --imgsz 416 --threads 4 --stride 2 --xai-every 5
python evaluate_xai.py --video clip.mp4 --zone "420,300;780,300;780,620;420,620" --mode foot --device cpu --imgsz 416 --threads 4 --frames 10 --min-gap 30 --batch 4 --outdir runs/trial01
python energy_report.py telemetry_v2.csv
```

The runtime draws a heatmap only on a freshly explained frame. Skipped detection frames reuse the prior zone decision. Energy estimates use system CPU utilization and assumed power, so they include background activity. See the [study notes](docs/findings.md) for the limits of these estimates and the full evaluation settings.
