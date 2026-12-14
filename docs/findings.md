# Target consistency in YOLOv8n explanations

[Project overview](../README.md) · [V2 frame data](v2.csv) · [Six diagnostic cases](diagnostics.csv) · [Example curves](example.csv)

## Study design

Four stock videos supplied 10, 4, 10 and 8 frames respectively. The detector selected the highest-confidence in-zone person at each sampled frame. Closely spaced observations within a clip may be correlated. I selected six cases after examining V2 to investigate particular behaviors. They cannot estimate how often those behaviors occur in new footage.

The V2 run used commit `5da5092`, Python 3.15.0, PyTorch 2.15.0 (CPU), torchvision 0.29.2, Ultralytics 8.4.208, NumPy 2.5.4, OpenCV 5.0.0.93 and psutil 7.2.2. Settings were 416 px square input, confidence 0.35, foot mode, scan stride 5, minimum gap 30 frames, 10 frames maximum per clip, four threads and batches of four. The diagnostics used commit `3b867d3`.

1. Match the selected person box to a decoded proposal by maximum intersection over union, with a minimum of 0.5 and confidence as a tie-breaker. This approximates the original detection. The prediction API does not supply its raw index.
2. Differentiate the matched person score at layers 15, 18, 21 or the layer feeding its detection head. Mark disconnected and empty maps separately. Count both as unavailable and leave their AUCs blank.
3. Rank cells of a 16 × 16 grid by mean heat. In 20 steps, delete cells with gray fill or restore them on a blurred image. Divide scores by intact confidence and integrate with the trapezoid rule. A larger insertion AUC minus deletion AUC indicates earlier recovery and faster loss under this procedure. This difference is neither a probability nor detection accuracy.
4. Compare against a Gaussian centred on the known target box and three random orders per frame (seed 0). The Gaussian has privileged location information. It is a reference rather than a guaranteed ceiling.

## Shared observations

V2 selected 23 P4 and 9 P5 predictions, with no P3 examples. On the nine P5 frames where all four configurations produced maps, mean fixed-target scores were 0.410 for layer 15, 0.462 for layer 18 and 0.450 for both layer 21 and Auto. Auto uses layer 21 on P5, so those identical results follow from the design. No universal layer ranking follows from this subset.

## Six selected replays

Each row compares the same automatic heatmap and cell order under two scoring rules. Fixed follows the original index. Dynamic uses the maximum person score among proposals centred in the original box, normalized to its own intact reference. The blur variant changes deletion only.

| Video / frame | Fixed gray | Dynamic gray | Fixed blur | Dynamic blur |
|---|---:|---:|---:|---:|
| 2 / 70 | 0.812 | 0.853 | 0.812 | 0.858 |
| 2 / 160 | Empty | Empty | Empty | Empty |
| 3 / 0 | 0.596 | 0.410 | 0.596 | 0.451 |
| 4 / 30 | 0.173 | 0.584 | 0.106 | 0.641 |
| 4 / 180 | −0.156 | −0.035 | −0.138 | −0.015 |
| 5 / 0 | 0.588 | 0.428 | 0.579 | 0.497 |

The scoring effect changes direction. On video 4 frame 30, dynamic scoring raised the gray score by 0.410. On video 3 frame 0, it lowered the score by 0.186. Switching alone cannot diagnose an explanation failure.

On video 4 frame 180, Auto trailed the three-order random mean in all four conditions. Only 4.4% of attribution mass fell in a box covering 11.8% of the image. This does not show whether the detector used background context. A controlled intervention on target and background regions would help answer that question.

## Reproducibility and open issues

The numeric exports support recalculation of the tables and the illustrative curve. The source videos, raw frames and model files are excluded. Readers cannot independently repeat the original inference from these exports alone.

- Two repeats of the frame 180 diagnostic agreed. Its layer 18 and Auto fixed score was −0.155606, compared with −0.154480 in V2. Both rows use the same map. The cause of this discrepancy remains unresolved.
- Square padding occupies part of the perturbation grid. Equal-importance cells use stable ordering. Test content-only rankings and randomized ties before interpreting plateaus.
- V1 and V2 differ in preprocessing, target matching and scoring. Only 30 frame IDs overlap. The replay isolates scoring on V2 masks, not all differences between versions.
- Historical runtime and energy estimates cannot be transferred to V2. The prototype estimates CPU energy from utilization, without hardware power measurements or repeated controlled trials.

## Methods

[Grad-CAM, Selvaraju et al.](https://arxiv.org/abs/1610.02391) and [RISE, Petsiuk et al.](https://arxiv.org/abs/1806.07421) inform the attribution and perturbation methods. The detector-specific comparisons here are exploratory.
