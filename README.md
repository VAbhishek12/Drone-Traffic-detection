![Drone Road Watch](assets/banner.svg)

# Drone-Based Road Asset & Vehicle Detection System


An end-to-end pipeline for aerial/drone-based highway monitoring: detect vehicles on Indian roads from UAV footage across two datasets and three YOLO generations, then connect the results to a real-world use case — automated visual assessment of 40+ road-asset features (potholes, bridges, encroachments, crash barriers, etc.) for highway authorities like NHAI. Consolidates what were originally five separate experiment folders into one project, matching the narrative in [docs/Exploring the Drone Data Set for Detection and Tracking.pptx](docs/) (54 slides).

## Project narrative

1. **Framework** — PyTorch (tensor computation + autograd + `torch.nn`)
2. **Object detection background** — one-stage (YOLO, SSD, RetinaNet) vs. two-stage (R-CNN family) detectors, and when to optimize for precision (mAP) vs. recall (mAR)
3. **YOLO architecture comparison** — YOLOv8 (2023, anchor-free, C2f backbone) → YOLO11 (2024, adds C2PSA attention, multi-task) → YOLO26 (2025, NMS-free, edge-optimized, still experimental)
4. **Two datasets, two annotation styles** — JATAYU (horizontal bounding boxes, 10 classes) and DRASHTI-HaOBB (oriented bounding boxes + heading angle + flight-height telemetry, 14 classes) — see Datasets below
5. **Training & benchmarking** — all three YOLO generations trained on both datasets (6 model runs total), from smoke tests to full HPC sweeps
6. **Deployment** — `.pt` → TFLite (int8) → Android APK pipeline, plus a live web demo
7. **Target application** — a 40+ feature road-asset inspection checklist, broken down by which features are detectable, segmentable, or not feasible with current computer vision (see below)

Object tracking (SORT/DeepSORT/ByteTrack/BoT-SORT) was covered in an earlier version of this work and the code still lives in `tracking/`, but is no longer part of the current presentation's core narrative — treat it as supplementary.

## Structure

```
docs/               Presentation deck (54 slides, .pptx) — read this first
data/                Placeholder — dataset download links below (not committed)
training/
  jatayu_benchmark/         YOLOv8n/YOLO11s/YOLO26s on JATAYU (HBB, 10-class) — local + HPC cluster runs
  drashti_obb_benchmark/    YOLOv8s/11s/26s-obb on DRASHTI-HaOBB (OBB, 14-class) from scratch, + BYOL pretraining script
  traffic_benchmark/        Separate scratch-vs-pretrained sweep across YOLOv8/11/26 on a 10-class mixed-traffic set
tracking/            COCO8 smoke tests + model.track() multi-object tracking demo (supplementary)
webapp/              Drone Vision Analyser — the deployment-facing demo (Gradio/Streamlit, multi-model + VLM + reporting)
```

## Datasets

| Dataset | Classes | Images | Annotated objects | Altitude | Location | Download |
|---|---|---|---|---|---|---|
| **JATAYU** | 10 (vehicle) | ~30,000 | 215,000 | 20–120 m | India (rural + urban) — Noida, Kolkata, Roorkee, Dehradun, Chandigarh, Hyderabad | https://github.com/Abhijnan-Maji/JATAYUv1.0-vehicle-detection-UAV-Dataset |
| **DRASHTI-HaOBB** | 14 (vehicle) | 27,577 (4K, 3840×2160) | 1,308,989 | 45–127 m | Ahmedabad, Gujarat, India | https://zenodo.org/records/18278989 (DOI: 10.5281/zenodo.18278989) |

**JATAYU vs. DRASHTI-HaOBB:**

| Feature | JATAYU (foundation) | DRASHTI-HaOBB (next generation) |
|---|---|---|
| Annotation style | HBB (horizontal bounding box) | HaOBB (heading-angle oriented bounding box) + flight-height telemetry |
| Primary use case | Vehicle detection, traffic counting, basic tracking | Safety analytics, stopping-distance estimation, collision-risk prediction |
| Viewpoint | Nadir (top-down) urban traffic | Nadir + off-nadir (complex environments) |
| Bounding box type | Axis-aligned | Rotated (more accurate for UAV imagery) |
| Small-object handling | Limited | Improved |

**Where these sit among public drone/aerial datasets** (from the deck's literature review — for context, not used in this repo):

| Dataset | Scale | Classes | Altitude | Source |
|---|---|---|---|---|
| VisDrone | 288 videos + 10,209 images | 10 | 10–100 m | https://github.com/VisDrone/VisDrone-Dataset |
| UAVDT | ~80,000 frames | 3 | 10–80 m | https://zenodo.org/records/14575517 |
| DOTA | 2,806–11,268 images | 15 | Satellite + UAV | http://captain-whu.github.io/DOTA |
| DroneVehicle | 56,878 images | 5 | 20–100 m | https://github.com/VisDrone/Awesome-VisDrone |
| **DRASHTI-HaOBB** | 27,577 images | 14 | 45–127 m | https://zenodo.org/records/18278989 |
| **JATAYU** | ~30,000 images | 10 | 20–120 m | https://github.com/Abhijnan-Maji/JATAYUv1.0-vehicle-detection-UAV-Dataset |

Place downloaded datasets under `data/<dataset_name>/` locally, then point each track's `data.yaml`/`Data.yaml` at that path — `data/` is gitignored so nothing gets committed.

## Results

Hardware for all runs: NVIDIA RTX 1080 Ti (11GB), Python 3.10.10, torch 2.6.0+cu124.

### On JATAYU (HBB, 10 classes)

| Model | imgsz | Epochs | Best mAP50 | Exported |
|---|---|---|---|---|
| YOLOv8n | 1024 | 150 | **0.4533** | TFLite + APK |
| YOLO11s | 800 | 150 | **0.517** | TFLite + APK |
| YOLO26s | 800 | 200 | **0.65** | TFLite |

Per-class mAP50 comparison (validation set):

| Class | YOLOv8n | YOLO11s | YOLO26s |
|---|---|---|---|
| Tractor-trolley | 0.967 | 0.968 | 0.987 |
| Truck | 0.832 | 0.847 | 0.938 |
| Cycle-rickshaw | 0.692 | 0.747 | 0.932 |
| Bus | 0.551 | 0.544 | 0.617 |
| Car | 0.452 | 0.644 | 0.638 |
| Auto-rickshaw | 0.442 | 0.450 | 0.553 |
| E-rickshaw | 0.345 | 0.339 | 0.501 |
| Bicycle | 0.296 | 0.305 | 0.656 |
| Motorcycle | 0.242 | 0.293 | 0.275 |
| Pedestrian | 0.023 | 0.029 | 0.062 |

**Pattern across all three models:** large, structurally distinct classes (tractor-trolley, truck) are consistently easiest; small/thin/frequently-occluded classes (pedestrian, motorcycle) are consistently hardest — expected for aerial imagery where pedestrians are only a few pixels wide. YOLO26s is the clear winner overall but note it trained for 200 epochs vs. 150 for the others, and imgsz 800 vs. 1024 for YOLOv8n — not a fully controlled comparison. Full per-class train/val/test breakdowns are in `training/jatayu_benchmark/results/`.

Literature baseline for context: YOLOv8s trained 360 epochs on JATAYU reaches mAP@50 = 0.75, mAP@50:95 = 42.40% (Maji et al. 2024) — the own runs above used fewer epochs and smaller/nano variants, so the literature number isn't directly comparable but sets an upper bound for what this dataset supports.

### On DRASHTI-HaOBB (OBB, 14 classes)

| Model | imgsz | Epochs | Best mAP50 | Notes |
|---|---|---|---|---|
| YOLOv8s-obb | 1024 | 150 | **0.99122** | Full run |
| YOLO11s-obb | 1024 | 150 | **0.9909** | Full run |
| YOLO26s-obb | 1024 | 150 | **0.99108** | Stopped at epoch 80/150 — GPU limit exceeded |

**On the near-0.99 mAP50 (previously flagged as suspicious):** the DRASHTI-HaOBB dataset's own paper (Bhavsar et al., IEEE Data Descriptions 2026) reports comparably saturated baselines on this same dataset — YOLOv11n-obb through YOLOv11x-obb range from mAP@50:95 = 0.85 to 0.97, with Rotated FCOS at 0.92 and S2ANET at 0.90. That's independent, literature-reported evidence that this dataset genuinely saturates very high accuracy for OBB detectors (likely due to the 4K image resolution and visually distinct vehicle classes), not necessarily a train/val leakage artifact in these specific runs. Still worth a spot-check of the split methodology before quoting externally, but it's no longer an outlier vs. the field.

Per-class results are consistently high (mAP50-95 ≈ 0.98–0.99) except **MotorCycle**, which is the clear hard class across all three models (mAP50-95 ≈ 0.70) — consistent with the JATAYU results above, where small two-wheelers are also the hardest category. Full per-class train/val/test breakdowns are in `training/drashti_obb_benchmark/results/`.

## Target application: road-asset inspection

The 40+ feature checklist groups into four categories, each broken down by what's actually feasible with current CV methods:

**1. Under Construction**
- *Detection:* toll plazas, ROB/RUB, bridges, flyovers, culverts, VUPs, encroachments
- *Segmentation:* earthworks extent, lane marking, inner/outer edge marking, kerb painting
- *Hybrid (detection + segmentation):* median crash barriers, outer edge crash barriers (for continuity), missing road markings (+ spatial gap logic), encroachment area measurement
- *Not feasible with vision alone:* wearing course / base course (material/layer — needs GPR or core testing), "not started" status (no visual signature)

**2. Operations & Maintenance**
- *Detection:* potholes, cracks, raveling, authorized/unauthorized median openings, intersections/crossroads, encroachments
- *Segmentation:* edge drops, rain cuts in embankments, missing road markings (lane, edge, median barrier, kerb)

**3. Road Safety**
- *Detection:* VUPs, crossroads, entry/exit roads, bridges, bridge separators, culverts, ROB/RUB, crash barriers, unauthorized median openings
- *Segmentation:* missing road markings (all types), drainage channels, crash-barrier continuity

**4. Plantation Suite**
- *Segmentation:* plantation count (avenue LHS/RHS, median trees), green-strip continuity

This is the real-world target the vehicle-detection work above is a foundation for — actual detection models for these specific asset classes (not vehicles) are being developed separately in [Open_Vocabulary_VLM_Grounding](../Open_Vocabulary_VLM_Grounding/) (OWLv2/Grounding DINO fine-tuned on exactly the highway-asset classes above, for NHAI).

## Deployment pipeline

`best.pt` → TFLite export (`int8=True`) → Android integration (TFLite Interpreter + CameraX) → APK. Export status varies by model — see the Results tables above (YOLOv8n and YOLO11s both got full TFLite+APK exports on JATAYU; YOLO26s TFLite only so far). The `webapp/` folder is the interim deployment target — a Gradio/Streamlit app running the models live over uploaded drone video, with VLM-based scene querying and PDF/CSV reporting.

### Webapp VLM/LLM backends (Ollama)

| Model | Base | Params | Type |
|---|---|---|---|
| llama3.2-vision:latest | Llama 3.2 Vision | 11B | VLM |
| gemma4:latest | Gemma 4 | 27B | LLM/VLM |
| gemma4:4b | Gemma 4 | 4B | Small LLM |
| gemma3:latest | Gemma 3 | 12B | Multimodal |
| mistral:latest | Mistral | 7B | LLM |
| llama3.2:latest | Llama 3.2 | 3B | LLM |

See `webapp/README.md` for which stack to run and setup instructions.

## Setup

```bash
pip install -r requirements.txt
```

Each training script expects a `data.yaml`/`Data.yaml` pointing at your local copy of the dataset (see Datasets table above) — edit the `path:` field after downloading. The `webapp/` demo needs `GEMINI_API_KEY` set as an environment variable if you want the Gemini VLM backend (the CLIP backend runs fully offline as a fallback).

## What still needs work

- **DRASHTI-HaOBB train/val split**: spot-check for leakage even though the near-0.99 mAP50 is now corroborated by the dataset's own published baselines (see Results above).
- **traffic_benchmark**: uses a third, separate 10-class dataset — not JATAYU or DRASHTI-HaOBB — and its `runs/`/`detect/` output trees in the original source were byte-identical duplicates (1.9GB); already excluded here, can be cleaned up at the source.
- **YOLO26s-obb on DRASHTI-HaOBB** stopped at epoch 80/150 due to a GPU limit — rerun to completion if the extra 70 epochs matter for a fair 3-way comparison.
- Deployment stage (`.pt` → TFLite → APK) is documented and partially exported (see Results) but the Android integration code itself isn't in this repo yet.
- The presentation deck (`docs/`) still has the original institutional title-slide branding — not scrubbed here since it's a document, not code; replace or remove it if you want the docs folder fully clean too.
- `docs/` is ~74MB (the pptx) — fine under GitHub's 100MB file limit, but a large single file will slow down cloning; consider Git LFS if the repo grows further.

## References

Maji, Abhijnan, Kummara Preetham, and Indrajit Ghosh. *"JATAYU: A Large-Scale Indian UAV Dataset for Vehicle Detection and Tracking."* IEEE CONECCT 2024. https://doi.org/10.1109/conecct62155.2024.10677099

Bhavsar, Yagnik M., Mazad S. Zaveri, Mehul S. Raval, Krishna R. Patel, and Shaheriar B. Zaveri. *"Descriptor: Drone Nadir-view Annotated Images of Vehicles Detection Dataset for India with Heading-angle Oriented Bounding Box (DRASHTI-HaOBB)."* IEEE Data Descriptions (2026).

Khanam, Rahima, and Muhammad Hussain. *"YOLOv11: An Overview of the Key Architectural Enhancements."* arXiv:2410.17725 (2024).

Sapkota, Ranjan, et al. *"YOLO26: Key Architectural Enhancements and Performance Benchmarking for Real-Time Object Detection."* arXiv:2509.25164 (2025).

Full citation list (12 references) in `docs/`.
