# Dataset

- We have used kaggle.com indian-vehicle-datasets dataset. Link: https://www.kaggle.com/datasets/saisirishan/indian-vehicle-datasets.
This dataset contains vehicle images in different conditions.
- The dataset contains 3 directories with `1697` PNG/JPG images and xml annotation (plate-text, xmin, ymin, xmax, ymax).
    - `data/google_images` [`440` google-images]
    - `data/State-wise_OLX` [36 state folders `KA`, `WB` etc. total `603` images]
    - `data/video_images` [sequence of frames form 13 videos, total `654` images]
- `115` images with 2-line number plates. We used `aspect-ratio >= 2` to decide 2-lines, but there are better ways to decide multi-line number plates.
- No `night-vision` data
- No challanging cases e.g. motion blur, dirt, damage etc.

---
# Model and Architecture

## YOLO26n
- We have choosen `YOLO26n` with `2.4M` parameter for plate detection [\[arxiv.org/abs/2606.03748\]](https://arxiv.org/abs/2606.03748)
- Distributed Focal Loss  was replaced by simple box regression loss with L1, thus reducing parameter count and FLOPS
- NMS-free end-to-end eliminates further CPU NMS bottlenecks
- `YOLO26n`, performs `5.4B FLOPS`, is suitable for multi-stream inference on NVIDIA orin nx (capable of `5.3 FP32 TFLOPS`)
<img src="doc/yolo26_bm.png" alt="Alt text" width="600"><br/>
<img src="doc/coco-metric.png" alt="Alt text" width="600"><br/>

References: [\[YOLO26 Paper\]](https://arxiv.org/abs/2606.03748),
[\[Orin NX Data Sheet\]](https://developer.download.nvidia.com/assets/embedded/secure/jetson/orin_nx/docs/Jetson-Orin-NX-Series-Modules-Datasheet_DS-10712-001_v1.7.pdf?t=eyJscyI6ImdzZW8iLCJsc2QiOiJodHRwczovL3d3dy5nb29nbGUuY29tLyJ9&__token__=exp=1796537672~hmac=559ea120cc65d6f75e2751da4b115e83d2437c3cdc371ab584885e791872fdaa)






## OCR Model
- For license plate text extraction we used `EasyOCR` library, for better model sepection further investagation is recommended.

### Challanges
1. **1-line vs 2-line plate**
1. **Indian number plates**
    - A brief research reveals in Indian market, we can see the following number plate formats.
    - We found `74 unique` formats in `5 categories`:
        1. `Bharat`: 2 digits + `BH` + 4 digits + 1-2 letters.
        1. `Vintage`: 2 letters + `VA` + 1-2 letters + 1-4 digits.
        1. `Diplomatic`: 1-3 digits + `CD|CC|UN` + 1-4 digits.
        1. `Defence`: `up-arrow` [&uarr;] + 2 digits + letter + 5-6 digits + letter.
        1. `State/UT`: 2 letters + 1-2 digits + 1-3 letters + 1-4 digits. e.g. `KA`, `WB`.
1. **OCR miss-read**
    - OCR is prone to missunderstood the following letters:
        1. `O` <-> `0`
        1. `Q` <-> `0`
        1. `D` <-> `0`
        1. `I` <-> `1`
        1. `L` <-> `1`
        1. `Z` <-> `2`
        1. `S` <-> `5`
        1. `B` <-> `8`
1. **Additoonal OCR challanges for failure modes**
    - Dirt
    - Motion blur
    - Night conditions
    - Plate damage
    - Object occulution

For first <u>three key-challange</u> in mind we designed a special `score-based` **Indian number plate normilazation** algorithm:

**Workflow:**
```
OCR Text
    ↓
Clean & Standardize (multiline vs single line)
    ↓
+--------------------------------------------+
|            NormalizePlateFormat            |    
+--------------------------------------------+    
|    Generate Candidate Formats              |
|        ↓                                   |
|    Try Fitting OCR Text Into Each Format   |
|        ↓                                   |
|    Repair Common OCR Confusions            |
|        ↓                                   |
|    Compute Match Cost                      |
|        ↓                                   |
|    Select Lowest-Cost Valid Match          |
+--------------------------------------------+
    ↓
Normalized License Plate
    ↓
(Fallback: Raw Alphanumeric Text)
```

**Pseudo Code: NormalizePlateFormat**
```python
FUNCTION NormalizePlateFormat(ocr_text):

    # Step 1: Clean OCR output
    plate_text = ConvertToUpperCase()
    plate_text = RemoveSpacesSymbolsAndSeparators()

    # Step 2: Load all known Indian vehicle plate formats
    templates = [
        Bharat Series,
        State/UT Registration,
        Defence Vehicles,
        Diplomatic Vehicles,
        Vintage Vehicles
    ]

    best_match = NULL
    lowest_cost = INFINITY

    # Step 3: Compare OCR text against applicable formats
    FOR each template having same character length:

        attempt = MatchTextToTemplate(plate_text, template)

        IF match is impossible:
            CONTINUE

        # Count OCR corrections required
        correction_cost = NumberOfCharacterRepairs(attempt)

        # Add template-specific preference score
        total_cost = correction_cost + TemplatePrior(template)

        IF total_cost is better than current best:
            best_match = attempt
            lowest_cost = total_cost

    # Step 4: Return best valid plate
    IF best_match exists:
        RETURN best_match.normalized_text

    # Step 5: Fallback
    RETURN cleaned_alphanumeric_text
```

**Pseudo Code: 1-Line vs 2-Line**
```python
FUNCTION MergeMultiLinePlate(ocr_detections):

    # Step 1: Extract text, confidence and geometry information
    FOR each OCR detection:
        Compute center X position
        Compute center Y position
        Compute text box height
        Store:
            - text
            - confidence score
            - center position
            - height

    IF no detections exist:
        RETURN empty plate

    # Step 2: Remove small non-plate markings
    Find tallest detected text box

    Remove detections whose height is significantly
    smaller than the tallest box
    (e.g. country marks like "IND", logos, symbols)

    # Step 3: Separate detections into text lines
    Sort detections from top to bottom

    Create first line

    FOR each remaining detection:

        Compare its vertical position with
        the current line's average position

        IF vertically close enough:
            Add to current line
        ELSE:
            Start a new line

    # Step 4: Reconstruct plate text
    FOR each line:

        Sort detections from left to right

        Append text segments in reading order

        Replicate OCR confidence score
        for each character contributed

    # Step 5: Build final plate string
    merged_text = ConcatenateAllSegments()

    # Step 6: Apply license-plate normalization
    normalized_text = NormalizePlateFormat(merged_text)

    RETURN normalized_text, per_character_scores
```

## Choosing Metrics

### Choosing detection performce metrics
| Business Question | Primary Metric(s) |
|----------|----------|
| Are vehicles being missed? | Recall, Missed Detections |
| Are false plates being detected? | Precision |
| Are plate crops accurate enough for OCR? | mAP50-95 |
| Which detector version should be deployed? | Fitness, mAP50-95 |
| Will revenue or enforcement events be lost? | Recall |

### Choosing OCR metrics
| Business Question | Primary Metric(s) |
|----------|----------|
| Can tolls be charged automatically? | Exact Match Accuracy (`exact_match_accuracy`) |
| Can fines be issued automatically? | Exact Match Accuracy (`exact_match_accuracy`) |
| How many characters are being misread? | Character Accuracy, CER (`character_error_rate`) |
| How often does OCR fail completely? | No Reads (`no_reads`) |
| Which plate format needs improvement? | Per Layout Metrics (`per_layout_metrics.*`)  |

### Choosing system performance metrics
| Business Question Answered | Metric(s)   |
|-----------|-----------|
| How many camera streams can a single GPU support? | Throughput FPS  `throughput_fps` |  |
| Can the system meet customer SLA and real-time performance requirements for 95% of frames? | P95 Latency  `frame_latency_ms.p95`  |
| Are there rare latency spikes that could cause missed detections, tracking failures, or operational issues? | P99 Latency  `frame_latency_ms.p99` |
| Is overall end-to-end system responsiveness acceptable for production deployment? | Mean Frame Latency  `frame_latency_ms.mean` | 
| What is the typical user experience during normal system operation? | Median Latency (P50)  `frame_latency_ms.p50` |

Refer [`CLEAR_METRICS.md >`](CLEAR_METRICS.md) for further details.

# Design

- This flow chart encapsulate the overall process.
- Following items is always in the center of the development process:
    - Runtime Error/Failure handeling and restoration
    - Good Logging
    - Materialize the end-to-end first before grow iteratively.
    - Reproducibility (`DVC` data-version/config versioning).
    - Config based training handling.
    - UI based Live Tracking (`mlflow`).
    - UI based analysis (`voxel51`).
    - Optimizations
    - Properly saving the artifacts, models, checkpoints, evaluations-reports.
    - Designed metrics for 3 aspects
        1. Detection performance
        1. OCR performance
        1. Runtime inference perfoemance
- Dedicated scripts for all core activities (data-prep, training, tuning, prediction, evaluation etc.)
- We connected all core activities with a single unique `mlflow/experiment/run-id`, which is crutial for peaceful and focused analysis.
- We connected `voxel51` with data, ground-truth and predictions (both license detection and license text).  

| | | | |
| --- | --- | --- | --- |
| mlflow | <img src="doc\mlflow\mlflow-metrics.png" alt="Alt text" width="450"> | tracking | <img src="doc\mlflow\mlflow-metric-tracking.png" alt="Alt text" width="400">|
| train-batch0 | <img src="doc\training\train_batch0.jpg" alt="Alt text" width="400"> | Voxel 51 | <img src="doc\v51\voxel51-eval.png" alt="Alt text" width="450"> |
| validation-GT | <img src="doc\training\val_batch1_labels.jpg" alt="Alt text" width="400"> | validation-pred | <img src="doc\training\val_batch1_pred.jpg" alt="Alt text" width="450">|
| |<img src="doc/training/BoxF1_curve.png" alt="Alt text" width="450"> | |<img src="doc/training/BoxP_curve.png" alt="Alt text" width="450"> |

## Operational Flow

```mermaid
flowchart TD

    A["1. Indian Vehicle Dataset"]

    B["2. Data Analysis & Split Manifest<br/>preparation"]

    B1["3.1 DVC data version:<br/>Manifest dataset"]

    C["3. YOLO data export,<br/>Voxel51 Dataset Create<br/>from Manifest dataset"]

    D["4. Training on<br/>Manifest Dataset"]

    E["4.1 YOLO Model Training"]

    F["4.2 MLflow Experiment Tracking"]

    G{"Training Complete?"}

    H["4.3 Resume Training"]

    I["5. Best Model Selection"]

    J["6. TensorRT Engine Optimization"]

    K["7. Detection & OCR Prediction<br/>on TensorRT engine"]

    L["8. Performance Evaluation<br/>and save prediction on Voxel51"]

    M["9. Voxel51 Human Review"]

    N["10. Model Selection & Deployment"]

    A --> B
    B --> B1
    B --> C
    B --> D

    C --> D

    D -->|configs/train_config.yaml| E

    E --> F
    F --> G

    G -- No --> H
    H -->|configs/train_config.yaml| E

    G -- Yes --> I

    I --> J

    J --> K

    K --> L

    L --> M

    M --> N

    M -. Review Feedback .-> D
    N -. Continuous Improvement .-> D

    %% Colors

    classDef white fill:#FFFFFF,stroke:#000000,stroke-width:2px,color:#000000;
    classDef lightgray fill:#888,stroke:#000000,stroke-width:2px,color:#000000;
    classDef yellow fill:#FFF59D,stroke:#000000,stroke-width:2px,color:#000000;
    classDef green fill:#A5D6A7,stroke:#000000,stroke-width:2px,color:#000000;
    classDef blue fill:#90CAF9,stroke:#000000,stroke-width:2px,color:#000000;

    %% Assign colors

    class A,B, white;
    class B1 lightgray;
    class D,E,F,H yellow;
    class I,J green;
    class C,F,L,M blue;
```
 

# Code Quality and AI
- **Agent Skills:** We have used free tire of Github Copilot, Gemini and Claud. When Copilot acted as primary contributor, we used Gemini and Claud to deep dive, fix-bug and improve business logic.
- **PEP8:** We have `ruff` pre-commit hook to enforce code quality
- **Docstring:** Handwritten code are well documented
- **Coding standard:** Dedicated `CLI` scripts for all core activities (data-prep, training, tuning, prediction, evaluation etc.) resides in `./scripts` which executes actual business logic resides in `./src/anpr` module.  As of now we may experience repetation of certain code blocks. Refer [`README.md >`](README.md) for further details.
- **Test cases:** A total of `61 test` cases are available though, we could never be able to focus on `code-coverage` and `profiling`.
- **Code:** https://github.com/Redcof/ANPR-India

# License Cost
- **YOLO License:** YOLO project under AGPL-3.0 requires **Ultralytics Enterprise License** with custom pricing based on company size and use case.
- **EasyOCR License** EasyOCR is completely free ($0) for industrial and commercial usage under the permissive Apache License 2.0.


# References
* **YOLO26:** [arXiv:2509.25164](https://arxiv.org/abs/2509.25164) / [arXiv:2602.14582](https://arxiv.org/abs/2602.14582) / [arXiv:2606.03748](https://arxiv.org/abs/2606.03748)
* **YOLOv10:** [arXiv:2405.14458](https://arxiv.org/abs/2405.14458)
* **YOLOv8 overview:** [arXiv:2408.15857](https://arxiv.org/abs/2408.15857)


_<font color="#717171">
Disclaimer: All text in this document are curated, veriefied and written by human writter. The flowchart, tables, pseudo-codes are generated using Copilot Chat under human supervision but the final presentation is edited by human.
</font>_