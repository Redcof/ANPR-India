[`< back`](REPORT.md)
## Measured Detection Evaluation Metrics

These metrics evaluate the license plate detector before OCR processing begins.

| Metric  Name / JSON Path |  What It Measures | Why It Matters | Business Trade-Off | Typical Target | Business Decision Guidance |
|----------|----------|----------|----------|----------|----------|
| Precision (`metrics.metrics/precision(B)`) |  Percentage of detected plates that are genuine license plates | Measures false alarm rate | Increasing precision may reduce recall | >90% Good, >95% Excellent | High precision reduces wasted OCR processing and minimizes false vehicle identification. |
| Recall (`metrics.metrics/recall(B)`) |  Percentage of actual plates successfully detected | Measures missed vehicles | Increasing recall may increase false detections | >95% Recommended | Most important metric for tolling, parking, enforcement, and analytics. Missing a plate means permanent information loss. |
| mAP@50 (`metrics.metrics/mAP50(B)`)  | Overall detection quality using IoU ≥ 50% | Standard detector quality benchmark | Relatively forgiving overlap requirement | >90% Excellent | Indicates detector reliably locates number plates. |
| mAP@50-95 (`metrics.metrics/mAP50-95(B)`) | Detection quality across IoU thresholds from 50% to 95% | Measures localization quality of bounding boxes | Higher scores require tighter plate localization | >30% Acceptable, >40% Very Good | Important when OCR requires accurately cropped plates. |
| Fitness (`metrics.fitness`)  | YOLO training optimization score | Used for comparing trained models | Not directly business-facing | Highest among model candidates | Useful for detector version selection. |
| Missed Detections (`missed_detections`)  | Plates not detected at all | Represents complete recognition failure | Lower misses may increase false positives | <2% Ideal | Every missed plate is a failed business transaction. |
| Confidence Threshold (`confidence_threshold`)  | Minimum confidence required to accept a detection | Controls recall-vs-precision balance | Higher value reduces false positives, lower value reduces misses | 0.25–0.50 | Use lower values for enforcement systems where missing vehicles is unacceptable. |
| IoU Threshold (`iou_threshold`)  | Matching threshold between prediction and ground truth | Evaluation strictness | Higher thresholds require more accurate localization | 0.50 Standard | Useful for model benchmarking and regression monitoring. |

## Measured OCR Evaluation Metrics

These metrics evaluate the license plate OCR evaluation.

| Metric Name / JSON Path |  What It Measures | Why It Matters | Business Trade-Off | Typical Target | Business Decision Guidance |
|----------|----------|----------|----------|----------|----------|
| OCR Coverage (`ocr_reads`) |  Number of plates producing OCR output | Measures OCR availability | More aggressive OCR may increase incorrect reads | >95% | Higher coverage ensures more vehicles are processed. |
| OCR No-Read Count (`no_reads`) |  Plates where OCR produced no usable text | OCR failure rate | More aggressive OCR may increase false reads | <5% of samples | Every no-read typically requires manual review. |
| Exact Match Accuracy (`exact_match_accuracy`) |  Percentage of plates read 100% correctly | Primary ANPR business KPI | Hardest metric to improve | >90% Production, >95% Enforcement | Determines whether fines, tolls, and access decisions can be automated. |
| Raw Exact Match Accuracy (`raw_exact_match_accuracy`) |  Exact matches before any post-processing | Baseline OCR capability | None | >90% | Useful when evaluating OCR model improvements. |
| Mean Character Accuracy (`mean_character_accuracy`) |  Average percentage of correctly recognized characters | Character-level OCR quality | Character accuracy may improve while exact matches remain low | >95% | Useful during OCR model development. |
| Character Error Rate (CER) (`character_error_rate`) |  Percentage of characters predicted incorrectly | Standard OCR quality metric | Lower values are better | <5% Production | Current OCR quality is unsuitable for business automation. |
| Missed or No-Read Count (`missed_or_no_read_count`) |  Combined detector misses and OCR failures | End-to-end loss indicator | Lower values may require expensive model improvements | <5% of samples | Useful for SLA reporting. |
| Evaluated Predictions (`evaluated_predictions`) |  Detections evaluated against ground truth | Evaluation coverage | None | Close to sample count | Ensures sufficient evaluation confidence. |
| False Positive Count (`false_positive_count`) |  OCR outputs not matching any ground truth plate | Indicates OCR confusion and matching noise | Lowering OCR sensitivity reduces false outputs | As low as possible | Extremely high count suggests OCR or matching pipeline issues. |
| Unmatched Predictions (`unmatched_predictions`) |  OCR predictions that could not be matched | End-to-end recognition noise | Trade-off with recall | As low as possible | Often highlights OCR over-generation problems. |
| **Layout-Specific OCR Metrics** |
| Sample Count | (`per_layout_metrics.one_line.count`)  |
| Exact Match Accuracy | (`per_layout_metrics.one_line.exact_match_accuracy`) |
| Character Accuracy | (`per_layout_metrics.one_line.mean_character_accuracy`) |
| Character Error Rate | (`per_layout_metrics.one_line.character_error_rate`) |


## Selected System Performance Metrics

These metrics evaluate latency, throughput, and deployment readiness.

| Metric Name / JSON Path  | What It Measures | Why It Matters | Typical Target | Business Decision Guidance |
|----------|----------|----------|----------|----------|
| Preprocessing Time (`speed_ms_per_image.preprocess`)  | Image preparation before inference | Affects total throughput | <5 ms | Excellent performance |
| Detection Inference Time (`speed_ms_per_image.inference`)  | TensorRT YOLO execution time | Largest detector compute stage  | Excellent GPU optimization |
| Postprocessing Time (`speed_ms_per_image.postprocess`)  | NMS and detection formatting | Affects end-to-end latency | <5 ms | Excellent performance |
| Mean Frame Latency (`frame_latency_ms.mean`)  | Average end-to-end frame processing time | Determines responsiveness | <50 ms | Suitable for real-time deployment |
| Median Latency P50 (`frame_latency_ms.p50`)  | Typical processing latency | Represents normal system behavior | <40 ms | Very good operational performance |
| P95 Latency (`frame_latency_ms.p95`)  | 95% of frames complete within this time | SLA metric | <100 ms | Good production performance |
| P99 Latency (`frame_latency_ms.p99`)  | Near worst-case processing time | Critical for real-time systems | <150 ms | Good operational stability |
| Throughput FPS (`throughput_fps`) | Frames processed per second | Determines camera scalability | >25 FPS | Supports live video processing. |