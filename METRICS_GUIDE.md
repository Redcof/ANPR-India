# Indian ANPR Evaluation Metrics Guide

This document explains the key evaluation metrics for an Indian Automatic Number Plate Recognition (ANPR) system. Each metric includes both a business-friendly name and the exact JSON path from the evaluation output so that engineers, data scientists, and business stakeholders can refer to the same metric consistently.

---

# 1. Detection Quality (Can YOLO Find the Plate?)

These metrics evaluate the license plate detector before OCR processing begins.

| Metric (Business Name / JSON Path) | Current Value | What It Measures | Why It Matters | Business Trade-Off | Typical Target | Business Decision Guidance |
|----------|----------|----------|----------|----------|----------|----------|
| Precision (`metrics.metrics/precision(B)`) | 94.58% | Percentage of detected plates that are genuine license plates | Measures false alarm rate | Increasing precision may reduce recall | >90% Good, >95% Excellent | High precision reduces wasted OCR processing and minimizes false vehicle identification. |
| Recall (`metrics.metrics/recall(B)`) | 95.31% | Percentage of actual plates successfully detected | Measures missed vehicles | Increasing recall may increase false detections | >95% Recommended | Most important metric for tolling, parking, enforcement, and analytics. Missing a plate means permanent information loss. |
| mAP@50 (`metrics.metrics/mAP50(B)`) | 93.67% | Overall detection quality using IoU ≥ 50% | Standard detector quality benchmark | Relatively forgiving overlap requirement | >90% Excellent | Indicates detector reliably locates number plates. |
| mAP@50-95 (`metrics.metrics/mAP50-95(B)`) | 34.56% | Detection quality across IoU thresholds from 50% to 95% | Measures localization quality of bounding boxes | Higher scores require tighter plate localization | >30% Acceptable, >40% Very Good | Important when OCR requires accurately cropped plates. |
| Fitness (`metrics.fitness`) | 34.56% | YOLO training optimization score | Used for comparing trained models | Not directly business-facing | Highest among model candidates | Useful for detector version selection. |
| Missed Detections (`missed_detections`) | 3 (1.26%) | Plates not detected at all | Represents complete recognition failure | Lower misses may increase false positives | <2% Ideal | Every missed plate is a failed business transaction. |
| Confidence Threshold (`confidence_threshold`) | 0.25 | Minimum confidence required to accept a detection | Controls recall-vs-precision balance | Higher value reduces false positives, lower value reduces misses | 0.25–0.50 | Use lower values for enforcement systems where missing vehicles is unacceptable. |
| IoU Threshold (`iou_threshold`) | 0.50 | Matching threshold between prediction and ground truth | Evaluation strictness | Higher thresholds require more accurate localization | 0.50 Standard | Useful for model benchmarking and regression monitoring. |
| Evaluation Dataset Split (`split`) | test | Dataset partition used for evaluation | Indicates evaluation scope | Validation sets may overestimate production performance | Test preferred | Production decisions should be based on test performance. |
| Image Resolution (`imgsz`) | 640 | Input image resolution used during inference | Impacts detection accuracy and speed | Larger images improve small-plate detection but increase latency | 640–1280 typical | Increase only when distant plates are frequently missed. |

## Detection Quality Summary

| Business Question | Primary Metric(s) |
|----------|----------|
| Are vehicles being missed? | Recall, Missed Detections |
| Are false plates being detected? | Precision |
| Are plate crops accurate enough for OCR? | mAP50-95 |
| Which detector version should be deployed? | Fitness, mAP50-95 |
| Will revenue or enforcement events be lost? | Recall |

### Current Assessment

✅ Detection system is production-ready.

✅ Recall exceeds 95%.

✅ Precision exceeds 94%.

✅ Less than 2% of plates are completely missed.

✅ Detector is not the primary limitation of the current ANPR pipeline.

---

# 2. OCR Quality (Can OCR Read the Plate Correctly?)

These metrics measure how accurately the OCR engine converts the detected plate image into a registration number.

## Overall OCR Metrics

| Metric (Business Name / JSON Path) | Current Value | What It Measures | Why It Matters | Business Trade-Off | Typical Target | Business Decision Guidance |
|----------|----------|----------|----------|----------|----------|----------|
| OCR Coverage (`ocr_reads`) | 183 / 238 | Number of plates producing OCR output | Measures OCR availability | More aggressive OCR may increase incorrect reads | >95% | Higher coverage ensures more vehicles are processed. |
| OCR No-Read Count (`no_reads`) | 52 | Plates where OCR produced no usable text | OCR failure rate | More aggressive OCR may increase false reads | <5% of samples | Every no-read typically requires manual review. |
| Exact Match Accuracy (`exact_match_accuracy`) | 10.08% | Percentage of plates read 100% correctly | Primary ANPR business KPI | Hardest metric to improve | >90% Production, >95% Enforcement | Determines whether fines, tolls, and access decisions can be automated. |
| Raw Exact Match Accuracy (`raw_exact_match_accuracy`) | 10.08% | Exact matches before any post-processing | Baseline OCR capability | None | >90% | Useful when evaluating OCR model improvements. |
| Mean Character Accuracy (`mean_character_accuracy`) | 48.82% | Average percentage of correctly recognized characters | Character-level OCR quality | Character accuracy may improve while exact matches remain low | >95% | Useful during OCR model development. |
| Character Error Rate (CER) (`character_error_rate`) | 51.73% | Percentage of characters predicted incorrectly | Standard OCR quality metric | Lower values are better | <5% Production | Current OCR quality is unsuitable for business automation. |
| Missed or No-Read Count (`missed_or_no_read_count`) | 55 | Combined detector misses and OCR failures | End-to-end loss indicator | Lower values may require expensive model improvements | <5% of samples | Useful for SLA reporting. |
| Evaluated Predictions (`evaluated_predictions`) | 235 | Detections evaluated against ground truth | Evaluation coverage | None | Close to sample count | Ensures sufficient evaluation confidence. |
| False Positive Count (`false_positive_count`) | 1442 | OCR outputs not matching any ground truth plate | Indicates OCR confusion and matching noise | Lowering OCR sensitivity reduces false outputs | As low as possible | Extremely high count suggests OCR or matching pipeline issues. |
| Unmatched Predictions (`unmatched_predictions`) | 1442 | OCR predictions that could not be matched | End-to-end recognition noise | Trade-off with recall | As low as possible | Often highlights OCR over-generation problems. |
| Matching Method (`matching_method`) | box_iou | Method used to match predictions with labels | Defines evaluation methodology | Different methods yield different metrics | Consistent usage required | Important when comparing experiments. |

---

## Layout-Specific OCR Metrics

### One-Line Number Plates

| Metric (Business Name / JSON Path) | Value | Business Interpretation |
|----------|----------|----------|
| Sample Count (`per_layout_metrics.one_line.count`) | 222 | Majority of Indian plates in dataset |
| Exact Match Accuracy (`per_layout_metrics.one_line.exact_match_accuracy`) | 9.91% | Very poor full-plate recognition |
| Character Accuracy (`per_layout_metrics.one_line.mean_character_accuracy`) | 49.99% | Approximately half the characters are incorrect |
| Character Error Rate (`per_layout_metrics.one_line.character_error_rate`) | 50.60% | Significant OCR quality issue |

### Two-Line Number Plates

| Metric (Business Name / JSON Path) | Value | Business Interpretation |
|----------|----------|----------|
| Sample Count (`per_layout_metrics.two_line.count`) | 16 | Small evaluation sample |
| Exact Match Accuracy (`per_layout_metrics.two_line.exact_match_accuracy`) | 12.50% | Slightly better exact-match rate |
| Character Accuracy (`per_layout_metrics.two_line.mean_character_accuracy`) | 32.59% | OCR struggles heavily with two-line layouts |
| Character Error Rate (`per_layout_metrics.two_line.character_error_rate`) | 68.00% | Severe recognition problems |

---

## OCR Quality Summary

| Business Question | Primary Metric(s) |
|----------|----------|
| Can tolls be charged automatically? | Exact Match Accuracy |
| Can fines be issued automatically? | Exact Match Accuracy |
| How many characters are being misread? | Character Accuracy, CER |
| How often does OCR fail completely? | No Reads |
| Which plate format needs improvement? | Per Layout Metrics |

### Current Assessment

✅ Detector is production-ready.

❌ OCR is not production-ready.

❌ Exact plate recognition remains extremely low.

❌ More than half of all characters are predicted incorrectly.

❌ OCR improvement should be the highest-priority investment area.

---

# 3. System Performance (Can It Run Fast Enough?)

These metrics evaluate latency, throughput, and deployment readiness.

## Pipeline Timing Metrics

| Metric (Business Name / JSON Path) | Current Value | What It Measures | Why It Matters | Typical Target | Business Decision Guidance |
|----------|----------|----------|----------|----------|----------|
| Preprocessing Time (`speed_ms_per_image.preprocess`) | 0.83 ms | Image preparation before inference | Affects total throughput | <5 ms | Excellent performance |
| Detection Inference Time (`speed_ms_per_image.inference`) | 1.10 ms | TensorRT YOLO execution time | Largest detector compute stage | <10 ms | Excellent GPU optimization |
| Postprocessing Time (`speed_ms_per_image.postprocess`) | 1.31 ms | NMS and detection formatting | Affects end-to-end latency | <5 ms | Excellent performance |
| Mean Frame Latency (`frame_latency_ms.mean`) | 34.91 ms | Average end-to-end frame processing time | Determines responsiveness | <50 ms | Suitable for real-time deployment |
| Median Latency P50 (`frame_latency_ms.p50`) | 30.94 ms | Typical processing latency | Represents normal system behavior | <40 ms | Very good operational performance |
| P95 Latency (`frame_latency_ms.p95`) | 57.16 ms | 95% of frames complete within this time | SLA metric | <100 ms | Good production performance |
| P99 Latency (`frame_latency_ms.p99`) | 79.72 ms | Near worst-case processing time | Critical for real-time systems | <150 ms | Good operational stability |
| Throughput FPS (`throughput_fps`) | 28.65 FPS | Frames processed per second | Determines camera scalability | >25 FPS | Supports live video processing. |

---

## Infrastructure and Deployment Metrics

| Metric (Business Name / JSON Path) | Value | Why It Matters |
|----------|----------|----------|
| Model Checkpoint (`checkpoint`) | models/license_plate_detector.pt | Traceability of deployed model version |
| TensorRT Engine (`engine`) | trt_export/license_plate_detector-fp16.engine | Production inference artifact |
| Precision Mode (`precision`) | fp16 | Faster inference with minimal accuracy loss |
| TensorRT Version (`engine_version`) | TensorRT-10 | Production-grade optimized runtime |
| Batch Size (`batch`) | 1 | Optimized for streaming use cases |
| GPU Device (`device`) | 0 | Indicates execution target GPU |
| Input Resolution (`imgsz`) | 640 | Balance between speed and detection performance |
| Model Version (`model_version`) | best-fp16 | Production deployment identifier |

---

## Performance Summary

| Business Question | Primary Metric(s) |
|----------|----------|
| Can the system process live video? | Throughput FPS |
| Can a single camera stream run in real time? | FPS, Mean Latency |
| Can SLAs be met during peak traffic? | P95, P99 Latency |
| How many cameras can run per GPU? | Throughput FPS, Inference Time |
| Is TensorRT optimization effective? | Inference Time |

### Current Assessment

✅ 28.65 FPS supports real-time operation.

✅ TensorRT optimization is highly effective.

✅ Detection latency is extremely low.

✅ Suitable for parking, tolling, gate-access, and traffic analytics deployments.

⚠ Future investment should focus on OCR accuracy rather than additional detector speed optimization.

---

# Executive Summary

| Area | Primary Metric | Current Result | Status |
|----------|----------|----------|----------|
| Plate Detection | Recall | 95.31% | ✅ Production Ready |
| Detection Reliability | Precision | 94.58% | ✅ Production Ready |
| Detection Localization | mAP50-95 | 34.56% | ✅ Acceptable |
| OCR Quality | Exact Match Accuracy | 10.08% | ❌ Not Production Ready |
| OCR Character Quality | Character Error Rate | 51.73% | ❌ Not Production Ready |
| Real-Time Performance | Throughput FPS | 28.65 FPS | ✅ Production Ready |
| End-to-End ANPR | Exact Plate Read | 10.08% | ❌ Improve OCR Before Deployment |

## Key Takeaway

The detector has achieved production-grade performance with more than 95% recall, more than 94% precision, and real-time TensorRT execution at nearly 29 FPS. Detection is no longer the bottleneck. The primary business risk is OCR quality, where only 10.08% of plates are recognized perfectly and more than half of all characters are misread. Future engineering effort should focus on OCR models, image enhancement, perspective correction, and rule-based post-processing rather than detector optimization.