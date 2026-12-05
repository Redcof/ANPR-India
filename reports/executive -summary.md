# ANPR TensorRT Evaluation Report
**Project:** India ANPR (Automatic Number Plate Recognition)  
**Detector:** YOLO License Plate Detector (TensorRT FP16)  
**OCR:** License Plate Text Recognition Pipeline  
**Engine:** TensorRT 10 FP16  

- Detection Quality (Can YOLO find the plate?)
- OCR Quality (Can OCR read the plate correctly?)
- System Performance (Can it run fast enough?)

---

# Executive Summary

The ANPR system demonstrates **excellent license plate detection capability** and **strong real-time performance**, but overall recognition accuracy is limited by OCR quality rather than detector performance.

## Key Findings

| Area | Result | Status |
|--------|--------|--------|
| Detection Recall | 98.74% | ✅ Excellent |
| Detection Precision | 94.58% | ✅ Excellent |
| mAP50 | 93.67% | ✅ Excellent |
| mAP50-95 | 34.56% | ⚠️ Moderate |
| OCR Read Rate | 76.89% | ⚠️ Moderate |
| Character Accuracy | 48.82% | ❌ Poor |
| Exact Plate Match | 10.08% | ❌ Very Poor |
| End-to-End Throughput | 28.65 FPS | ✅ Real-time |
| Mean Pipeline Latency | 34.9 ms | ✅ Good |

## Primary Conclusion

Detection performance is already production-ready. Most future improvements should focus on:

1. OCR model training
2. OCR preprocessing
3. Plate crop quality
4. Plate-text post-processing

Further detector improvements are expected to provide significantly lower gains than OCR improvements.

---

# 1. Dataset Statistics

| Parameter | Value | Description | Interpretation |
|-----------|---------|-------------|---------------|
| count | 238 | Number of ground-truth plate instances evaluated | Dataset size used for evaluation |
| total_test_samples | 238 | Total labeled samples | Same as count |
| total_test_images | 238 | Total images tested | One plate per image |
| evaluated_predictions | 235 | Plates detected and passed to OCR | Very high |
| ocr_reads | 183 | OCR produced text output | OCR successful |
| missed_detections | 3 | Plates not detected | Excellent result |
| no_reads | 52 | OCR returned no text | Major OCR issue |
| missed_or_no_read_count | 55 | Complete pipeline failures | Requires improvement |
| unmatched_predictions | 1442 | Predictions not matched to GT boxes | Very high |
| false_positive_count | 1442 | False detections | Requires investigation |
| ambiguous_prediction_paths | 0 | Multiple matching ambiguity cases | Excellent |

---

# 2. Derived Pipeline Metrics

## Detection Recall

Formula:

```text
Recall = Detected Plates / Total Plates
```

Calculation:

```text
Recall = 235 / 238
       = 98.74%
```

### Interpretation

| Range | Assessment |
|---------|------------|
| >95% | Excellent |
| 90-95% | Good |
| 80-90% | Acceptable |
| <80% | Poor |

**Result:** Excellent

---

## OCR Read Rate

Formula:

```text
OCR Read Rate = OCR Reads / Detected Plates
```

Calculation:

```text
183 / 235
= 77.87%
```

### Interpretation

Approximately 22% of detected plates could not be read.

---

## End-to-End Read Rate

Formula:

```text
End-to-End Read Rate = OCR Reads / Total Plates
```

Calculation:

```text
183 / 238
= 76.89%
```

### Interpretation

Approximately 23% of plates never produce a usable plate number.

---

# 3. OCR Accuracy Metrics

## Exact Match Accuracy

| Parameter | Value |
|------------|---------|
| exact_match_accuracy | 10.08% |
| raw_exact_match_accuracy | 10.08% |

### Description

Measures percentage of samples where the entire plate text exactly matches the ground truth.

Example:

```text
Ground Truth : KA01AB1234
Prediction   : KA01AB1234
Result       : Correct
```

```text
Ground Truth : KA01AB1234
Prediction   : KA01AB1235
Result       : Incorrect
```

### Interpretation

| Accuracy | Assessment |
|------------|------------|
| >95% | Excellent |
| 80-95% | Good |
| 60-80% | Usable |
| <60% | Poor |

**Current Result:** 10.08%

This is currently unsuitable for production-grade ANPR systems.

---

## Mean Character Accuracy

| Parameter | Value |
|------------|---------|
| mean_character_accuracy | 48.82% |

### Description

Measures percentage of correctly recognized characters.

Example:

```text
GT    : KA01AB1234
OCR   : KA01AB2234
```

Correct characters:

```text
9 / 10
```

Character Accuracy:

```text
90%
```

### Interpretation

Current result indicates approximately half of all characters are being recognized incorrectly.

---

## Character Error Rate (CER)

| Parameter | Value |
|------------|---------|
| character_error_rate | 51.73% |

### Formula

```text
CER = (Insertions + Deletions + Substitutions) / Total Characters
```

### Interpretation

Lower is better.

| CER | Assessment |
|---------|-----------|
| <5% | Excellent |
| 5-10% | Good |
| 10-20% | Acceptable |
| >20% | Poor |

Current value:

```text
51.73%
```

indicates OCR is the dominant failure point.

---

# 4. Layout Analysis

## One-Line Plates

| Metric | Value |
|----------|----------|
| Count | 222 |
| Exact Match Accuracy | 9.91% |
| Character Accuracy | 49.99% |
| CER | 50.60% |

---

## Two-Line Plates

| Metric | Value |
|----------|----------|
| Count | 16 |
| Exact Match Accuracy | 12.50% |
| Character Accuracy | 32.59% |
| CER | 68.00% |

---

## Layout Comparison

| Metric | One-Line | Two-Line |
|----------|----------|----------|
| Exact Match | 9.91% | 12.50% |
| Character Accuracy | 49.99% | 32.59% |
| CER | 50.60% | 68.00% |

### Interpretation

Two-line plates are significantly harder to recognize.

Potential causes:

- Insufficient two-line training data
- Skewed crops
- OCR resize distortion
- Missing line-segmentation logic
- Recognition model trained primarily on one-line formats

---

# 5. Detection Metrics (TensorRT Validation)

## Test Dataset Metrics

| Metric | Value |
|----------|----------|
| Precision | 94.58% |
| Recall | 95.31% |
| mAP50 | 93.67% |
| mAP50-95 | 34.56% |
| Fitness | 0.3456 |

---

## Validation Dataset Metrics

| Metric | Value |
|----------|----------|
| Precision | 93.40% |
| Recall | 94.48% |
| mAP50 | 92.47% |
| mAP50-95 | 32.20% |
| Fitness | 0.3220 |

---

# 6. Detector Metric Interpretation

## Precision

### Formula

```text
Precision = TP / (TP + FP)
```

### Meaning

Of all detected plates, how many were actual license plates.

### Trade-Off

Increasing confidence threshold:

```text
0.25 → 0.50
```

Usually leads to:

| Effect | Result |
|----------|----------|
| Precision | Increase |
| Recall | Decrease |

### Result

Current precision:

```text
94.58%
```

Excellent.

---

## Recall

### Formula

```text
Recall = TP / (TP + FN)
```

### Meaning

Of all real plates, how many were detected.

### Trade-Off

Lower confidence thresholds generally increase recall but introduce more false positives.

### Result

Current recall:

```text
95.31%
```

Excellent.

---

## mAP50

### Meaning

Measures average precision when IoU ≥ 0.5.

### Interpretation

| mAP50 | Quality |
|----------|----------|
| >95% | Outstanding |
| 90-95% | Excellent |
| 80-90% | Good |
| <80% | Poor |

Current:

```text
93.67%
```

Excellent.

---

## mAP50-95

### Meaning

Average precision computed across IoU thresholds:

```text
0.50
0.55
0.60
...
0.95
```

This is a stricter measure of localization quality.

### Interpretation

| mAP50-95 | Assessment |
|-----------|-----------|
| >60% | Excellent |
| 50-60% | Good |
| 40-50% | Acceptable |
| <40% | Weak localization |

Current:

```text
34.56%
```

### Key Observation

Large gap:

```text
mAP50      = 93.67%
mAP50-95   = 34.56%

Difference = 59.11%
```

This suggests plate boxes are generally detected but often not tightly localized.

Possible impact:

- Character clipping
- Extra vehicle body inclusion
- OCR crop distortion
- OCR accuracy degradation

---

# 7. False Positive Analysis

## Current Situation

```text
False Positives = 1442
True Plates = 238
```

Ratio:

```text
1442 / 238
≈ 6.06
```

Approximately six false detections per ground-truth plate.

### Possible Causes

- Confidence threshold too low
- NMS threshold too permissive
- Hard-negative examples insufficient
- Background regions resembling plates

### Recommended Experiments

Evaluate:

```text
confidence = 0.25
confidence = 0.35
confidence = 0.40
confidence = 0.50
```

and compare:

- Recall
- Precision
- OCR Exact Match Accuracy

---

# 8. Matching Parameters

| Parameter | Value | Description |
|------------|---------|-------------|
| Matching Method | box_iou | IoU-based matching |
| Confidence Threshold | 0.25 | Minimum YOLO confidence |
| IoU Threshold | 0.50 | Minimum overlap required |

---

## Confidence Threshold Trade-Off

| Confidence | Recall | Precision |
|------------|---------|------------|
| 0.10 | Highest | Lowest |
| 0.25 | High | Medium |
| 0.50 | Medium | High |
| 0.70 | Lower | Highest |

---

## IoU Threshold Trade-Off

| IoU | Effect |
|------|----------|
| Lower | Easier matches, higher recall |
| Higher | Stricter matches, better localization |

---

# 9. Performance Metrics

## Pipeline Performance

### Frame Latency

| Metric | Value |
|----------|----------|
| Mean | 34.91 ms |
| P50 | 30.94 ms |
| P95 | 57.16 ms |
| P99 | 79.72 ms |

---

## Throughput

| Metric | Value |
|----------|----------|
| FPS | 28.65 |

---

## Performance Interpretation

| FPS | Suitability |
|--------|-----------|
| <10 | Offline |
| 10-20 | Edge |
| 20-30 | Real-Time |
| 30-60 | High Performance |
| >60 | Multi-Lane Highway ANPR |

Current performance:

```text
28.65 FPS
```

meets real-time deployment requirements.

---

# 10. TensorRT Detector Performance

## Test Performance

| Stage | Latency |
|----------|----------|
| Preprocess | 0.83 ms |
| Inference | 1.10 ms |
| Postprocess | 1.31 ms |
| Total | 3.24 ms |

---

## Validation Performance

| Stage | Latency |
|----------|----------|
| Preprocess | 0.94 ms |
| Inference | 2.02 ms |
| Postprocess | 1.35 ms |
| Total | 4.31 ms |

---

## Detector Throughput

### Test Set

```text
FPS = 1000 / 3.24
≈ 308 FPS
```

### Validation Set

```text
FPS = 1000 / 4.31
≈ 232 FPS
```

---

# 11. Bottleneck Analysis

## Latency Contribution

| Component | Approx Latency |
|------------|---------------|
| Detector | ~3 ms |
| Total Pipeline | ~35 ms |

Detector accounts for:

```text
3 / 35
≈ 9%
```

of total latency.

Remaining 91% likely comes from:

- OCR engine
- OCR preprocessing
- Image cropping
- Decoding
- Post-processing

---

# 12. Recommendations

## Priority 1: Improve OCR Model

Expected impact: Very High

Actions:

- Increase OCR training data
- Add difficult samples
- Introduce synthetic license plate augmentation
- Retrain with Indian plate-specific formats

---

## Priority 2: Improve Plate Crop Quality

Expected impact: High

Actions:

- Increase detector training resolution
- Improve localization quality
- Evaluate crop padding

---

## Priority 3: Add Plate-Aware Decoding

Expected impact: High

Examples:

```text
KA01AB1234
MH12DE5678
DL01AA1234
```

Apply regex-guided correction and beam-search decoding.

---

## Priority 4: Reduce False Positives

Expected impact: Medium

Actions:

```text
confidence = 0.35
confidence = 0.40
confidence = 0.50
```

Evaluate OCR impact.

---

## Priority 5: Improve Two-Line Plate Support

Expected impact: Medium

Actions:

- Collect more two-line plates
- Add augmentation
- Add dedicated layout handling

---

# Final Assessment

| Category | Status |
|-----------|----------|
| Detection Recall | ✅ Excellent |
| Detection Precision | ✅ Excellent |
| Detection Speed | ✅ Excellent |
| TensorRT Optimization | ✅ Excellent |
| Detection Localization Accuracy | ⚠️ Moderate |
| OCR Read Rate | ⚠️ Moderate |
| OCR Character Accuracy | ❌ Poor |
| OCR Exact Match Accuracy | ❌ Very Poor |
| Two-Line Plate Handling | ❌ Weak |
| Real-Time Performance | ✅ Achieved |

# Overall Conclusion

The YOLO TensorRT detector is already production-grade, achieving approximately 94–95% precision and recall while running at over 230 FPS. The end-to-end ANPR pipeline operates at approximately 29 FPS, which satisfies real-time deployment requirements.

The dominant limitation is OCR performance. With only 48.8% character accuracy and 10.1% exact plate accuracy, the recognition stage is responsible for the majority of end-to-end failures. Future engineering effort should focus primarily on OCR model quality, crop quality, and plate-format-aware decoding rather than further detector optimization.
