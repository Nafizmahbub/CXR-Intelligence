# Common evaluation findings

Eight existing prediction exports were scored on the same 765 report IDs and normalized references. No training or generation was performed.

## Main findings

- ConvNeXtV2 + MaxViT + Qwen leads BLEU-1, BLEU-2, BLEU-3, BLEU-4, METEOR, ROUGE-1 F1, ROUGE-2 F1 and ROUGE-L F1 among these exports.
- BioMedCLIP + DistilGPT2 leads CIDEr (0.264636), versus hybrid 0.171113. DistilGPT2 CIDEr was not included in the supplied Capstone B results table. This additional metric changes the claim that hybrid leads every metric across all four original configurations.
- DistilGPT2 BLEU-4 is now 0.049752, versus historical 0.056971. Inspection of its original notebook cell 15 confirms sentence_bleu was used there. This common evaluator uses corpus BLEU for every model. The new number is a scoring-protocol change, not a new model run.
- Saved metrics for BioMedCLIP/Qwen, ConvNeXtV2/Qwen and ResNet50 reproduce within floating-point tolerance. Existing reference-similarity metrics for DistilGPT2 other than BLEU also reproduce.
- ResNet50, Swin-Tiny and BioViL-T produce the same normalized report at every matched test ID, so their text-similarity scores are identical. Each has one unique report. Their checkpoint hashes and recorded losses are different; identical predictions alone do not establish a file-copy mistake.
- DenseNet has 2 unique outputs (643 and 122 uses). Hybrid has 26 and DistilGPT2 has 54. Diversity remains a diagnostic, not a correctness score.
- Development probes show DenseNet unchanged after shuffle in 12/16 cases; Swin and BioViL in 16/16. Repeated correct-image generation was identical for all 16 cases in each probe. Other models do not have comparable paired image-sensitivity exports here.

## Ranking implication

There is no unanimous overall winner across metrics. No primary metric or weighted composite was preregistered in the supplied Capstone B documents. Counting correlated metric wins is not an independent statistical voting procedure. Report metric-specific leaders and disclose collapse. Do not silently turn this table into clinical or all-purpose Best Model badges.

A fair architecture-only claim additionally requires comparable image-view and generation settings. Current scores compare existing model configurations; older and new runs differ in view policies and repetition penalties. These differences are documented in README.md and protocol.json. Raw-versus-enhanced preprocessing ablations and clinical correctness are not measured by this evaluation.

## Outputs and checks

- comparison.csv: all 8 models, full-precision corpus/mean metrics and diversity.
- per_report_scores.csv: 6,120 model/report records.
- confidence_intervals.csv: 40 model/metric intervals.
- paired_differences.csv: 140 pairwise mean-score comparisons with paired report-bootstrap intervals (1,000 draws, seed 20261115).
- subgroup_scores.csv: 24 model/group records using existing normal/abnormal/unknown labels. CIDEr uses full-reference-corpus IDF.
- image_sensitivity.csv: three 16-case development probe summaries.
- historical_metric_deltas.csv: comparison with existing saved metrics.
- environment_lock.txt and protocol.json: dependencies, data hashes, evaluator hash and scoring definitions.

The bootstrap intervals are exploratory and unadjusted for multiple comparisons, operate on reports rather than verified patient clusters, and hold CIDEr IDF fixed. No BLEU confidence interval is claimed.

Validation passed: perfect-report/empty-report sanity checks, row-order invariance, per-case/aggregate consistency, duplicate/mismatched-ID and conflicting-reference rejection, WordNet availability, expected output counts, and all eight prediction files matching the pre-run backup. Website ranking remains pending; runtime application files were not changed.
