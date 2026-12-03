# Common evaluation of eight CXR report exports

All eight files contain the same 765 report IDs and normalized references. No inference or training was performed. Source files were not changed.

| Model | BLEU-4 | METEOR | ROUGE-L F1 | CIDEr | Unique / 765 |
|---|---:|---:|---:|---:|---:|
| BioMedCLIP + DistilGPT2 | 0.0498 | 0.1820 | 0.2618 | 0.2646 | 54 |
| ConvNeXtV2 + MaxViT + Qwen-3B | 0.0648 | 0.2317 | 0.2821 | 0.1711 | 26 |
| ConvNeXtV2 + Qwen-3B | 0.0543 | 0.2167 | 0.2699 | 0.1622 | 4 |
| BioMedCLIP + Qwen-3B | 0.0600 | 0.2167 | 0.2757 | 0.1559 | 1 |
| ResNet50 + Qwen-3B | 0.0364 | 0.1803 | 0.2716 | 0.1490 | 1 |
| Swin-Tiny + Qwen-3B | 0.0364 | 0.1803 | 0.2716 | 0.1490 | 1 |
| BioViL-T + Qwen-3B | 0.0364 | 0.1803 | 0.2716 | 0.1490 | 1 |
| DenseNet121 + Qwen-3B | 0.0356 | 0.1783 | 0.2610 | 0.1005 | 2 |

Table is displayed in CIDEr order for navigation; this is not an overall or clinical ranking. Exact values and other metrics are in comparison.csv.

## Interpretation limits

- These are reference-text similarity scores, not diagnostic accuracy or proof of clinical usefulness.
- Historical generation settings differ. DistilGPT2 uses one selected image and manual greedy decoding. BioMedCLIP/Qwen and ConvNeXtV2/Qwen use up to two views and repetition penalty 1.05. Hybrid notebook supports up to five views and uses repetition penalty 1.05. New DenseNet/Swin/BioViL runs use up to two views and no repetition penalty. All inspected generation loops cap at 120 new tokens, but decoder tokenizers differ.
- Common scoring standardizes evaluation of existing outputs; it does not isolate encoder effects or erase generation/preprocessing differences. Notebook settings for older exports are evidence, not cryptographic provenance.
- Normal/abnormal/unknown subgroups use the supplied test_manifest status field, not new clinical adjudication. Subgroup CIDEr averages the full-corpus per-case scores with fixed IDF.
- Paired bootstrap intervals cover mean METEOR/ROUGE/CIDEr. CIDEr reference IDF is held fixed. No BLEU interval, multiple-testing correction or patient-cluster interval is claimed.
- Swin/BioViL/DenseNet probes cover 16 development cases only. Other model probes are not supplied. Report-group IDs do not prove patient independence.
- Model loss/perplexity are not recomputed from text exports and are not used to rank different language-model tokenizers.
- No overall Best/2nd/3rd labels were assigned and data/model_ranking.json was not changed. A thesis ranking needs an explicit scoring rule and disclosure of repetition and grounding failures.

## Identical outputs across models

- Same normalized prediction for every matched ID: ResNet50 + Qwen-3B, Swin-Tiny + Qwen-3B, BioViL-T + Qwen-3B

## Reproduce

Run with the project .evalvenv Python: `evaluation/common_evaluate.py --output evaluation/common_results_<new_name>`. Use a fresh output folder. Packages are pinned in evaluation/requirements_common_eval.txt. English WordNet is stored in evaluation/nltk_data.

## Metric implementation references

- [BLEU](https://www.nltk.org/api/nltk.translate.bleu_score.html)
- [METEOR](https://www.nltk.org/api/nltk.translate.meteor_score.html)
- [ROUGE](https://github.com/google-research/google-research/tree/master/rouge)
- [CIDEr](https://github.com/salaniz/pycocoevalcap/tree/master/pycocoevalcap/cider)
