# CXR Intelligence

**Quality-Aware Chest X-ray Preprocessing and Multimodal Report Generation**

This project contains the research notebooks, evaluation tools and CXR Intelligence web application. Preprocessing and training run independently of the website. The website uses saved models for inference.

## Research notebooks

Run preprocessing before splitting, then select the required training notebook. Training notebook numbers identify architectures; they are not a required execution sequence.

| Folder | Notebook | Purpose |
| --- | --- | --- |
| `notebooks/preprocessing/` | `01_iu_xray_preprocessing_pipeline.ipynb` | Dataset construction, EDA, text cleaning, quality-aware enhancement and chest-region cropping |
| `notebooks/preprocessing/` | `02_iu_xray_label_mapping_and_dataset_split.ipynb` | Target-label construction, report-group splitting and validation |
| `notebooks/training/` | `01_biomedclip_distilgpt2_training.ipynb` | BioMedCLIP + DistilGPT2 |
| `notebooks/training/` | `02_biomedclip_qwen3b_training.ipynb` | BioMedCLIP + Qwen-3B |
| `notebooks/training/` | `03_convnextv2_qwen3b_training.ipynb` | ConvNeXtV2 + Qwen-3B |
| `notebooks/training/` | `04_convnextv2_maxvit_qwen3b_hybrid_training.ipynb` | Hybrid ConvNeXtV2 + MaxViT + Qwen-3B |
| `notebooks/training/` | `05_resnet50_qwen3b_training.ipynb` | ResNet50 + Qwen-3B |
| `notebooks/training/` | `06_densenet121_qwen3b_training.ipynb` | DenseNet121 + Qwen-3B |
| `notebooks/training/` | `07_swintiny_qwen3b_training.ipynb` | Swin-Tiny + Qwen-3B |
| `notebooks/training/` | `08_biovilt_qwen3b_training.ipynb` | BioViL-T + Qwen-3B |
| `notebooks/baseline/` | `biomedclip_pubmedbert_distilgpt2_baseline_experiment.ipynb` | Original cross-attention research experiment on a 500-sample debug subset |

The research baseline experiment is separate from the website's pretrained image-text cosine-similarity baseline. It is not a ninth model in the eight-model test comparison. Qwen-3B is the short display name; the exact pretrained model identifiers remain in the notebooks.

Stored notebook outputs and execution counts are cleared in the publication copies. Originals remain in the private archive. Training/inference code is retained except for one merged `eval()`/`import` line repaired in the BioMedCLIP + Qwen notebook. The preprocessing pair now shares a configurable data root; the misplaced PowerShell packaging cell is explanatory Markdown rather than executable Python.

These are research notebooks, not a promise of unattended Run All on a fresh machine. The hybrid and ConvNeXtV2 training notebooks contain successive experimental/recovery cells and package changes. Review configuration and intended training cells before starting a GPU run. DistilGPT2 includes checkpoint inspection/export cells after training.

## Folder map

| Path | Contents |
| --- | --- |
| `notebooks/preprocessing/`, `notebooks/training/`, `notebooks/baseline/` | Research sources listed above |
| `notebooks/inference/` | Kaggle serving, backend demonstration and test-only notebooks |
| `evaluation/` | Metric calculation, evaluation protocol and recorded results |
| `app.py`, `app_pages/` | Streamlit entry point, User workspace and Admin pages |
| `backend/`, `capstone_biovil_image/` | Authentication, inference, model integration and BioViL-T support |
| `scripts/`, `tests/` | Utilities and automated checks |
| `docs/ADMIN_PANEL_GUIDE.txt` | Administrator instructions |
| `docs/diagrams/iu_xray_preprocessing_framework.png` | Selected five-stage preprocessing overview |
| `docs/demo_images_20261128.json`, `uploads/` | Demo-image provenance and example X-rays |
| `models/`, `data/` | Local model artifacts, research outputs and application database |
| `.streamlit/`, `assets/` | Application configuration and assets |
| `.venv/`, `.evalvenv/`, `backups/` | Local environments and working backup directories |

The preprocessing picture summarizes image/report preparation; label construction and train/dev/test splitting follow in the second notebook. The image is a schematic illustration, not evidence of clinical improvement. ROI extraction uses classical chest-region cropping, not a trained lung-segmentation model.

## Website user manual

1. Run `RUN_APP.bat` using the existing local installation and open the browser address printed in the terminal (normally `http://localhost:8501`).
2. Sign in with an active account. Admin users can open the Research workspace from the navigation menu.
3. Upload a PNG, JPG or JPEG chest X-ray and select an enabled architecture.
4. For hybrid inference, keep the Kaggle GPU service running. Use the shared connection or select **Use my own Kaggle connection** and enter the current HTTPS session URL and password.
5. Click **Generate AI Report**. Review the returned report and download it as text. The original similarity baseline displays a ranked table instead of generating a report.
6. Sign out when finished. Administrators manage accounts, sessions, model availability and shared GPU settings through the Admin pages.

Models require their corresponding saved checkpoints and enough memory. Supported Gradio/ngrok URL formats do not guarantee a live connection. Generated reports are research outputs, not validated clinical diagnoses.

## Evaluation and repository scope

The common eight-model evaluation is in `evaluation/common_results_20261115/`; retain its protocol, result files and interpretation notes together. Website Best/2nd Best/3rd Best labels use test BLEU-4 ranking on 765 matched reports, not clinical accuracy.

The Appendix C materials comprise the user manual, source-code repository link when published, and supporting data/design details. No GitHub upload has been performed; add the repository URL to Appendix C only after publication. Raw datasets and large checkpoint files remain local; a later publishing step must document their sources and access instructions. Local credentials, databases, environments and model artifacts are excluded by `.gitignore`. Stored notebook outputs have been removed and the publication candidate list has been screened for common credential patterns. A fresh GPU training run and a live remote inference test have not been performed during preparation.

Use the Admin panel for routine account maintenance. `USER_SETTINGS.py` and `DEMO_CREDENTIALS.txt` are private local files and may be stale after account changes.

Historical drafts, screenshots, superseded guides and replaced notebooks are preserved outside this source folder under `E:\CXR-Intelligence-Archive`. The 2026-12-02 research organization manifest there records original and new notebook names.


## New Windows installation

Run the commands from the repository root in PowerShell. Use Python 3.12 for the website. Shared GPU-password storage uses Windows DPAPI; this installation is not a tested cross-platform deployment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/create_admin.py
.\RUN_APP.bat
```

The setup command asks for a new username, display name and hidden password. It only creates an admin when the database has no accounts and refuses to replace existing accounts. No default password or existing account database is distributed. Once signed in, use **Users & sessions** to create other accounts. The legacy `UPDATE_USERS.bat` is for existing local settings only, not first-time setup.

`requirements.txt` records direct dependencies observed in the working Windows installation. It is not a complete historical training lockfile; a clean dependency installation was not performed during repository preparation. Do not install the local CPU requirements into a Kaggle GPU training environment. Retain Kaggle's CUDA-compatible PyTorch and follow each notebook's setup cells; restart its kernel if those cells require it.

## Preprocessing and dataset setup

Use a separate environment so preprocessing packages do not change the website installation:

```powershell
py -3.12 -m venv .prepvenv
.\.prepvenv\Scripts\python.exe -m pip install -r requirements-preprocessing.txt
$env:CXR_DATA_ROOT = 'D:\Datasets\IU_Xray_Pipeline'
.\.prepvenv\Scripts\python.exe -m jupyterlab
```

Replace that example directory with your own writable dataset root. Obtain the IU X-ray/OpenI images and XML reports from the original dataset source; raw patient-study data and images are not bundled in this repository. Preserve the downloaded dataset terms and attribution. The required layout is:

```text
<CXR_DATA_ROOT>/
  data/raw/NLMCXR_png/             # X-ray PNG files
  data/raw/NLMCXR_reports/         # XML files, or ecgen-radiology/ containing them
```

1. Run `01_iu_xray_preprocessing_pipeline.ipynb` in order. It writes stage CSV/audit files under `data/processed/` and generated images under `images/` within the dataset root.
2. Run `02_iu_xray_label_mapping_and_dataset_split.ipynb` with the same root. It writes `data/processed/model_ready/`, including `train.csv`, `dev.csv`, `test.csv`, group mapping and label-vocabulary/index files.
3. Attach the processed tree to Kaggle while preserving `data/processed/model_ready/` and `images/roi_images/`. Select the appropriate GPU before training.
4. In training notebooks 01-04 and the baseline notebook, update the `DATA_ROOT`, `BASE_DIR` or `BASE` assignments to the actual mounted dataset root. The original mount names are examples. Notebooks 05-08 support data-root discovery/configuration; check `DATA_ROOT`, `RUN` and `RESUME_DIR` before use.
5. Select one architecture and run its intended experiment. Save its adapters, tokenizer/configuration, prediction CSVs and training logs before ending the Kaggle session.

The full dataset, previously exported label/split files and checkpoint downloads are not supplied through a public artifact link yet. Re-running preprocessing may not produce a bit-identical historical split across package versions; preserve original split manifests when reproducing the reported benchmark.

## Checkpoints and inference

For the local website, copy each complete trained export to the corresponding folder below. Keep the original tokenizer and model configuration files alongside weights. The hybrid export is attached to the Kaggle inference notebook; its GPU service must remain running.

| Architecture | Checkpoint location under `models/` |
| --- | --- |
| BioMedCLIP + DistilGPT2 | `BioMedCLIP_DistilGPT2/best_model.pt` |
| BioMedCLIP + Qwen | `BioMedCLIP_Qwen3B/best/` |
| ConvNeXtV2 + Qwen | `ConvNeXtV2_Qwen3B/best/` |
| ConvNeXtV2 + MaxViT + Qwen | `ConvNeXtV2_MaxViT_Qwen3B/best_checkpoint/` |
| ResNet50 + Qwen | `ResNet50_Qwen3B/best/` |
| DenseNet121 + Qwen | `DenseNet121_Best_Inferenc/` |
| Swin-Tiny + Qwen | `SwinTiny_Qwen3B/best/` |
| BioViL-T + Qwen | `BioViLT_Qwen3B/best/` |

The Admin **Models** page reports required-file presence without loading weights. `python scripts/check_model3_files.py` checks the local hybrid export layout. Base pretrained backbones may download on first use. Trained project weights and active endpoint credentials are not included in Git. A failed Gradio public tunnel is an external serving problem, not proof of a failed model; this preparation did not establish a working live tunnel.

## Reproduce evaluation

Use the prediction exports from your runs. The required model/path mapping is `MODELS` in `evaluation/common_evaluate.py`; place these files under local `data/`. Its comparison also uses the saved test manifests and optional development probes. Reference reports/predictions are not distributed automatically; aggregate results and numeric per-report scores are retained under `evaluation/common_results_20261115/`.

```powershell
py -3.12 -m venv .evalvenv
.\.evalvenv\Scripts\python.exe -m pip install -r evaluation/requirements_common_eval.txt
.\.evalvenv\Scripts\python.exe -m nltk.downloader -d evaluation/nltk_data wordnet omw-1.4
.\.evalvenv\Scripts\python.exe evaluation/common_evaluate.py --output evaluation/common_results_reproduced
```

Use a new output directory. Read the retained evaluation protocol and findings for generation-setting differences, repeated outputs and limitations; do not equate BLEU/ROUGE ranking with clinical correctness.

## Publication boundary

Include source code, 17 research/inference notebooks, tests, dependency instructions, the selected preprocessing framework, user instructions and aggregate evaluation evidence. Exclude local account/password files, databases, model weights, raw/generated datasets, demo X-rays, environments, caches, historical archives and machine-specific audit exports. Original notebook outputs remain archived locally rather than published. No new license has been assigned to third-party model/data assets.
