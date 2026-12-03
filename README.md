<div align="center">

# CXR Intelligence

### Quality-Aware Chest X-ray Preprocessing & Multimodal Report Generation

A research project connecting image–report preparation, eight report-generation architectures, reproducible evaluation, and a role-based web application.

[Architecture](#system-architecture) · [Preprocessing](#preprocessing-framework) · [Models](#model-configurations) · [Setup](#getting-started) · [Evaluation](#evaluation)

</div>

---

| Research dataset | Report-generation models | Common test evaluation | Web application |
| :---: | :---: | :---: | :---: |
| IU Chest X-ray / OpenI | 8 configurations | 765 matched reports | Streamlit · User & Admin |

## Overview

CXR Intelligence explores how visual encoders and language models can generate draft radiology reports from chest X-ray images. The repository brings together the complete research workflow and an application for demonstrating inference with saved models.

- **Prepare data:** pair X-rays with reports, analyze image quality, clean clinical text, enhance images when needed, and crop the chest region.
- **Develop models:** train and compare eight visual-encoder/report-decoder configurations.
- **Evaluate outputs:** measure reference-text similarity, report diversity, and available image-sensitivity probes.
- **Demonstrate inference:** upload an X-ray, choose an enabled model, view the result, and download generated text.
- **Manage access:** administer accounts, sessions, model availability, shared GPU settings, and activity logs.

> **Research scope:** Generated reports are experimental outputs, not validated clinical diagnoses. Text-similarity scores do not establish clinical correctness or reliable use of image content.

## System architecture

The application host runs Streamlit, authentication, request routing, and local CPU inference. The hybrid configuration executes in a separate Kaggle GPU session and returns report text through an authenticated HTTPS connection.

```mermaid
flowchart TB
    USER["User"] --> WEB
    ADMIN["Administrator"] --> WEB

    subgraph HOST["Application host · Windows / Python"]
        WEB["Streamlit frontend<br/>Research workspace and Admin panel"]
        ACCESS["Authentication and role checks"]
        DB[("SQLite<br/>Accounts, sessions, settings and logs")]
        ROUTER["Inference controller<br/>Validate · serialize requests · manage model caches"]
        LOCAL["Local CPU inference<br/>7 report models + similarity baseline"]
        OUTPUT["Results<br/>Generated report / similarity table"]

        WEB --> ACCESS
        ACCESS <--> DB
        ACCESS --> ROUTER
        ROUTER --> LOCAL
        LOCAL --> OUTPUT
        ROUTER -. "Request status" .-> DB
    end

    subgraph REMOTE["Remote inference · Kaggle GPU"]
        API["Authenticated Gradio /predict endpoint"]
        HYBRID["ConvNeXtV2 + MaxViT<br/>Visual adapter → Qwen-3B + LoRA"]
        API --> HYBRID
    end

    ROUTER -->|"X-ray over HTTPS"| API
    HYBRID -->|"Generated report text"| OUTPUT
    OUTPUT --> DOWNLOAD["Review in browser<br/>Download generated report as .txt"]

    classDef interface fill:#eaf2fb,stroke:#28609b,color:#17344d;
    classDef local fill:#eaf7f5,stroke:#168079,color:#17344d;
    classDef remote fill:#f2ecfa,stroke:#7853a2,color:#382551;
    class WEB,ACCESS,DB,ROUTER,OUTPUT,DOWNLOAD interface;
    class LOCAL local;
    class API,HYBRID remote;
```

**Training and serving are separate.** Research notebooks prepare data and train models. The website loads saved artifacts or calls the remote service; it does not train models during an inference request.

### Component design

| Component | Responsibility | Implementation |
| --- | --- | --- |
| Presentation | Sign-in, X-ray preview, model selection, results and administration | [`app.py`](app.py), [`app_pages/`](app_pages/) |
| Access control | Verify credentials, enforce roles and active-account status, validate sessions | [`accounts.py`](backend/accounts.py), [`admin_service.py`](backend/admin_service.py) |
| Request controller | Dispatch the selected architecture, record outcomes and reject empty report responses | [`inference_service.py`](backend/inference_service.py) |
| Memory management | Permit one inference request per application process and release other cached models | [`model_memory.py`](backend/model_memory.py) |
| Local model integration | Architecture-specific checkpoint loading, preprocessing and generation | [`backend/`](backend/), [`capstone_biovil_image/`](capstone_biovil_image/) |
| Remote GPU bridge | Send the image to Gradio `/predict` and return generated text | [`model3_kaggle_live_bridge.py`](backend/model3_kaggle_live_bridge.py) |
| Research evaluation | Score saved predictions under a common evaluation protocol | [`common_evaluate.py`](evaluation/common_evaluate.py) |

### User and administrator access

| User workspace | Additional administrator capabilities |
| --- | --- |
| Upload PNG, JPG or JPEG images | Create accounts and edit display names |
| Select an enabled architecture | Assign User/Admin roles and deactivate/reactivate accounts |
| Generate, review and download reports | Reset passwords, unlock accounts and revoke sessions |
| View baseline similarity results | Enable/disable models and inspect checkpoint availability |
| Use the shared GPU connection or a personal Kaggle connection | Configure the shared GPU connection and review activity logs |

The backend checks permissions for protected operations. Account deactivation preserves the account and revokes its sessions. Personal GPU credentials are request-scoped and do not overwrite shared settings. See the [administrator guide](docs/ADMIN_PANEL_GUIDE.txt) for page-by-page instructions.

### Inference request lifecycle

1. **Authenticate:** confirm that the session and account are active and the selected model is enabled.
2. **Validate:** decode the image and check any required GPU connection details.
3. **Acquire the inference lock:** allow one active request within the running application process.
4. **Prepare resources:** release unused model caches and apply configured RAM checks where required.
5. **Execute:** run the selected CPU backend or submit the image to the Kaggle service.
6. **Return and record:** check session validity again, present the result, and record request status and duration.

Report models return text; the original baseline returns ranked image–text similarity scores. The lock is process-local, not a distributed job queue.

## Preprocessing framework

![Five-stage IU X-ray preprocessing framework: dataset construction, exploratory analysis, text processing, quality-aware enhancement and chest-region extraction](docs/diagrams/iu_xray_preprocessing_framework.png)

*Figure 1. Image–report preparation before label construction, dataset splitting and model training.*

| Stage | Main operations | Output |
| --- | --- | --- |
| **1 · Dataset construction** | Parse IU X-ray XML reports, pair reports with images, and check integrity | Clean master table |
| **2 · Exploratory analysis** | Examine report content, label frequencies, image quality and image–report relationships | Dataset profile and quality summaries |
| **3 · Text preprocessing** | Combine Findings and Impression; clean text while preserving clinical terms and negation | Clean report text |
| **4 · Quality-aware enhancement** | Assess image quality, apply selected enhancements when needed, and standardize image format | Prepared X-ray images |
| **5 · Chest-region extraction** | Use thresholding and morphology to reduce borders/background and retain the chest region | Chest-focused images |

The framework is implemented in the [preprocessing notebook](notebooks/preprocessing/01_iu_xray_preprocessing_pipeline.ipynb). The [second notebook](notebooks/preprocessing/02_iu_xray_label_mapping_and_dataset_split.ipynb) constructs label mappings and performs the **70% / 10% / 20% train–development–test split** using report groups so related views are kept together.

ROI extraction is classical chest-region cropping, not a trained lung-segmentation model. The figure summarizes processing steps; it does not demonstrate a measured clinical benefit. The website uses model-specific inference preprocessing and does not reproduce every offline enhancement experiment.

## Data and storage design

### Research data

| Data layer | Contents | Role |
| --- | --- | --- |
| Source data | X-ray images and XML reports | Original image–report pairs |
| Master records | Report identifiers, image paths, view information, report text and MeSH labels | Traceable linkage between images and clinical descriptions |
| Prepared images and text | Processed images, combined/cleaned reports and quality summaries | Inputs to research experiments |
| Model-ready splits | `train.csv`, `dev.csv`, `test.csv`, group mappings and label vocabulary/index files | Consistent data partitions and training targets |
| Evaluation artifacts | Protocol, metrics, numeric per-report scores and diagnostic summaries | Comparison of saved model predictions |

Training uses paired images and reference reports. Website users supply only an image for inference. Preserve the original split manifests when reproducing the reported benchmark; regenerating data with different package versions may change outputs.

### Application database

SQLite is stored at `data/cxr.sqlite3` by default. `CXR_DATABASE_PATH` can select another database path.

| Table | Stored information | Purpose |
| --- | --- | --- |
| `users` | Account identity, password-verification data, role, active status and lockout state | Authentication and account access |
| `sessions` | Hashed token, user ID and expiry | Revocable authenticated sessions |
| `model_settings` | Model name and enabled flag | Available architecture choices |
| `app_settings` | Shared application settings | Shared GPU connection configuration |
| `admin_audit` | Actor, action, target and timestamp | Administrative change history |
| `inference_events` | User, model, status, duration and error summary | Request monitoring |

Passwords use salted PBKDF2-HMAC-SHA256; stored session tokens are hashed. Shared GPU passwords use Windows DPAPI. Images and generated report text are not retained as permanent patient records in these tables. The bridge removes its local temporary image directory after a remote request; this does not define retention on the remote service.

## Model configurations

The website offers **eight report-generation architectures plus one pretrained similarity baseline**. Seven report models use the local CPU path; the hybrid uses the remote Kaggle GPU path.

| # | Report-generation architecture | Website inference | Training notebook |
| :---: | --- | --- | --- |
| 1 | BioMedCLIP + DistilGPT2 | Local CPU | [Open notebook](notebooks/training/01_biomedclip_distilgpt2_training.ipynb) |
| 2 | BioMedCLIP + Qwen-3B | Local CPU | [Open notebook](notebooks/training/02_biomedclip_qwen3b_training.ipynb) |
| 3 | ConvNeXtV2 + Qwen-3B | Local CPU | [Open notebook](notebooks/training/03_convnextv2_qwen3b_training.ipynb) |
| 4 | **ConvNeXtV2 + MaxViT + Qwen-3B** | **Kaggle GPU** | [Open notebook](notebooks/training/04_convnextv2_maxvit_qwen3b_hybrid_training.ipynb) |
| 5 | ResNet50 + Qwen-3B | Local CPU | [Open notebook](notebooks/training/05_resnet50_qwen3b_training.ipynb) |
| 6 | DenseNet121 + Qwen-3B | Local CPU | [Open notebook](notebooks/training/06_densenet121_qwen3b_training.ipynb) |
| 7 | Swin-Tiny + Qwen-3B | Local CPU | [Open notebook](notebooks/training/07_swintiny_qwen3b_training.ipynb) |
| 8 | BioViL-T + Qwen-3B | Local CPU | [Open notebook](notebooks/training/08_biovilt_qwen3b_training.ipynb) |

**Qwen-3B** is the display name used throughout the application; exact pretrained model identifiers and training settings are specified in each notebook. Notebook numbers identify configurations, not a sequence in which all models must be trained.

The website's **BioMedCLIP + PubMedBERT Original Baseline** ranks fixed candidate descriptions using cosine similarity. It does not generate a free-text report. The separate [cross-attention baseline experiment](notebooks/baseline/biomedclip_pubmedbert_distilgpt2_baseline_experiment.ipynb) uses a 500-sample debug subset and is not a ninth configuration in the eight-model benchmark.

## Repository structure

```text
CXR-Intelligence/
├── app.py                         # Streamlit entry point
├── app_pages/                     # Research workspace and Admin pages
├── backend/                       # Authentication, routing and model backends
├── capstone_biovil_image/          # BioViL-T support code and upstream license
├── notebooks/
│   ├── preprocessing/             # 2 data preparation and split notebooks
│   ├── training/                  # 8 report-generation training notebooks
│   ├── baseline/                  # 1 original research baseline experiment
│   └── inference/                 # 6 serving, demonstration and test notebooks
├── evaluation/                    # Scoring tools, protocol and recorded results
├── docs/
│   ├── diagrams/                  # Preprocessing framework
│   └── ADMIN_PANEL_GUIDE.txt
├── scripts/                       # Admin setup, checkpoint and evaluation tools
├── tests/                         # Automated checks
├── .streamlit/config.toml         # Interface configuration
├── requirements.txt               # Website dependencies
├── requirements-preprocessing.txt # Separate preprocessing dependencies
└── RUN_APP.bat                    # Windows application launcher
```

Runtime directories such as `models/`, `data/`, `uploads/` and local environments are excluded from Git. Downloading this repository provides source code and documentation; it does not provide trained weights or the raw dataset.

## Getting started

### 1 · Install the Windows application

Use **Python 3.12**, Git and PowerShell. Run these commands from the directory where you want the project:

```powershell
git clone https://github.com/Nafizmahbub/CXR-Intelligence.git
cd CXR-Intelligence

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` records direct dependencies from the working Windows installation. A fresh installation with these dependencies has not been independently validated. Shared-secret storage uses Windows DPAPI, so other operating systems require adaptation and testing.

### 2 · Create the first administrator

```powershell
.\.venv\Scripts\python.exe scripts/create_admin.py
```

Enter a username, display name and password when prompted. The password is hidden during entry. This command only initializes an empty account database and refuses to replace existing accounts. No default account or password is distributed.

### 3 · Start the website

```powershell
.\RUN_APP.bat
```

Open the address shown in the terminal, normally `http://localhost:8501`. Sign in, create other accounts through **Users & sessions**, and open **Research workspace** to begin. Complete the checkpoint or GPU setup below before generating reports.

### 4 · Provide model checkpoints

Local inference requires the complete trained export, including the tokenizer and configuration files expected by its loader.

<details>
<summary><strong>Checkpoint folder mapping</strong></summary>

| Architecture | Expected path under local `models/` |
| --- | --- |
| BioMedCLIP + DistilGPT2 | `BioMedCLIP_DistilGPT2/best_model.pt` |
| BioMedCLIP + Qwen-3B | `BioMedCLIP_Qwen3B/best/` |
| ConvNeXtV2 + Qwen-3B | `ConvNeXtV2_Qwen3B/best/` |
| ConvNeXtV2 + MaxViT + Qwen-3B | `ConvNeXtV2_MaxViT_Qwen3B/best_checkpoint/` — local export/checking location; website inference is remote |
| ResNet50 + Qwen-3B | `ResNet50_Qwen3B/best/` |
| DenseNet121 + Qwen-3B | `DenseNet121_Best_Inferenc/` |
| Swin-Tiny + Qwen-3B | `SwinTiny_Qwen3B/best/` |
| BioViL-T + Qwen-3B | `BioViLT_Qwen3B/best/` |

The Admin **Models** page checks required-file presence without loading weights. This does not guarantee sufficient RAM or successful inference. Base pretrained models may download on first use. Trained project weights are not distributed through a public artifact link in this repository.

</details>

### 5 · Connect the hybrid GPU service

1. Open the [live GPU inference notebook](notebooks/inference/CXR_Model3_Live_GPU_Kaggle.ipynb) in Kaggle, attach the trained hybrid export and enable GPU acceleration.
2. Review its input paths and setup cells, then initialize the models and authenticated Gradio service.
3. Copy the active HTTPS session URL and session password.
4. Save them in the Admin **GPU connection** page, or select **Use my own Kaggle connection** in the user workspace.
5. Keep the notebook, public tunnel and internet connection active throughout inference.

The bridge accepts supported Gradio/ngrok URL formats. Use the **Gradio session password**, not an ngrok authtoken. A valid URL format or successful connection check does not establish that a complete model inference will succeed.

## Website user manual

**Sign in → Upload X-ray → Select model → Generate → Review → Download**

1. Sign in with an active account.
2. Upload a chest X-ray in PNG, JPG or JPEG format and review its preview.
3. Choose one enabled architecture. For hybrid inference, select the shared or personal GPU connection.
4. Click **Generate AI Report** and wait for processing to finish.
5. Review the generated report and download it as `.txt`. For the original baseline, review the ranked candidate-description table.
6. Upload another image, choose another model, or sign out.

Missing inputs, unavailable checkpoints, insufficient memory, connection failures and concurrent requests produce feedback in the interface. The first request or a model switch can take longer because weights must be loaded.

## Research workflow

### Prepare the dataset

Use a separate environment to keep preprocessing dependencies separate from the website:

```powershell
py -3.12 -m venv .prepvenv
.\.prepvenv\Scripts\python.exe -m pip install -r requirements-preprocessing.txt
$env:CXR_DATA_ROOT = 'D:\Datasets\IU_Xray_Pipeline'
.\.prepvenv\Scripts\python.exe -m jupyterlab
```

Replace the example path with your own writable dataset root. Obtain the IU X-ray/OpenI images and XML reports from the original dataset distribution and follow its access conditions and attribution requirements.

```text
<CXR_DATA_ROOT>/
├── data/raw/
│   ├── NLMCXR_png/                 # Source X-ray PNG files
│   └── NLMCXR_reports/             # XML files, or ecgen-radiology/ with XML files
├── data/processed/                 # Generated master tables and stage summaries
│   └── model_ready/                # Generated split and label files
└── images/
    └── roi_images/                 # Generated chest-focused images
```

1. Run [01 · Preprocessing](notebooks/preprocessing/01_iu_xray_preprocessing_pipeline.ipynb) in order.
2. Run [02 · Label mapping and split](notebooks/preprocessing/02_iu_xray_label_mapping_and_dataset_split.ipynb) with the same `CXR_DATA_ROOT`.
3. Attach the processed tree to Kaggle while preserving `data/processed/model_ready/` and `images/roi_images/`.
4. Select a training notebook, review its dataset/checkpoint paths and run the intended experiment.
5. Save model exports, tokenizer/configuration files, prediction CSVs and logs before the Kaggle session ends.

<details>
<summary><strong>Training environment and reproducibility notes</strong></summary>

- Keep Kaggle's CUDA-compatible PyTorch. Do not install the website's CPU environment into a GPU training session.
- Review each notebook's dependency cells and restart the kernel when required.
- In training notebooks 01–04 and the baseline notebook, update `DATA_ROOT`, `BASE_DIR` or `BASE` to the mounted input location. For notebooks 05–08, check data-root discovery, `RUN` and `RESUME_DIR`.
- Some notebooks contain successive experiment, recovery or export cells. Select the intended run; unattended **Run All** is not guaranteed.
- Published notebooks have cleared outputs and execution counts. Full training has not been rerun as part of repository publication.
- Historical split manifests, raw data and trained checkpoint downloads are not bundled. Exact benchmark reproduction requires the original artifacts and compatible environments.

</details>

## Evaluation

The common evaluator scores **eight saved prediction exports on the same 765 report IDs**. It compares existing configurations; it does not retrain models or generate new predictions.

| Metric family | What is compared |
| --- | --- |
| BLEU-1 to BLEU-4 | Cumulative corpus-level n-gram overlap with reference reports |
| METEOR | Per-report word alignment with stemming and synonym matching |
| ROUGE-1 / ROUGE-2 / ROUGE-L | Unigram, bigram and longest-common-subsequence overlap, reported as mean F1 |
| CIDEr | TF-IDF-weighted n-gram similarity using the implementation specified in the protocol |
| Diversity and available image-sensitivity probes | Repeated outputs and response changes under image-feature interventions |

**Recorded findings:** the hybrid configuration leads the reported BLEU, METEOR and ROUGE metrics, while BioMedCLIP + DistilGPT2 has the highest CIDEr score. Repeated outputs remain a significant limitation, including configurations with only one unique normalized test report. Generation settings and image-view policies differ across runs, so these results do not isolate architecture effects or establish clinical accuracy.

[Full results](evaluation/common_results_20261115/comparison.csv) · [Scoring protocol](evaluation/common_results_20261115/protocol.json) · [Findings and limitations](evaluation/common_results_20261115/FINDINGS.md)

<details>
<summary><strong>Run the common evaluator</strong></summary>

Provide your prediction exports and test manifests at the locations specified by `MODELS` in [`evaluation/common_evaluate.py`](evaluation/common_evaluate.py). Reference reports and prediction text are not bundled with the repository; recorded metrics and numeric per-report scores are included.

```powershell
py -3.12 -m venv .evalvenv
.\.evalvenv\Scripts\python.exe -m pip install -r evaluation/requirements_common_eval.txt
.\.evalvenv\Scripts\python.exe -m nltk.downloader -d evaluation/nltk_data wordnet omw-1.4
.\.evalvenv\Scripts\python.exe evaluation/common_evaluate.py --output evaluation/common_results_reproduced
```

Use a new output directory to preserve the recorded benchmark. Consult its protocol for normalization, metric implementations and generation-setting differences.

</details>

## Scope and limitations

- **Compute:** local RAM and CPU capacity limit which models can load and how quickly they respond.
- **Remote availability:** hybrid inference requires a running Kaggle session and a working authenticated tunnel.
- **Reproducibility:** source code and recorded evidence are available; raw datasets, historical manifests and trained weights require separate access.
- **Clinical reliability:** generated text and reference-overlap scores require further clinical and image-grounding evaluation.
- **Application scope:** permanent patient-report history, clinical review workflows, DICOM/PACS integration and web-based model training are not implemented.

## Repository contents and attribution

This public repository includes source code, **17 notebooks**, tests, setup instructions, the preprocessing framework and evaluation evidence. Credentials, account databases, model weights, raw/generated datasets, demo X-rays, environments and private archives are excluded through [`.gitignore`](.gitignore).

IU X-ray/OpenI data, pretrained models and external libraries remain subject to their respective licenses and terms. The bundled BioViL-T support code retains its [upstream license](capstone_biovil_image/LICENSE). This repository does not grant rights to redistribute third-party datasets or model weights.

**Appendix C source repository:** [github.com/Nafizmahbub/CXR-Intelligence](https://github.com/Nafizmahbub/CXR-Intelligence)

The user manual, architecture, data/storage design and preprocessing figure above provide the supporting implementation documentation for the project.
