import streamlit as st
from PIL import Image
from backend.ranking import model_label
from backend.comparison import load_comparison, top_three_labels
from backend import accounts, admin_service
from backend.model_catalog import MODELS
from backend.inference_service import run as run_inference
token = st.session_state.get('login_token')
if not accounts.current_user(token):
    st.error('Please sign in again.')
    st.stop()

# ==========================================
# 2. MODEL LIST
# ==========================================

available_models = admin_service.enabled_models(token)
comparison_rows, comparison_error = load_comparison(MODELS)
model_ranks = top_three_labels(comparison_rows, basis="BLEU-4")


def clear_image_results():
    for key in ('reports_by_model', 'errors_by_model', 'baseline_by_model'):
        st.session_state[key] = {}
    st.session_state.generated_report = ''
    st.session_state.generation_error = ''

if "generated_report" not in st.session_state:
    st.session_state.generated_report = ""

if "generation_error" not in st.session_state:
    st.session_state.generation_error = ""
# ==========================================
# 3. LIGHT / DARK MODE SELECTOR
# ==========================================

_, top_right = st.columns([3, 1])

with top_right:
    theme_mode = st.radio(
        "Appearance",
        ["☀️ Light Mode", "🌙 Dark Mode"],
        horizontal=True,
        index=0,
        key="appearance_mode"
    )

# ==========================================
# 4. THEME COLORS
# ==========================================

if theme_mode == "🌙 Dark Mode":

    theme_css = """
    :root {
        --app-bg: #0B1220;
        --card-bg: #172338;
        --text-color: #E5ECF5;
        --heading-color: #F8FAFC;
        --border-color: #334155;
        --muted-color: #A8B6C9;
    }
    """

else:

    theme_css = """
    :root {
        --app-bg: #F5F7FB;
        --card-bg: #FFFFFF;
        --text-color: #263B59;
        --heading-color: #14243D;
        --border-color: #DCE4ED;
        --muted-color: #64748B;
    }
    """

# ==========================================
# 5. COMMON CSS
# ==========================================

common_css = """
/* Hide Streamlit's own local-only Deploy developer button. */
.stAppDeployButton,
[data-testid="stAppDeployButton"] {
    display: none !important;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: var(--app-bg) !important;
    color: var(--text-color) !important;
}

.block-container {
    max-width: 1450px !important;
    padding: 4rem 3rem 3rem !important;
}

/* Headings */

h1, h2, h3 {
    color: var(--heading-color) !important;
}

h1 {
    font-size: 40px !important;
    font-weight: 750 !important;
}

h2 {
    font-size: 30px !important;
}

h3 {
    font-size: 25px !important;
}

/* Normal text */

.stMarkdown p,
.stText,
.stRadio label,
[data-testid="stWidgetLabel"] p {
    color: var(--text-color) !important;
    font-size: 17px !important;
    line-height: 1.7 !important;
}

/* Section titles */

.section-title {
    font-size: 25px !important;
    font-weight: 750 !important;
    color: var(--heading-color) !important;
    margin: 22px 0 16px 0 !important;
}

/* Hero */

.hero {
    background: linear-gradient(
        120deg,
        #14243D,
        #294B78
    );
    padding: 38px;
    border-radius: 18px;
    margin: 15px 0 30px 0;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 40px !important;
}

.hero p {
    color: #E5EDF8 !important;
    font-size: 17px !important;
}

.hero-subtitle {
    color: #CBD9EA !important;
    font-size: 15px !important;
}

/* Upload area */

[data-testid="stFileUploader"] {
    background: var(--card-bg) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 14px !important;
    padding: 18px !important;
}

[data-testid="stFileUploader"] * {
    color: var(--text-color) !important;
    font-size: 16px !important;
}

/* Select boxes */

[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div {
    background: var(--card-bg) !important;
    color: var(--text-color) !important;
    border-color: var(--border-color) !important;
}

[data-baseweb="popover"],
[data-baseweb="menu"] {
    background: var(--card-bg) !important;
}

[data-baseweb="option"] {
    color: var(--text-color) !important;
}

/* Buttons */

.stButton > button {
    min-height: 54px !important;
    font-size: 18px !important;
    font-weight: 700 !important;
    border-radius: 11px !important;
}

/* Alerts */

[data-testid="stAlert"] {
    background: var(--card-bg) !important;
    border: 1px solid var(--border-color) !important;
    color: var(--text-color) !important;
}

[data-testid="stAlert"] p {
    color: var(--text-color) !important;
    font-size: 16px !important;
}

/* Captions */

[data-testid="stCaptionContainer"] {
    color: var(--muted-color) !important;
    font-size: 14px !important;
}

/* Divider */

hr {
    border-color: var(--border-color) !important;
}

/* Report panel */

.report-panel {
    background: var(--card-bg);
    border: 1px solid var(--border-color);
    border-radius: 14px;
    padding: 32px;
    color: var(--text-color);
    min-height: 260px;
    overflow-wrap: anywhere;
}

.report-panel .report-model {
    color: var(--muted-color) !important;
    font-size: 14px !important;
    font-weight: 500;
    margin-bottom: 18px;
}

.report-panel .report-text {
    color: var(--heading-color) !important;
    font-size: 23px !important;
    line-height: 1.85 !important;
    white-space: pre-wrap;
    font-weight: 500;
}

.st-key-download_report button,
.st-key-logout button {
    background: var(--card-bg) !important;
    color: var(--text-color) !important;
    border: 1px solid var(--border-color) !important;
}

.st-key-generate_report button {
    background: #2563EB !important;
    color: #FFFFFF !important;
}

.st-key-generate_report button p {
    color: #FFFFFF !important;
}


/* Keep the baseline table readable with the app's appearance selector. */
.st-key-baseline_results table {
    width: 100%;
    background-color: var(--card-bg) !important;
    color: var(--text-color) !important;
    border-collapse: collapse;
}
.st-key-baseline_results th,
.st-key-baseline_results td {
    color: var(--text-color) !important;
    background-color: var(--card-bg) !important;
    border: 1px solid var(--border-color) !important;
    padding: 12px 16px !important;
    font-size: 17px !important;
    line-height: 1.65 !important;
}
.st-key-baseline_results thead th {
    background-color: var(--app-bg) !important;
    color: var(--heading-color) !important;
    font-weight: 700 !important;
}
.st-key-baseline_results th *,
.st-key-baseline_results td * {
    color: inherit !important;
}
.st-key-baseline_results tbody tr:nth-child(even) td {
    background-color: var(--app-bg) !important;
}

/* ===== DARK MODE VISIBILITY FIX ===== */

/* Streamlit top toolbar */
header[data-testid="stHeader"] {
    background: var(--app-bg) !important;
}

[data-testid="stToolbar"] {
    background: transparent !important;
}

[data-testid="stToolbar"] button,
[data-testid="stToolbar"] svg,
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] svg,
[data-testid="stAppDeployButton"] {
    color: var(--text-color) !important;
    fill: var(--text-color) !important;
}

[data-testid="stToolbar"] button:hover {
    background: var(--card-bg) !important;
}

/* Upload dropzone */
[data-testid="stFileUploaderDropzone"] {
    background: var(--card-bg) !important;
    border: 1px dashed var(--border-color) !important;
}

[data-testid="stFileUploaderDropzone"] * {
    color: var(--text-color) !important;
    opacity: 1 !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: var(--app-bg) !important;
    color: var(--text-color) !important;
    border: 1px solid var(--border-color) !important;
}

/* Info and warning messages */
[data-testid="stAlert"],
[data-testid="stAlert"] > div {
    background: var(--card-bg) !important;
    color: var(--text-color) !important;
    border-color: var(--border-color) !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: var(--text-color) !important;
}

/* Dropdown */
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background: var(--card-bg) !important;
    color: var(--text-color) !important;
    border-color: var(--border-color) !important;
}

[data-testid="stSelectbox"] svg {
    fill: var(--text-color) !important;
}

/* Radio labels */
[data-testid="stRadio"] label,
[data-testid="stRadio"] label p {
    color: var(--text-color) !important;
}

"""

# Apply CSS

st.markdown(
    "<style>" + theme_css + common_css + "</style>",
    unsafe_allow_html=True
)

# ==========================================
# 6. HERO HEADER
# ==========================================

st.markdown(
    """
    <div class="hero">
        <h1>🩻 CXR Intelligence</h1>
        <p>
            Multimodal Chest X-ray Analysis
            & AI Report Generation
        </p>
        <div class="hero-subtitle">
            An integrated research platform
            with eight report-generation architectures and an original baseline.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# ==========================================
# 7. MAIN LAYOUT
# ==========================================

left, right = st.columns(
    [1.1, 0.9],
    gap="large"
)

uploaded_file = None
image_valid = False

# ==========================================
# 8. X-RAY UPLOAD
# ==========================================

with left:

    st.markdown(
        '<div class="section-title">'
        '01. Upload Chest X-ray'
        '</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose a chest X-ray image",
        type=["png", "jpg", "jpeg"],
        help="Supported formats: PNG, JPG and JPEG",
        key="xray_upload",
        on_change=clear_image_results,
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("RGB")

            image_valid = True

            st.image(
                image,
                caption="Uploaded Chest X-ray",
                width="stretch",
                alt="Uploaded chest X-ray",
            )

            st.success("Image uploaded successfully.")

        except Exception:
            st.error("Unable to read this image file.")

    else:

        st.info("Upload an X-ray image to begin.")

# ==========================================
# 9. MODEL SELECTION
# ==========================================

with right:

    st.markdown(
        '<div class="section-title">'
        '02. Analysis Settings'
        '</div>',
        unsafe_allow_html=True
    )

       # CXR_SINGLE_MODEL_ONLY_UI_V1: one model at a time
    selected_model = st.selectbox(
        "Select AI architecture",
        available_models,
        format_func=lambda name: model_label(name, model_ranks),
        index=None,
        placeholder="Choose an AI Model",
        key="selected_architecture",
    )

    if selected_model is not None and selected_model not in available_models:
        st.error("Please select an available architecture.")
        st.stop()

    if comparison_error:
        st.caption(comparison_error)

    selected_models = [selected_model] if selected_model else []

    st.markdown("---")

    st.markdown("**Selected architecture**")

    for model in selected_models:
        st.markdown(f"✓ {model_label(model, model_ranks)}")

    if "ConvNeXtV2 + MaxViT + Qwen-3B" in selected_models:
        st.caption("Hybrid inference runs on the connected Kaggle GPU service.")
        shared_gpu_configured = admin_service.gpu_status(token)['configured']
        use_personal_gpu = st.toggle(
            "Use my own Kaggle connection",
            value=not shared_gpu_configured,
            key="model3_use_personal_gpu",
            persist_state="session",
            on_change=clear_image_results,
            help="Use your own running Kaggle session for this browser session only.",
        )
        if use_personal_gpu:
            st.text_input(
                "GPU session URL", placeholder="https://your-session.gradio.live",
                key="model3_gpu_url", max_chars=256, persist_state="session",
                on_change=clear_image_results,
            )
            st.text_input(
                "GPU session password", type="password",
                key="model3_gpu_password", max_chars=1024, persist_state="session",
                on_change=clear_image_results,
                help="Use the session password printed by the Kaggle notebook.",
            )
            st.caption("Used only for your session. Other users' connections are unchanged.")
        elif shared_gpu_configured:
            st.info("Using the GPU connection configured by the administrator.")
        else:
            st.warning("No shared GPU connection is configured. Turn on 'Use my own Kaggle connection' and enter your URL and password.")
    else:
        st.caption("Runs one model at a time.")
    if not available_models:
        st.info("No models are currently enabled. Contact an administrator.")

# ==========================================
# 10. GENERATE REPORT
# CXR_SECOND_MODEL_PATCH_V1
# ==========================================

from pathlib import Path
from html import escape

if "reports_by_model" not in st.session_state:
    st.session_state.reports_by_model = {}
if "errors_by_model" not in st.session_state:
    st.session_state.errors_by_model = {}
if "baseline_by_model" not in st.session_state:
    st.session_state.baseline_by_model = {}

# Execute only the model selected by the user. Model 3 goes to the free GPU
# service; all other working models continue using their original backend.
_MODEL3_NAME = "ConvNeXtV2 + MaxViT + Qwen-3B"

st.divider()
st.markdown(
    '<div class="section-title">03. Generate Report</div>',
    unsafe_allow_html=True,
)

if st.button("Generate AI Report", type="primary", width="stretch", key="generate_report"):
    st.session_state.reports_by_model = {}
    st.session_state.errors_by_model = {}
    st.session_state.baseline_by_model = {}
    st.session_state.generated_report = ""
    st.session_state.generation_error = ""

    if uploaded_file is None:
        st.error("Please upload a chest X-ray first.")
    elif not image_valid:
        st.error("Please upload a valid X-ray image.")
    elif not selected_models:
        st.error("Please select at least one model.")
    else:
        for chosen_model in selected_models:
            try:
                with st.spinner(f"Processing with {chosen_model}..."):
                    gpu_connection = None
                    if chosen_model == _MODEL3_NAME and st.session_state.get("model3_use_personal_gpu"):
                        gpu_connection = (
                            st.session_state.get("model3_gpu_url", ""),
                            st.session_state.get("model3_gpu_password", ""),
                        )
                    result = run_inference(token, chosen_model, image, gpu_connection=gpu_connection)
                if chosen_model == MODELS[0]:
                    st.session_state.baseline_by_model[chosen_model] = result
                else:
                    st.session_state.reports_by_model[chosen_model] = result.strip()
            except Exception as exc:
                st.session_state.errors_by_model[chosen_model] = str(exc)
        if not accounts.current_user(token):
            st.session_state.clear()
            st.rerun()

# ==========================================
# 11. ANALYSIS RESULTS
# ==========================================

st.divider()
st.markdown(
    '<div class="section-title">04. Analysis Results</div>',
    unsafe_allow_html=True,
)

visible_baselines = {
    name: rows for name, rows in st.session_state.baseline_by_model.items()
    if name in selected_models
}

visible_reports = {
    name: report for name, report in st.session_state.reports_by_model.items()
    if name in selected_models
}
visible_errors = {
    name: error for name, error in st.session_state.errors_by_model.items()
    if name in selected_models
}

if visible_reports:
    for model_name, report in visible_reports.items():
        safe_name = escape(model_label(model_name, model_ranks))
        safe_report = escape(report).replace("\n", "<br>")
        st.markdown(
            f'<section class="report-panel" aria-label="Generated report">'
            f'<div class="report-model">{safe_name}</div>'
            f'<div class="report-text">{safe_report}</div></section>',
            unsafe_allow_html=True,
        )
    combined = "\n\n".join(
        f"MODEL: {name}\n{report}" for name, report in visible_reports.items()
    )
    st.download_button(
        "Download generated report(s)",
        data=combined,
        file_name="cxr_intelligence_reports.txt",
        mime="text/plain",
        key="download_report",
    )
for model_name, baseline_rows in visible_baselines.items():
    st.markdown(
        f'<div class="report-panel"><h3>{escape(model_name)}</h3>'
        '<p><b>Original pretrained model — zero-shot image–text similarity.</b></p>'
        '<p>Scores are cosine similarities between the uploaded X-ray and a fixed set of '
        'example clinical descriptions. They are NOT disease probabilities, diagnoses, '
        'or generated radiology reports. Higher values mean a closer relative match '
        'within this candidate list.</p></div>',
        unsafe_allow_html=True,
    )
    with st.container(key="baseline_results"):
        st.table([
            {"Rank": rank, "Candidate description": item["label"],
             "Cosine similarity": f'{item["score"]:.4f}'}
            for rank, item in enumerate(baseline_rows, start=1)
        ], hide_index=True, alt="Baseline candidate descriptions ranked by cosine similarity")

for model_name, message in visible_errors.items():
    st.warning(f"{model_name}: {message}")
if not visible_reports and not visible_errors and not visible_baselines:
    st.markdown(
        '<div class="report-panel"><h3>AI-Generated Radiology Report</h3>'
        '<p>Upload an X-ray, select a model and click Generate AI Report.</p></div>',
        unsafe_allow_html=True,
    )

# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:20px;">
        <b>CXR Intelligence</b>
        <p>
            AI-assisted research demonstration platform
        </p>
     
    </div>
    """,
    unsafe_allow_html=True
)
