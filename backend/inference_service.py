"""Authenticated, logged entry point used by the research workspace."""
import importlib
import time
from backend import accounts, admin_service
from backend.model_memory import inference_session
from backend.model_catalog import MODELS, HYBRID

GENERATORS = {
    MODELS[0]: ('backend.biomedclip_pubmedbert_baseline', 'rank_biomedclip_descriptions'),
    MODELS[1]: ('backend.biomedclip_distilgpt2', 'generate_biomedclip_report'),
    MODELS[2]: ('backend.biomedclip_qwen3b', 'generate_biomedclip_qwen3b_report'),
    MODELS[3]: ('backend.convnextv2_qwen3b', 'generate_convnextv2_qwen3b_report'),
    MODELS[5]: ('backend.resnet50_qwen3b', 'generate_resnet50_qwen3b_report'),
    MODELS[6]: ('backend.report_generator', 'generate_report'),
    MODELS[7]: ('backend.swin_tiny_qwen3b', 'generate_swin_tiny_qwen3b_report'),
    MODELS[8]: ('backend.biovilt_qwen3b', 'generate_biovilt_qwen3b_report'),
}


def run(token, model, image, *, gpu_connection=None):
    event_id = admin_service.start_inference(token, model)
    started = time.perf_counter()
    error = None
    try:
        if model == HYBRID:
            if gpu_connection is None:
                url, password = admin_service.gpu_credentials(token)
            else:
                # Request-scoped credentials; never write user overrides to shared settings.
                from backend.model3_kaggle_live_bridge import URL_RE
                if (not isinstance(gpu_connection, (tuple, list)) or len(gpu_connection) != 2
                        or not all(isinstance(value, str) for value in gpu_connection)):
                    raise ValueError('Enter your Kaggle GPU session URL and password.')
                url, password = (value.strip() for value in gpu_connection)
                if len(url) > 256 or not URL_RE.fullmatch(url):
                    raise ValueError('Enter your HTTPS Gradio or ngrok GPU session URL.')
                if not password or len(password) > 1024:
                    raise ValueError('Enter your Kaggle GPU session password.')
                url = url.rstrip('/')
        with inference_session(model):
            if not accounts.current_user(token):
                raise PermissionError('Your session has ended. Please sign in again.')
            if model == HYBRID:
                from backend.model3_kaggle_live_bridge import generate_remote_model3_report
                try:
                    result = generate_remote_model3_report(image.copy(), url, password)
                except Exception as exc:
                    if gpu_connection is not None:
                        raise RuntimeError('Kaggle GPU inference failed. Check your session URL, password and running notebook.') from exc
                    raise RuntimeError('Kaggle GPU inference failed. Ask an administrator to check the shared connection, or use your own Kaggle connection.') from exc
            else:
                module, function = GENERATORS[model]
                result = getattr(importlib.import_module(module), function)(image.copy())
            if model != MODELS[0] and (not isinstance(result, str) or not result.strip()):
                raise RuntimeError('The model generated an empty report.')
        # A revoked session may finish computation, but must not receive protected results.
        if not accounts.current_user(token):
            raise PermissionError('Your session has ended. Please sign in again.')
        return result
    except BaseException as exc:
        error = exc
        raise
    finally:
        admin_service.finish_inference(event_id, time.perf_counter() - started, error)
