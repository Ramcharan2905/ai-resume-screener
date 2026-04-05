"""
Shared LLM invocation layer for extraction and RAG modules.

Supported backends:
- `local`: Hugging Face seq2seq model loaded in-process.
- `gemini`: Google Gemini via API key from config.
- `auto`: try Gemini first, then fallback to local.
- `none`: disable LLM calls and return empty output.

This module centralises retry/fallback behaviour so business logic code can
remain simple and call `invoke_prompt(...)` consistently.
"""
from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Optional

from utils.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    LLM_BACKEND,
    LOCAL_LLM_MODEL,
    LOCAL_LLM_MAX_NEW_TOKENS,
)

_local_lock = threading.Lock()
_local_model = None
_local_tokenizer = None
_local_model_name = ""
_local_llm_failed = False

_gemini_model = None
_gemini_ready = False
_DEBUG_LLM = str(os.getenv("DEBUG_LLM", "0")).lower() in {"1", "true", "yes"}


def _load_local_llm():
    """
    Lazily load and cache the local text-generation model/tokenizer.

    Startup strategy:
    - Load only the configured local model (`LOCAL_LLM_MODEL`).
    - Cache both success and failure to avoid repeated heavy load attempts.
    """
    global _local_model, _local_tokenizer, _local_model_name, _local_llm_failed
    if _local_model is not None and _local_tokenizer is not None:
        return _local_model, _local_tokenizer
    if _local_llm_failed:
        return None, None
    with _local_lock:
        if _local_model is not None and _local_tokenizer is not None:
            return _local_model, _local_tokenizer
        if _local_llm_failed:
            return None, None
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            model_name = (LOCAL_LLM_MODEL or "").strip()
            if not model_name:
                _local_llm_failed = True
                return None, None
            # Avoid accidental network downloads: require a local path.
            if not Path(model_name).exists():
                _local_llm_failed = True
                return None, None

            tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name, local_files_only=True)
            _local_model = model
            _local_tokenizer = tokenizer
            _local_model_name = model_name
            return _local_model, _local_tokenizer
        except Exception as e:
            _local_llm_failed = True
            return None, None
def _load_gemini_model():
    """
    Lazy initialize Gemini SDK, supporting both new and legacy endpoints.
    Retries SDK initialisation on startup as needed.
    """
    global _gemini_model, _gemini_ready

    if _gemini_ready:
        return _gemini_model

    from utils.config import GEMINI_API_KEY, GEMINI_MODEL
    import logging
    logger = logging.getLogger(__name__)

    if not GEMINI_API_KEY:
        _gemini_ready = True
        return None

    try:
        from google import genai
        client = genai.Client(api_key=GEMINI_API_KEY)
        _gemini_model = ("new", client)
        _gemini_ready = True
        logger.info("Initialized Gemini with google-genai SDK.")
        return _gemini_model
    except ImportError:
        pass

    try:
        import google.generativeai as genai_old
        genai_old.configure(api_key=GEMINI_API_KEY)
        _gemini_model = ("old", genai_old.GenerativeModel(GEMINI_MODEL))
        _gemini_ready = True
        logger.info("Initialized Gemini with legacy google.generativeai SDK.")
        return _gemini_model
    except Exception as e:
        logger.error(f"Failed to initialize any Gemini SDK: {e}")
        _gemini_ready = True
        _gemini_model = None
        return None


def invoke_local_prompt(prompt: str, max_new_tokens: Optional[int] = None) -> str:
    """Run a prompt on the local model and return trimmed plain text."""
    model, tokenizer = _load_local_llm()
    if model is None or tokenizer is None:
        return ""
    try:
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        )
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens or LOCAL_LLM_MAX_NEW_TOKENS,
            do_sample=False,
        )
        if outputs is None or len(outputs) == 0:
            return ""
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return (text or "").strip()
    except Exception:
        return ""


def invoke_gemini_prompt(prompt: str) -> str:
    """Run a prompt on Gemini and return trimmed plain text."""
    handle = _load_gemini_model()
    if handle is None:
        return ""
    import logging
    logger = logging.getLogger(__name__)
    try:
        from utils.config import GEMINI_MODEL
        sdk_mode, client_or_model = handle
        
        # Remove gemini-1.0-pro as it causes 404s and masks real errors
        models_to_try = [GEMINI_MODEL, "gemini-1.5-flash", "gemini-1.5-pro"]
        errors = []
        for model_name in models_to_try:
            try:
                if sdk_mode == "new":
                    response = client_or_model.models.generate_content(
                        model=model_name,
                        contents=prompt,
                    )
                    return (getattr(response, "text", "") or "").strip()
                
                # For legacy mode, client_or_model is bound to GEMINI_MODEL originally
                # If we need fallback, we must recreate the model
                if model_name != GEMINI_MODEL:
                    import google.generativeai as genai_old
                    fallback_model = genai_old.GenerativeModel(model_name)
                    response = fallback_model.generate_content(prompt)
                else:
                    response = client_or_model.generate_content(prompt)
                    
                return (getattr(response, "text", "") or "").strip()
            except Exception as model_exc:
                errors.append(f"{model_name}: {model_exc}")
                # If we got a 429 quota/rate limit error, don't hide it
                if "429" in str(model_exc):
                    logger.error(f"Gemini API rate limit/quota exceeded on {model_name}.")
                continue
                
        logger.error(f"Gemini generation failed for all fallback models. Errors: {errors}")
        return ""
    except Exception as e:
        logger.error(f"Gemini generation crashed: {e}")
        return ""


def invoke_prompt(prompt: str, backend: Optional[str] = None) -> str:
    """
    Unified inference entrypoint with backend selection and fallback.

    Args:
        prompt: User/system prompt text.
        backend: Optional override (`local|gemini|auto|none`).
                 If omitted, uses `LLM_BACKEND` from config.
    """
    mode = (backend or LLM_BACKEND or "none").lower()
    import sys
    if mode == "local":
        print(f"[LLM] Running inference using LOCAL flan-t5-base...")
        sys.stdout.flush()
        return invoke_local_prompt(prompt)
    if mode == "gemini":
        print(f"[LLM] Running inference using GEMINI ({GEMINI_MODEL})...")
        sys.stdout.flush()
        return invoke_gemini_prompt(prompt)
    if mode == "auto":
        print(f"[LLM] Running inference using GEMINI ({GEMINI_MODEL}) (auto mode)...")
        sys.stdout.flush()
        raw = invoke_gemini_prompt(prompt)
        if raw:
            print("[LLM] Gemini request succeeded.")
            sys.stdout.flush()
            return raw
        print("[LLM] Gemini failed, falling back to LOCAL flan-t5-base...")
        sys.stdout.flush()
        return invoke_local_prompt(prompt)
    return ""

