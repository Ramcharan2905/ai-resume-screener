"""
Application entrypoint for the real-time resume screener.

This module intentionally keeps runtime bootstrapping in one place:
1. Load environment variables and warning/logging controls.
2. Build shared runtime objects (resume store, weight updater, ranking state).
3. Start the Pathway streaming pipeline in a daemon thread.
4. Render the Streamlit UI in the main thread.

Threading model:
- The Pathway graph and file watchers run continuously in the background.
- Streamlit reruns this script often, but `@st.cache_resource` keeps one shared
  process-level runtime so all browser sessions see the same live state.
"""
import os
import warnings
import logging
import sys
import threading
import time
from pathlib import Path
from dotenv import load_dotenv

# Load .env before model/library imports so auth/env flags are visible everywhere.
load_dotenv()

# Normalize HF token env names used by different libraries/versions.
if os.getenv("HF_TOKEN") and not os.getenv("HUGGINGFACE_HUB_TOKEN"):
    os.environ["HUGGINGFACE_HUB_TOKEN"] = os.getenv("HF_TOKEN", "")
if os.getenv("HF_TOKEN") and not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = os.getenv("HF_TOKEN", "")

# Reduce noisy library output before importing heavy modules.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
# We restart on JD changes ourselves, so disable Streamlit's broad file watcher
# to avoid inotify exhaustion on large environments.
os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "none")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.ERROR,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

import streamlit as st

from processing.resumes.store import ResumeStore
from pipeline.pathway_pipeline import RankingState, build_and_run_pipeline
from ranking.weight_updater import WeightUpdater


def _jd_dir_signature(jd_dir: Path) -> tuple[tuple[str, int, int, int], ...]:
    """
    Return a stable filesystem signature for JD directory contents.
    """
    if not jd_dir.exists():
        return tuple()
    rows: list[tuple[str, int, int, int]] = []
    for p in sorted([x for x in jd_dir.iterdir() if x.is_file()], key=lambda x: x.name):
        fstat = p.stat()
        rows.append(
            (
                p.name,
                int(fstat.st_mtime_ns),
                int(getattr(fstat, "st_ctime_ns", 0)),
                int(fstat.st_size),
            )
        )
    return tuple(rows)


def _restart_streamlit_process(repo_root: Path) -> None:
    """
    Hard-restart current Streamlit process in-place.
    """
    os.chdir(str(repo_root))
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "main.py",
            "--server.fileWatcherType",
            "none",
            "--server.runOnSave",
            "false",
        ],
    )


@st.cache_resource
def _jd_change_restart_watcher():
    """
    Start one process-wide watcher that restarts Streamlit whenever JD files change.
    """
    enabled = str(os.getenv("RESTART_STREAMLIT_ON_JD_CHANGE", "1")).lower() in {"1", "true", "yes"}
    if not enabled:
        return {"enabled": False}

    repo_root = Path(__file__).resolve().parent
    jd_dir_raw = os.getenv("JD_DIR", "data/job_descriptions")
    jd_dir = Path(jd_dir_raw)
    if not jd_dir.is_absolute():
        jd_dir = (repo_root / jd_dir).resolve()
    jd_dir.mkdir(parents=True, exist_ok=True)

    try:
        interval = float(os.getenv("JD_RESTART_POLL_INTERVAL", "1.0"))
    except Exception:
        interval = 1.0
    interval = max(0.25, interval)

    def _watch() -> None:
        last_sig = _jd_dir_signature(jd_dir)
        while True:
            time.sleep(interval)
            try:
                current_sig = _jd_dir_signature(jd_dir)
            except Exception:
                continue
            if current_sig != last_sig:
                logger.error("JD directory changed; restarting Streamlit process...")
                # Small debounce for in-progress file writes/copies.
                time.sleep(0.35)
                _restart_streamlit_process(repo_root)

    threading.Thread(
        target=_watch,
        daemon=True,
        name="jd-change-streamlit-restart",
    ).start()
    return {"enabled": True, "jd_dir": str(jd_dir), "interval": interval}


@st.cache_resource
def _shared_runtime():
    """
    Build a process-wide singleton runtime object.

    Why cached:
    - Streamlit executes scripts repeatedly.
    - Without caching, each rerun could spawn duplicate pipeline threads.

    Returns:
        dict: Shared objects used by UI and background pipeline:
            - store: ResumeStore
            - weight_updater: WeightUpdater
            - ranking_state: RankingState
    """
    store = ResumeStore()
    updater = WeightUpdater()
    state = RankingState()
    pipeline_thread = threading.Thread(
        target=build_and_run_pipeline,
        args=(store, updater, state),
        daemon=True,
        name="pathway-pipeline",
    )
    pipeline_thread.start()
    return {
        "store": store,
        "weight_updater": updater,
        "ranking_state": state,
    }


def _init_session():
    """
    Copy shared runtime references into `st.session_state`.

    Session state provides a stable access pattern for UI modules while the
    underlying objects remain globally shared via `_shared_runtime()`.
    """
    _jd_change_restart_watcher()
    runtime = _shared_runtime()
    st.session_state["store"] = runtime["store"]
    st.session_state["weight_updater"] = runtime["weight_updater"]
    st.session_state["ranking_state"] = runtime["ranking_state"]


def main():
    """Initialise shared runtime handles, then delegate UI rendering."""
    _init_session()

    # Delegate rendering to the Streamlit UI module
    from ui.app import render
    render()


if __name__ == "__main__":
    main()
