import sys, os
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("LOCAL_LLM_BASE_URL", "http://127.0.0.1:9")  # unreachable -> offline mock path


@pytest.fixture(scope="session")
def engine(tmp_path_factory):
    from src.config import Paths
    from src.data_generator import build_dataset
    from src.llm_client import LocalLLM
    from src.pipeline import SearchEngine
    paths = Paths(tmp_path_factory.mktemp("outputs"))
    df, qs = build_dataset(150, 20, 7, paths)
    eng = SearchEngine.build(df, paths, LocalLLM(force_mock=True))
    eng.df, eng.queries = df, qs
    return eng
