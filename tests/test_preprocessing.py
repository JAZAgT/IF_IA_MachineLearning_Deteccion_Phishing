import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ia_project.preprocessing import add_domain, drop_duplicate_urls, encode_labels  # noqa: E402


def _df():
    return pd.DataFrame({
        "url": ["http://a.com/1", "http://a.com/1", "http://b.com/2", "https://sub.c.com/3"],
        "status": ["legitimate", "legitimate", "phishing", "phishing"],
    })


def test_encode_labels():
    out = encode_labels(_df())
    assert list(out["label"]) == [0, 0, 1, 1]


def test_drop_duplicate_urls():
    out, rep = drop_duplicate_urls(encode_labels(_df()))
    assert rep["urls_duplicadas_eliminadas"] == 1
    assert len(out) == 3


def test_add_domain_agrupa_subdominios():
    out = add_domain(encode_labels(_df()))
    fila_sub = out.loc[out["url"].str.contains("sub.c.com"), "dominio"].iloc[0]
    assert fila_sub == "c.com"
