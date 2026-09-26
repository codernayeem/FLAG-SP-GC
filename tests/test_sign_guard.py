"""CLAUDE.md: SCORE_SIGN is applied only in flag.submit.write_zip; raw=True only for the day-1 check."""

import io
import re
import tokenize
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "skt" / "flag"


def _sources():
    return {p.relative_to(SRC).as_posix(): p.read_text(encoding="utf-8") for p in SRC.rglob("*.py")}


def test_score_sign_only_in_config_and_submit():
    users = {name for name, text in _sources().items() if "SCORE_SIGN" in text}
    assert users <= {"config.py", "submit.py"}, users


def test_raw_true_only_in_day1_check():
    users = {name for name, text in _sources().items() if re.search(r"raw\s*=\s*True", text)}
    assert users <= {"submit.py", "baseline_fop.py"}, users


def _code_only(text: str) -> str:
    """Source with comments and string literals (docstrings) removed."""
    toks = tokenize.generate_tokens(io.StringIO(text).readline)
    kept = [t.string for t in toks if t.type not in (tokenize.COMMENT, tokenize.STRING)]
    return " ".join(kept)


def test_no_score_negation_outside_submit():
    pattern = re.compile(r"(?<![\w.])-\s*(scores?|sims?|similarit\w*)\b|\*\s*-\s*1\b")
    offenders = {
        name
        for name, text in _sources().items()
        if name != "submit.py" and pattern.search(_code_only(text))
    }
    assert not offenders, offenders
