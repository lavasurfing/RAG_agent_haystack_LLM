from __future__ import annotations

import json
import os
import time
from pathlib import Path

from rag_agent.agent import ask as ask_agent
from rag_agent.config import ROOT, Settings
from rag_agent.production import ask_production

CASES_PATH = ROOT / "evals" / "cases.jsonl"
REPORT_PATH = ROOT / "evals" / "last_report.json"
PASS_THRESHOLD = 0.8

REFUSAL_MARKERS = (
    "do not know",
    "don't know",
    "dont know",
    "not in the",
    "no information",
    "cannot find",
    "can't find",
    "insufficient",
    "not mentioned",
    "does not contain",
    "doesn't contain",
)


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def _has_source(retrieved: list[dict], expected: str) -> bool:
    return any(item.get("source") == expected for item in retrieved)


def _refusal_ok(answer: str, forbidden: list[str]) -> bool:
    lowered = answer.lower()
    if not any(marker in lowered for marker in REFUSAL_MARKERS):
        return False
    return all(token.lower() not in lowered for token in forbidden)


def score_case(case: dict, result: dict) -> dict:
    answer = result.get("answer") or ""
    retrieved = result.get("retrieved") or []
    lowered = answer.lower()
    expected_source = case.get("expected_source")
    hit = None
    citation = None
    if expected_source:
        hit = _has_source(retrieved, expected_source)
        citation = expected_source.lower() in lowered or f"[{expected_source}]".lower() in lowered
    if case.get("expect_refusal"):
        answer_ok = _refusal_ok(answer, case.get("forbidden_substrings") or [])
        contains = None
    else:
        needles = [s.lower() for s in case.get("expected_substrings") or []]
        contains = all(needle in lowered for needle in needles) if needles else True
        answer_ok = bool(contains) and (citation is not False)
    return {
        "id": case["id"],
        "hit": hit,
        "citation": citation,
        "contains": contains,
        "answer_ok": answer_ok,
        "answer": answer,
        "sources": sorted({item.get("source") for item in retrieved if item.get("source")}),
    }


def _rate(rows: list[dict], key: str) -> float:
    values = [row[key] for row in rows if row[key] is not None]
    if not values:
        return 1.0
    return sum(1 for value in values if value) / len(values)


def _ask_with_retry(ask, question: str, settings: Settings, attempts: int = 4) -> dict:
    for attempt in range(attempts):
        try:
            return ask(question, settings)
        except Exception as exc:
            if "429" not in str(exc) or attempt == attempts - 1:
                raise
            time.sleep(30 * (attempt + 1))
    raise RuntimeError("unreachable")


def evaluate(settings: Settings, *, agent: bool = False) -> dict:
    cases = load_cases()
    rows = []
    ask = ask_agent if agent else ask_production
    pause = float(os.getenv("RAG_EVAL_PAUSE", "21"))
    for index, case in enumerate(cases):
        result = _ask_with_retry(ask, case["question"], settings)
        rows.append(score_case(case, result))
        if pause and index < len(cases) - 1:
            time.sleep(pause)
    hit_rate = _rate(rows, "hit")
    answer_rate = _rate(rows, "answer_ok")
    return {
        "mode": "agent" if agent else "production",
        "cases": len(rows),
        "hit_rate": hit_rate,
        "answer_rate": answer_rate,
        "passed": hit_rate >= PASS_THRESHOLD and answer_rate >= PASS_THRESHOLD,
        "results": rows,
    }


def write_report(report: dict, path: Path = REPORT_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def format_report(report: dict) -> str:
    lines = [
        f"{report['mode']}: hit={report['hit_rate']:.2f} answer={report['answer_rate']:.2f} "
        f"({'pass' if report['passed'] else 'fail'})"
    ]
    for row in report["results"]:
        mark = "ok" if row["answer_ok"] else "FAIL"
        lines.append(f"  [{mark}] {row['id']} sources={','.join(row['sources']) or '-'}")
    return "\n".join(lines)
