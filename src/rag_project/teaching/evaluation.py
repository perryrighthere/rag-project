"""Evaluate the versioned teaching fixtures using a shared evidence snapshot per question."""

import hashlib
import json
import re
from datetime import datetime, timezone
from decimal import Decimal
from time import perf_counter
from uuid import uuid4
from typing import Literal

from pydantic import BaseModel, Field

from rag_project.core.config import get_settings
from rag_project.demo.bootstrap import load_catalog
from rag_project.graphs.qa import QAGraph
from rag_project.services.events import observer
from rag_project.teaching.dataset import load_dataset
from rag_project.teaching.experiments import serialize_document


class ComparisonRequest(BaseModel):
    kb_id: str
    kind: Literal["generation", "retrieval"] = "generation"
    question_ids: list[str] = Field(default_factory=list, max_length=20)
    engines: list[Literal["single", "langgraph_multi", "langgraph_pi"]] = Field(
        default_factory=lambda: ["single", "langgraph_multi", "langgraph_pi"], min_length=1, max_length=3
    )
    top_k: int = Field(8, ge=1, le=100)
    top_n: int = Field(4, ge=1, le=100)


# Measurement labels are never passed to the model or added to the document index.
EXTRA = {
    "expense-audit": (["expenses", "travel-2025"], ["4400", "4260", "140"]),
    "purchase-check": (["grant-budget", "procurement"], ["12000", "3000"]),
    "slo-analysis": (["service-slo", "monthly-metrics"], ["12.64", "-4.68", "24.64", "-7.8"]),
    "incident-review": (["incident-ledger", "incident-runbook", "monthly-metrics"], ["51"]),
    "code-inspection": (["incident-runbook"], []),
    "support-boundary": (["support-guide", "service-slo"], []),
}
FACTS = {"q1": ["450"], "q2": ["350", "30"], "q3": ["450", "280"], "q4": ["800", "10"], "q5": ["870"]}


def questions_for(store, kb):
    teaching = load_dataset()
    catalog = load_catalog()
    specs = {q["id"]: q for q in teaching["questions"]}
    fixtures = store.fixture_options(kb)
    if not fixtures:
        raise ValueError("Select an indexed teaching or showcase knowledge base")
    values = list(fixtures.values())
    identity = {(v.get("dataset_id"), v.get("dataset_sha256")) for v in values}
    if identity == {(teaching["id"], teaching["sha256"])}:
        questions = teaching["questions"]
    else:
        collection = next(
            (c for c in catalog["collections"] if identity == {(c["id"], catalog["sha256"])}), None
        )
        if not collection:
            raise ValueError("Evaluation requires a consistent version of the labeled fixture corpus")
        questions = collection["questions"]
    labeled = []
    for q in questions:
        expected, facts = EXTRA.get(
            q["id"], (specs.get(q["id"], {}).get("expected_document_ids", []), FACTS.get(q["id"], []))
        )
        expected_abstention = q["id"] in {"q6", "q7"}
        if q["id"] in {"support-boundary", "incident-review", "code-inspection"}:
            # These prompts combine answerable facts with an unsupported sub-question.
            expected_abstention = None
        labeled.append({**q, "expected": expected, "facts": facts, "abstain": expected_abstention})
    return labeled, {key: item.get("fixture_id") for key, item in fixtures.items()}, next(iter(identity))[1]


def score(question, matches, fixtures, answer):
    expected = set(question["expected"])
    found = {fixtures.get(d.metadata.get("document_id")) for d in matches}
    result = {"document_recall": len(expected & found) / len(expected) if expected else None}
    if answer is None:
        return result
    cited = set(re.findall(r"\bchunk_(?!ids?\b)[a-zA-Z0-9_]+", answer))
    allowed = {d.metadata.get("chunk_id") for d in matches}

    answer_text = re.sub(r"\bchunk_(?!ids?\b)[a-zA-Z0-9_]+", "", answer)
    numbers = {
        Decimal(n) for n in re.findall(r"-?\d+(?:\.\d+)?", answer_text.replace(",", "").replace("−", "-"))
    }
    abstained = bool(
        re.search(r"无法.{0,8}确认|不能.{0,8}确定|insufficient evidence|cannot confirm", answer, re.I)
    )
    result.update(
        citation_validity=len(cited & allowed) / len(cited) if cited else None,
        missing_facts=[n for n in question["facts"] if Decimal(n) not in numbers],
        abstention_matches=(abstained == question["abstain"]) if question["abstain"] is not None else None,
        claim_support="needs_review",
    )
    return result


async def evaluate_engine(engine, question, evidence, citations, fixtures, retriever, chat_factory):
    events = []

    async def observe(stage, details):
        if stage in {"agent", "model_call", "pi_tool", "pi_run"}:
            events.append({"stage": stage, **details})

    start = perf_counter()
    token = observer.set(observe)
    variant = {"engine": engine}
    try:
        graph = QAGraph(
            retriever=retriever,
            chat_client=chat_factory(),
            agent_max_rounds=get_settings().qa_agent_max_rounds,
        )
        output = await graph.generate_from_evidence(question["query"], evidence, citations, engine)
        answer = output["answer"]
        variant.update(answer=answer, **score(question, evidence, fixtures, answer))
    except Exception as exc:
        variant["error"] = type(exc).__name__
    finally:
        observer.reset(token)
    usage = [e.get("usage") for e in events if e["stage"] in {"model_call", "pi_run"}]
    complete_usage = usage and all(item and item.get("total_tokens") for item in usage)
    variant.update(
        events=events,
        elapsed_ms=round((perf_counter() - start) * 1000),
        total_tokens=sum(item["total_tokens"] for item in usage)
        if complete_usage and "error" not in variant
        else None,
    )
    return variant


async def compare(request, *, store, reports, retriever, chat_factory):
    settings = get_settings()
    questions, fixtures, fingerprint = questions_for(store, request.kb_id)
    if request.question_ids and not set(request.question_ids) <= {q["id"] for q in questions}:
        raise ValueError("Unknown question for this corpus")
    if not store.has_indexed_documents(request.kb_id):
        raise ValueError("Index the selected corpus before evaluation")
    kb = store.get_knowledge_base(request.kb_id)
    snapshot = store.active_targets(request.kb_id)
    fingerprint = hashlib.sha256(
        json.dumps([fingerprint, snapshot, kb.chunking_config.model_dump()], sort_keys=True).encode()
    ).hexdigest()
    start = perf_counter()
    report = {
        "id": "comparison_" + uuid4().hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "request": {**request.model_dump(), "query": "Evaluation comparison"},
        "corpus": fingerprint,
        "retrieval": {
            "context_token_budget": settings.context_token_budget,
            "include_neighbors": settings.include_neighbors,
            "chunking": kb.chunking_config.model_dump(),
            "embedding_dim": settings.embedding_dim,
        },
        "models": {
            "embedding": settings.embedding_model,
            "chat": settings.chat_model,
            "rerank": settings.rerank_model,
            "roles": settings.qa_role_models,
            "pi": settings.pi_model,
        },
        "status": "running",
        "cases": [],
    }
    reports.save(report)
    for question in questions:
        if request.question_ids and question["id"] not in request.question_ids:
            continue
        case = {
            "id": question["id"],
            "query": question["query"],
            "filters": question.get("filters", {}),
            "variants": [],
        }
        report["cases"].append(case)
        for mode in ["dense", "hybrid"] if request.kind == "retrieval" else [settings.retrieval_mode]:
            try:
                if store.active_targets(request.kb_id) != snapshot:
                    raise ValueError("Corpus changed during comparison")
                retriever.mode = mode
                begin = perf_counter()
                base = await QAGraph(retriever=retriever, chat_client=None).run(
                    kb_id=request.kb_id,
                    query=question["query"],
                    filters=question.get("filters", {}),
                    top_k=request.top_k,
                    top_n=request.top_n,
                    generation_enabled=False,
                )
                evidence = base.reranked_documents
                if store.active_targets(request.kb_id) != snapshot:
                    raise ValueError("Corpus changed during retrieval")
                elapsed = round((perf_counter() - begin) * 1000)
                record = {
                    "mode": mode,
                    "matches": [serialize_document(d) for d in evidence],
                    "retrieval_ms": elapsed,
                }
                if request.kind == "retrieval":
                    case["variants"].append({**record, **score(question, evidence, fixtures, None)})
                    continue
                case.update(record)
                for engine in dict.fromkeys(request.engines):
                    variant = await evaluate_engine(
                        engine, question, evidence, base.citations, fixtures, retriever, chat_factory
                    )
                    case["variants"].append(variant)
            except Exception as exc:
                case["variants"].append({"mode": mode, "error": type(exc).__name__})
            reports.save(report)
    report.update(
        status="failed" if any("error" in v for c in report["cases"] for v in c["variants"]) else "succeeded",
        elapsed_ms=round((perf_counter() - start) * 1000),
    )
    reports.save(report)
    return report
