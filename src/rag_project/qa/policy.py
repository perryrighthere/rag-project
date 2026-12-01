"""Request-scoped routing and model-call budgets for built-in QA engines."""

import re
from contextvars import ContextVar
from dataclasses import dataclass

from rag_project.qa.base import QAOrchestratorExecutionError


@dataclass
class CallBudget:
    remaining: int

    def consume(self):
        if self.remaining < 1:
            raise QAOrchestratorExecutionError("Model-call budget exhausted")
        self.remaining -= 1


budget = ContextVar("qa_call_budget", default=None)
role_model = ContextVar("qa_role_model", default=None)


async def choose_engine(query, documents):
    if re.search(r"计算|合计|总计|审核.*账单|python|calculate|compute|error budget|how much", query, re.I):
        from rag_project.qa.registry import capabilities

        engines = (await capabilities())["orchestrators"]
        if any(e["id"] == "langgraph_pi" and e["available"] for e in engines):
            return "langgraph_pi", "The question asks for a calculation and the Pi runner is available."
        return (
            "langgraph_multi",
            "The question asks for a calculation. Pi is unavailable, so the team will assess the evidence.",
        )
    if len({doc.metadata.get("document_id") for doc in documents}) > 1 and re.search(
        r"比较|对比|哪些|综合|compare|contrast|reconcile|review|across", query, re.I
    ):
        return "langgraph_multi", "The question requires synthesis across retrieved documents."
    return "single", "The retrieved evidence can be answered directly."
