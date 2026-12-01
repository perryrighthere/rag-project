"""Pi analysis runs through a private runner; this process never executes model code."""
import asyncio
import json
from uuid import uuid4

import httpx
from pydantic import BaseModel, Field

from rag_project.core.config import get_settings
from rag_project.qa.base import QAOrchestratorDependencyError, QAOrchestratorExecutionError, QAOrchestratorBusyError
from rag_project.services.events import emit


class PiAnalysis(BaseModel):
    analysis: str = Field(min_length=1, max_length=32000)
    chunk_ids: list[str] = Field(max_length=100)


class PiRunnerClient:
    def __init__(self, settings=None, *, transport=None):
        self.settings = settings or get_settings()
        self.transport = transport

    async def analyze(self, *, query, documents, evidence_map):
        settings = self.settings
        if not settings.pi_runner_url or not settings.pi_runner_token:
            raise QAOrchestratorDependencyError('Pi runner URL and token must be configured')
        job_id = uuid4().hex
        payload = {'id': job_id, 'query': query, 'evidence_map': evidence_map,
                   'evidence': [{'chunk_id': d.metadata.get('chunk_id'), 'text': d.page_content} for d in documents]}
        from rag_project.qa.policy import budget
        allowance = budget.get()
        if allowance is not None:
            if allowance.remaining <= 2:
                raise QAOrchestratorExecutionError("Insufficient budget for Pi and answer review")
            payload["max_model_calls"] = allowance.remaining - 2
        if getattr(settings, 'pi_base_url', None) and getattr(settings, 'pi_model', None):
            payload['model_config'] = {'base_url': settings.pi_base_url, 'model': settings.pi_model,
                                       'api_key': settings.pi_api_key}
        elif getattr(settings, 'pi_base_url', None) or getattr(settings, 'pi_model', None):
            raise QAOrchestratorDependencyError('Configure both Pi base URL and model in Settings')
        headers = {'Authorization': f'Bearer {settings.pi_runner_token}'}
        async with httpx.AsyncClient(base_url=settings.pi_runner_url, headers=headers,
                                     timeout=10, transport=self.transport) as client:
            completed = False
            try:
                async with asyncio.timeout(settings.pi_run_timeout + 15):
                    response = await client.post('/jobs', json=payload)
                    if response.status_code == 429:
                        raise QAOrchestratorBusyError('Pi runner is busy; retry shortly')
                    response.raise_for_status()
                    seen = 0
                    while True:
                        response = await client.get(f'/jobs/{job_id}')
                        response.raise_for_status()
                        job = response.json()
                        events = job.get('events', [])
                        for event in events[seen:]:
                            await emit('pi_tool', **event)
                        seen = len(events)
                        if job['status'] in ('succeeded', 'failed', 'cancelled'):
                            await emit('pi_run', status=job['status'], **job.get('metrics', {}))
                        if job['status'] == 'succeeded':
                            if allowance is not None:
                                allowance.remaining -= job.get('metrics', {}).get('model_calls', 0)
                            result = PiAnalysis.model_validate(job['result'])
                            allowed = {d.metadata.get('chunk_id') for d in documents}
                            if not set(result.chunk_ids).issubset(allowed):
                                raise QAOrchestratorExecutionError('Pi referenced evidence outside the retrieved set')
                            completed = True
                            return result
                        if job['status'] in ('failed', 'cancelled'):
                            raise QAOrchestratorExecutionError(job.get('error') or 'Pi execution failed')
                        await asyncio.sleep(0.5)
            except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                # Never include request headers or provider credentials in public errors.
                raise QAOrchestratorExecutionError(f'Pi runner failed ({type(exc).__name__})') from exc
            finally:
                if not completed:
                    try:
                        await asyncio.shield(client.delete(f'/jobs/{job_id}'))
                    except Exception:
                        pass  # Runner's independent deadline still guarantees cleanup.


async def pi_analysis(state):
    result = await PiRunnerClient().analyze(query=state['query'], documents=state['documents'],
                                          evidence_map=state.get('evidence_map', ''))
    return json.dumps(result.model_dump(), ensure_ascii=False)
