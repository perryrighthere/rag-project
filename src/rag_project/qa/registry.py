"""Orchestrator metadata shared by transport adapters and the workspace."""
from importlib.util import find_spec
import httpx
from rag_project.core.config import get_settings

ORCHESTRATORS = {
    'single': 'Single agent', 'auto': 'Auto', 'langgraph_multi': 'LangGraph team',
    'langgraph_pi': 'LangGraph + Pi', 'crewai': 'CrewAI', 'autogen': 'AutoGen',
}


async def capabilities():
    settings = get_settings()
    entries = []
    for name, label in ORCHESTRATORS.items():
        reason = None if settings.chat_model else 'CHAT_MODEL is not configured'
        package = {'crewai': 'crewai', 'autogen': 'autogen_agentchat'}.get(name)
        if package and find_spec(package) is None:
            reason = f'Optional package {package} is not installed'
        if name == 'langgraph_pi':
            if not settings.pi_runner_url or not settings.pi_runner_token:
                reason = 'Pi runner is not configured'
            else:
                try:
                    async with httpx.AsyncClient(timeout=2) as client:
                        response = await client.get(settings.pi_runner_url.rstrip('/') + '/health',
                            headers={'Authorization': f'Bearer {settings.pi_runner_token}'})
                        response.raise_for_status()
                        health = response.json()
                        configured_here = bool(getattr(settings, 'pi_base_url', None) and getattr(settings, 'pi_model', None))
                        if bool(getattr(settings, 'pi_base_url', None)) != bool(getattr(settings, 'pi_model', None)):
                            reason = 'Configure both Pi base URL and model in Settings'
                        elif not (health.get('ready') or (configured_here and health.get('accepts_model_config') and health.get('sandbox_ready'))):
                            reason = 'Pi runner model or sandbox is unavailable'
                except httpx.HTTPError:
                    reason = 'Pi runner is unavailable'
        entries.append({'id': name, 'label': label, 'available': reason is None, 'reason': reason})
    return {'orchestrators': entries, 'default_orchestrator': settings.qa_orchestrator,
            'conversations': True, 'job_execution': 'in_process',
            'document_job_execution': 'leased_worker' if getattr(settings, 'durable_document_jobs', True) else 'in_process'}
