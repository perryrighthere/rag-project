"""Orchestrator metadata shared by transport adapters and the workspace."""
from importlib.util import find_spec
import httpx
from rag_project.core.config import get_settings

ORCHESTRATORS = {
    'single': 'Single agent', 'langgraph_multi': 'LangGraph team',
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
                        if not response.json().get('ready'):
                            reason = 'Pi runner model or sandbox is unavailable'
                except httpx.HTTPError:
                    reason = 'Pi runner is unavailable'
        entries.append({'id': name, 'label': label, 'available': reason is None, 'reason': reason})
    return {'orchestrators': entries, 'default_orchestrator': settings.qa_orchestrator,
            'conversations': True, 'job_execution': 'in_process'}
