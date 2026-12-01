import asyncio
from dataclasses import asdict, replace
from rag_project.services.events import emit, observer
from rag_project.services.query import QueryRequest, resolve_intent


class ConversationService:
    def __init__(self, store, *, qa_factory, chat_factory, intent_factory):
        self.store = store
        self.qa_factory = qa_factory
        self.chat_factory = chat_factory
        self.intent_factory = intent_factory
        self.tasks = {}

    async def execute(self, run_id):
        if not self.store.start(run_id):
            return
        self.tasks[run_id] = asyncio.current_task()
        async def observe(stage, details):
            # Evidence is persisted once in the answer, not duplicated in every progress event.
            keep = {'status', 'role', 'elapsed_ms', 'tool', 'input', 'output', 'error', 'model', 'usage', 'chunk_ids', 'model_calls', 'tool_calls', 'tool_call_id', 'content'}
            self.store.event(run_id, {'stage': stage, **{k: v for k,v in details.items() if k in keep}})
        token = observer.set(observe)
        try:
            run = self.store.run(run_id)
            conversation = self.store.header(run['conversation_id'])
            payload = QueryRequest(**{k:v for k,v in run['request'].items() if k != 'client_message_id'},
                                  kb_id=conversation['kb_id'], auto_intent=conversation['kb_id'] is None,
                                  include_agent_trace=True)
            history = self.store.history(conversation['id'])
            query = payload.query
            if history:
                await emit('resolve_followup', status='running')
                query = await self.chat_factory().generate_text(
                    'Rewrite the latest question as a standalone question in its original language. '
                    'Use history only to resolve references, never as factual evidence. Return only the question.\n'
                    f'History:\n{history}\nLatest question:\n{payload.query}')
                query = query.strip()
                if not query or len(query) > 4000:
                    raise ValueError('Follow-up resolution returned an invalid question')
                await emit('resolve_followup', status='completed', content=query)
            resolved = replace(payload, query=query)
            plan, kb_id, filters = await resolve_intent(resolved, self.intent_factory)
            self.store.bind(conversation['id'], kb_id)
            result = await self.qa_factory().run(kb_id=kb_id, query=query, filters=filters,
                retrieval_query=plan.retrieval_query if plan else query,
                top_k=payload.top_k, top_n=payload.top_n, orchestrator=payload.orchestrator,
                include_agent_trace=True)
            data = asdict(result)
            data['matches'] = [{'text': d.page_content, **d.metadata} for d in result.reranked_documents]
            data.pop('reranked_documents', None)
            data['query'] = payload.query
            data['resolved_query'] = query
            data['intent'] = plan.model_dump() if plan else None
            self.store.finish(run_id, 'succeeded', result=data)
        except asyncio.CancelledError:
            self.store.finish(run_id, 'cancelled', error='Run cancelled')
            raise
        except Exception as exc:
            from rag_project.core.config import get_settings
            settings = get_settings()
            message = str(exc)
            for key in (settings.chat_api_key, settings.embedding_api_key, settings.rerank_api_key, settings.pi_runner_token):
                if key and key != 'EMPTY':
                    message = message.replace(key, '[redacted]')
            self.store.finish(run_id, 'failed', error=message[:2000], result={'intent': getattr(exc, 'intent', None)})
        finally:
            observer.reset(token)
            self.tasks.pop(run_id, None)

    def cancel(self, run_id):
        self.store.run(run_id)
        self.store.finish(run_id, 'cancelled', error='Run cancelled')
        if task := self.tasks.get(run_id):
            task.cancel()
        return self.store.run(run_id)

    async def close(self):
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
