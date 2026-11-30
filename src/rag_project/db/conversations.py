"""Transactional conversation admission and terminal-state transitions."""
from uuid import uuid4
from sqlalchemy import delete, select, update
from rag_project.db.models import ConversationModel as Conversation, MessageModel as Message, QARunModel as Run, utc_now

ACTIVE = ('pending', 'running')


def record(model):
    return {column.name: getattr(model, column.name) for column in model.__table__.columns}


class ConversationStore:
    def __init__(self, session_factory):
        self.sessions = session_factory

    def create(self, kb_id, title):
        with self.sessions.begin() as session:
            row = Conversation(id='conv_' + uuid4().hex, kb_id=kb_id, title=title)
            session.add(row)
            session.flush()
            return record(row)

    def list(self):
        with self.sessions() as session:
            return [record(row) for row in session.scalars(select(Conversation).order_by(Conversation.updated_at.desc()).limit(100))]

    def header(self, conversation_id):
        with self.sessions() as session:
            row = session.get(Conversation, conversation_id)
            if row is None:
                raise KeyError(conversation_id)
            return record(row)

    def get(self, conversation_id):
        with self.sessions() as session:
            row = session.get(Conversation, conversation_id)
            if row is None:
                raise KeyError(conversation_id)
            result = record(row)
            result['messages'] = [record(m) for m in session.scalars(select(Message).where(
                Message.conversation_id == conversation_id).order_by(Message.created_at, Message.id))]
            result['runs'] = [record(r) for r in session.scalars(select(Run).where(
                Run.conversation_id == conversation_id).order_by(Run.created_at))]
            return result

    def delete(self, conversation_id):
        with self.sessions.begin() as session:
            row = session.scalar(select(Conversation).where(Conversation.id == conversation_id).with_for_update())
            if row is None:
                raise KeyError(conversation_id)
            if row.active_run_id:
                raise ValueError('Cancel the active run before deleting this conversation')
            session.execute(delete(Message).where(Message.conversation_id == conversation_id))
            session.execute(delete(Run).where(Run.conversation_id == conversation_id))
            session.delete(row)

    def submit(self, conversation_id, payload):
        with self.sessions.begin() as session:
            conversation = session.scalar(select(Conversation).where(Conversation.id == conversation_id).with_for_update())
            if conversation is None:
                raise KeyError(conversation_id)
            existing = session.scalar(select(Run).where(Run.conversation_id == conversation_id,
                Run.client_message_id == payload['client_message_id']))
            if existing:
                if existing.request != payload:
                    raise ValueError('This client message ID was already used for different content')
                return record(existing), False
            run_id = 'run_' + uuid4().hex
            admitted = session.execute(update(Conversation).where(Conversation.id == conversation_id,
                Conversation.active_run_id.is_(None)).values(active_run_id=run_id, updated_at=utc_now()))
            if not admitted.rowcount:
                # SQLite has no SELECT FOR UPDATE. Recheck after its atomic write gate.
                existing = session.scalar(select(Run).where(Run.conversation_id == conversation_id,
                    Run.client_message_id == payload['client_message_id']))
                if existing and existing.request == payload:
                    return record(existing), False
                raise ValueError('This conversation already has an active run')
            row = Run(id=run_id, conversation_id=conversation_id, client_message_id=payload['client_message_id'],
                      status='pending', request=payload, events=[])
            session.add(row)
            session.flush()
            session.add(Message(id='msg_' + uuid4().hex, conversation_id=conversation_id, run_id=run_id,
                                role='user', content=payload['query']))
            return record(row), True

    def run(self, run_id):
        with self.sessions() as session:
            row = session.get(Run, run_id)
            if row is None:
                raise KeyError(run_id)
            return record(row)

    def start(self, run_id):
        with self.sessions.begin() as session:
            return bool(session.execute(update(Run).where(Run.id == run_id, Run.status == 'pending').values(status='running')).rowcount)

    def bind(self, conversation_id, kb_id):
        with self.sessions.begin() as session:
            row = session.get(Conversation, conversation_id)
            if row.kb_id is not None and row.kb_id != kb_id:
                raise ValueError('Conversation knowledge base cannot change')
            row.kb_id = kb_id

    def event(self, run_id, event):
        with self.sessions.begin() as session:
            row = session.get(Run, run_id)
            if row and row.status in ACTIVE:
                sequence = (row.events[-1].get('sequence', len(row.events)) if row.events else 0) + 1
                row.events = [*row.events, {**event, 'sequence': sequence, 'timestamp': utc_now().isoformat()}][-512:]

    def finish(self, run_id, status, *, result=None, error=None):
        with self.sessions.begin() as session:
            row = session.scalar(select(Run).where(Run.id == run_id).with_for_update())
            if row is None or row.status not in ACTIVE:
                return False
            changed = session.execute(update(Run).where(Run.id == run_id, Run.status.in_(ACTIVE)).values(
                status=status, result=result, error=error))
            if not changed.rowcount:
                return False
            session.execute(update(Conversation).where(Conversation.id == row.conversation_id,
                Conversation.active_run_id == run_id).values(active_run_id=None, updated_at=utc_now()))
            if status == 'succeeded':
                session.add(Message(id='msg_' + uuid4().hex, conversation_id=row.conversation_id,
                    run_id=run_id, role='assistant', content=result['answer']))
            return True

    def history(self, conversation_id):
        with self.sessions() as session:
            # Do not load evidence snapshots or tool logs just to resolve a follow-up.
            turns = session.execute(select(
                Run.request['query'].as_string(), Run.result['answer'].as_string(),
            ).where(Run.conversation_id == conversation_id, Run.status == 'succeeded')
             .order_by(Run.created_at.desc()).limit(6)).all()
            text = '\n'.join(f"User: {query}\nAssistant: {answer}" for query, answer in reversed(turns))
            return text[-12000:]


    def recover(self):
        with self.sessions() as session:
            ids = list(session.scalars(select(Run.id).where(Run.status.in_(ACTIVE))))
        for run_id in ids:
            self.finish(run_id, 'failed', error='Run interrupted by application restart; submit a new message to retry.')
        return len(ids)
