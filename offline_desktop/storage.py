"""SQLite records and generated files outside the installed program directory."""
from datetime import datetime,timezone
import json
import sqlite3
import uuid
from contextlib import contextmanager
from .runtime import data_root


class Database:
    def __init__(self,root=None):
        self.root=root or data_root(); self.root.mkdir(parents=True,exist_ok=True)
        self.path=self.root/'analyses.sqlite3'
        with self.connection() as db:
            db.execute('CREATE TABLE IF NOT EXISTS analyses(id TEXT PRIMARY KEY, created_at TEXT NOT NULL, title TEXT NOT NULL, payload TEXT NOT NULL)')
    @contextmanager
    def connection(self):
        db=sqlite3.connect(self.path,timeout=30)
        try:
            db.execute('PRAGMA journal_mode=WAL')
            with db:yield db
        finally:db.close()
    def save(self,payload,analysis_id=None):
        analysis_id=analysis_id or uuid.uuid4().hex
        payload=dict(payload,id=analysis_id)
        with self.connection() as db:
            db.execute('INSERT INTO analyses VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET title=excluded.title,payload=excluded.payload',
                (analysis_id,payload.setdefault('created_at',datetime.now(timezone.utc).isoformat()),payload.get('filename','Match analysis'),json.dumps(payload,allow_nan=False)))
        return payload
    def list(self):
        with self.connection() as db:
            return [dict(id=row[0],created_at=row[1],title=row[2]) for row in db.execute('SELECT id,created_at,title FROM analyses ORDER BY created_at DESC')]
    def get(self,analysis_id):
        with self.connection() as db: row=db.execute('SELECT payload FROM analyses WHERE id=?',(analysis_id,)).fetchone()
        if row is None: raise KeyError('Analysis not found')
        return json.loads(row[0])
