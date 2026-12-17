"""Optional, loopback-only BGE index for the Ask a Paper collection."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .papers import PAPERS
from .portfolio import DEMO, DemoExplorer
from .retrieval import QUERY_PREFIX, Retrieval


ROOT = Path(__file__).resolve().parents[1]


def connect():
    import psycopg  # The in-memory app does not require database packages.
    password = os.environ.get("RAG_DB_PASSWORD")
    if not password:
        raise RuntimeError("Set RAG_DB_PASSWORD for the local demo database.")
    return psycopg.connect(host="127.0.0.1", hostaddr="127.0.0.1", port=int(os.getenv("RAG_DB_PORT","55432")),
                           dbname="paperqa", user="paperqa", password=password, autocommit=True,
                           connect_timeout=4, sslmode="disable", options="-c statement_timeout=10000",
                           prepare_threshold=None)  # Also works with multiplexed local test connections.


def vector(values):
    v = np.asarray(values, dtype=np.float32)
    if v.shape != (384,) or not np.isfinite(v).all() or not np.isclose(np.linalg.norm(v), 1, atol=1e-5):
        raise ValueError("Expected a normalized 384-dimensional BGE embedding")
    return json.dumps(v.tolist(), separators=(",", ":"))


def initialize(db):
    with db.transaction():
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        db.execute("CREATE SCHEMA IF NOT EXISTS paperqa")
        db.execute("""CREATE TABLE IF NOT EXISTS paperqa.documents (
            paper_id text PRIMARY KEY, title text NOT NULL, metadata jsonb NOT NULL,
            revision text NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS paperqa.passages (
            paper_id text REFERENCES paperqa.documents(paper_id) ON DELETE CASCADE,
            chunk_id text, section text NOT NULL, body text NOT NULL, source_page integer,
            embedding vector(384) NOT NULL, PRIMARY KEY (paper_id, chunk_id))""")


def document(engine):
    pid, = engine.catalog.papers
    paper = PAPERS.get(pid)
    if paper is None and pid != DEMO:
        raise ValueError("Outside the interactive collection")
    title = engine.catalog.papers[pid]["title"]
    meta = {k:engine.pilot[k] for k in ("model_sha256","model_revision","tokenizer_sha256")}
    meta["query_prefix"] = QUERY_PREFIX
    if paper:
        meta.update(acl=paper.acl, authors=paper.authors, year=paper.year, url=paper.source,
                    license="CC BY 4.0", adapted=True, pages=paper.pages)
    else:
        meta["synthetic"] = True
    payload = [pid, title, meta, [(p.id,p.section,p.text) for p in engine.paragraphs.values()]]
    revision = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return pid, title, meta, revision


def ingest(db, engine):
    pid, title, meta, revision = document(engine)
    # Reuse the baseline's exact, normalized float32 document embeddings.
    matrix = engine._vectors()
    with db.transaction():
        db.execute("""INSERT INTO paperqa.documents VALUES (%s,%s,%s::jsonb,%s)
            ON CONFLICT (paper_id) DO UPDATE SET title=EXCLUDED.title,
            metadata=EXCLUDED.metadata, revision=EXCLUDED.revision""",
            (pid,title,json.dumps(meta),revision))
        ids = []
        for i, (chunk, v) in enumerate(zip(engine.chunks, matrix, strict=True)):
            p = engine.paragraphs[chunk.paragraph_id]
            page = meta["pages"][i] if "pages" in meta else None
            db.execute("""INSERT INTO paperqa.passages VALUES (%s,%s,%s,%s,%s,%s::vector)
                ON CONFLICT (paper_id,chunk_id) DO UPDATE SET section=EXCLUDED.section,
                body=EXCLUDED.body, source_page=EXCLUDED.source_page, embedding=EXCLUDED.embedding""",
                (pid,chunk.id,p.section,chunk.text,page,vector(v)))
            ids.append(chunk.id)
        db.execute("DELETE FROM paperqa.passages WHERE paper_id=%s AND chunk_id <> ALL(%s::text[])", (pid,ids))
    return len(ids)


class Index:
    """Same search interface as Retrieval. Never trust stored text as new dispatch authority."""

    def __init__(self, db, engine, encoder):
        self.db, self.engine, self.encoder = db, engine, encoder
        self.pid, _, _, self.revision = document(engine)

    def search(self, query, k, paper_id):
        if paper_id != self.pid or k < 1:
            raise ValueError("Invalid scope or depth")
        v = self.encoder.encode([query], query=True)[0]
        rows = self.db.execute("""
            SELECT p.chunk_id, p.section, p.body, 1 - (p.embedding <=> %s::vector) AS similarity
            FROM paperqa.passages p JOIN paperqa.documents d USING (paper_id)
            WHERE p.paper_id = %s AND d.revision = %s
            ORDER BY similarity DESC, p.chunk_id COLLATE "C" LIMIT %s""",
            (vector(v), paper_id, self.revision, k)).fetchall()
        if len(rows) != min(k,len(self.engine.chunks)):
            raise ValueError("Missing or outdated index. Ingest the collection again.")
        ranked = []
        for cid,section,body,score in rows:
            chunk = self.engine.chunk_lookup.get(cid)
            if (chunk is None or body != chunk.text or section != self.engine.paragraphs[chunk.paragraph_id].section
                    or score is None or not np.isfinite(score)):
                raise ValueError("Stored passage differs from the local source.")
            ranked.append((chunk,float(score)))
        return ranked


class _EncodedQuery:
    """Feed both production search methods the same query embedding."""
    def __init__(self, row):
        self.row = row

    def encode(self, texts, *, query):
        return self.row


def compare(db, papers=PAPERS, repeats=10):
    times = {"memory": [], "pgvector": []}
    total = same = first = shared = 0
    max_diff = 0.0
    for pid in papers:
        engine = DemoExplorer(ROOT, pid)
        matrix = engine._vectors()
        stored = dict(db.execute("""SELECT chunk_id, embedding::real[] FROM paperqa.passages
                                    WHERE paper_id=%s""", (pid,)).fetchall())
        if (set(stored) != set(engine.chunk_lookup) or
                not np.array_equal(np.asarray([stored[c.id] for c in engine.chunks], dtype=np.float32), matrix)):
            raise ValueError("Passage vectors differ. Ingest the current collection before comparing.")
        for question in PAPERS[pid].questions:
            encoder = _EncodedQuery(engine._model("dense").encode([question], query=True))
            engines = {"memory": Retrieval(engine.chunks, method="dense", vectors=matrix, encoder=encoder),
                       "pgvector": Index(db, engine, encoder)}
            # Warm once per backend and query. Time the same top-three operation without encoding.
            baseline, candidate = [dict((c.id,score) for c,score in e.search(question,3,pid))
                                   for e in engines.values()]
            total += 1
            same += list(baseline) == list(candidate)
            first += next(iter(baseline)) == next(iter(candidate))
            common = baseline.keys() & candidate.keys()
            shared += len(common)
            for key in common:
                max_diff = max(max_diff, abs(baseline[key]-candidate[key]))
            for iteration in range(repeats):
                for backend in (reversed(engines) if iteration % 2 else engines):
                    start = perf_counter_ns()
                    engines[backend].search(question,3,pid)
                    times[backend].append((perf_counter_ns()-start) / 1e6)
    return dict(top1=[first,total], ordered_top3=[same,total], shared_hits=[shared,3*total],
                max_score_difference=max_diff, timings_per_backend=len(times["memory"]),
                warm_search_ms={key:dict(zip(("p50","p95"),np.percentile(values,[50,95]).tolist()))
                                for key,values in times.items()})


def manage(action):
    with connect() as db:
        if action == "init":
            initialize(db)
            print(db.execute("SELECT version(), extversion FROM pg_extension WHERE extname='vector'").fetchone())
        elif action == "ingest":
            for pid in (DEMO, *PAPERS):
                print(pid, ingest(db,DemoExplorer(ROOT,pid)), "passages")
        elif action == "compare":
            print(json.dumps(compare(db), indent=2))
