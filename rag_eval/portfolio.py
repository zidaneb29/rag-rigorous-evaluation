"""Local paper-scoped retrieval for the interactive QA collection."""
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

from tokenizers import Tokenizer

from .chunking import Chunk
from .corpus import Paragraph
from .papers import PAPERS
from .ui_data import Explorer, read_toml, verify

DEMO = "example-cold-chain"
TITLE = "Cold-chain monitoring with low-power sensors"
SECTIONS = (
    ("Study design", "The team tested 48 sensors in refrigerated delivery vans."),
    ("Sampling", "Each device recorded the temperature every five minutes."),
    ("Measurement", "The reference instrument was a calibrated digital thermometer."),
    ("Results", "The median absolute error was 0.3 degrees Celsius."),
    ("Limitations", "The trial covered urban routes only. Rural performance was not evaluated."),
)
QUESTIONS = ("How many sensors were tested?", "How often was temperature recorded?",
             "What was the median absolute error?", "Who funded the study?")


class DemoExplorer(Explorer):
    """Use Explorer's ranking pipeline without a development archive or prebuilt index."""

    def __init__(self, root: Path, paper_id=DEMO, *, backend="memory"):
        if backend not in ("memory", "pgvector"):
            raise ValueError("Unknown dense backend")
        self.backend = backend
        self.db = None
        paper = PAPERS[paper_id] if paper_id != DEMO else None
        sections = paper.sections if paper else SECTIONS
        self.catalog = SimpleNamespace(papers={paper_id: {"title": paper.title if paper else TITLE}})
        self.model_dir = root / "model"
        self.pilot = read_toml(root / "configs/pilot.toml")
        self.retrieval_config = read_toml(root / "configs/phase3.toml")
        self.paragraphs = {str(i): Paragraph(paper_id, str(i), section, text)
                           for i, (section, text) in enumerate(sections)}
        self.chunks = [Chunk(p.id, paper_id, p.id, 0, len(p.text), p.text) for p in self.paragraphs.values()]
        self.chunk_lookup = {c.id: c for c in self.chunks}
        self.sparse = self.vectors = self.model = self.model_kind = self.tokenizer = None
        self.lock = Lock()

    def _model(self, kind):
        if kind == "dense" and self.tokenizer is None:
            path = self.model_dir / "tokenizer.json"
            verify(path, self.pilot["tokenizer_sha256"])
            self.tokenizer = Tokenizer.from_file(str(path))
        return super()._model(kind)

    def _vectors(self):
        if self.vectors is None:
            self.vectors = self._model("dense").encode([c.text for c in self.chunks])
        return self.vectors

    def _dense_engine(self):
        if self.backend == "memory":
            return super()._dense_engine()
        from . import pg_store
        if self.db is None or self.db.closed:
            self.db = pg_store.connect()
        return pg_store.Index(self.db, self, self._model("dense"))


def eligible(result):
    """Check every ranked text against its own source, never the QASPER corpus."""
    rows = result["passages"]
    pid = result["paper_id"]
    if pid != DEMO and pid not in PAPERS:
        return False
    sections = SECTIONS if pid == DEMO else PAPERS[pid].sections
    allowed = {str(i): text for i, (_, text) in enumerate(sections)}
    return (1 <= len(rows) <= 5
            and len({r["chunk_id"] for r in rows}) == len(rows)
            and all(r["paper_id"] == pid and r["chunk_id"] in allowed
                    and r["text"] == allowed[r["chunk_id"]] for r in rows))


def preview(question, result):
    """Scripted UI examples only. Never evaluate these as generator predictions."""
    if not eligible(result):
        raise ValueError("Only demo material is available for previews.")
    paper = PAPERS.get(result["paper_id"])
    targets = (dict(zip(paper.questions, ("0", "1", "2"))) if paper else
               dict(zip(QUESTIONS[:3], ("0", "1", "3"))))
    target = targets.get(question.strip())
    for rank, row in enumerate(result["passages"], 1):
        if row["chunk_id"] == target:
            return {"state": "answer", "claims": [{"text": row["text"], "citations": [f"P{rank}"]}]}
    return {"state": "abstain"}
