"""Local personal use. Shared across tabs, separate from experimental accounting."""
from threading import Lock

session = None


def enable(limit):
    global session
    from .phase4d_v1.tokens import encoder
    encoder()
    if session is not None:
        raise ValueError("Already enabled")
    session = Personal(limit)
    print(session.summary())


class Personal:
    def __init__(self, limit):
        if type(limit) is not int or not 1 <= limit <= 10:
            raise ValueError("Choose 1–10 requests")
        self.limit = limit
        self.sent = set()
        self.lock = Lock()
        self.stopped = False

    def summary(self):
        from .phase4d_v1.budget import FULL
        if self.stopped:
            return "Personal mode stopped after an unverified request. Check provider usage."
        return (f"Personal mode · {len(self.sent)}/{self.limit} requests used · "
                f"USD {self.limit * FULL} maximum planned per launch")

    def generate(self, question, result):
        from . import portfolio, portfolio_api as api
        from .phase4d_v1 import adapter, budget
        snapshot = dict(result, passages=[dict(row) for row in result["passages"]])
        question = question.strip()
        if not portfolio.eligible(snapshot) or not 1 <= len(question) <= 1000:
            raise ValueError("Ineligible request")
        passages = tuple(row["text"] for row in snapshot["passages"])
        counts = adapter.counts(question, passages)
        adapter.check_limits(counts["estimate"], counts["evidence_tokens"], 1024)
        wire = adapter._wire(question, passages)
        digest = budget.digest(wire)
        if not self.lock.acquire(blocking=False):
            raise ValueError("Another request is active")
        try:
            if self.stopped or digest in self.sent or len(self.sent) >= self.limit:
                raise ValueError("Duplicate or unavailable")
            key = api.read_key("Personal request up to USD 0.006144. Key (blank cancels): ")
            if not key or any(c.isspace() for c in key):
                raise ValueError("Cancelled")
            self.sent.add(digest)
            self.stopped = True
            outcome, _, cost, valid, seconds, usage = api._request(wire, passages, key)
            del key
            if not valid:
                raise ValueError("Unverified response")
            self.stopped = False
            return api._response(outcome, usage, seconds, cost)
        finally:
            self.lock.release()
