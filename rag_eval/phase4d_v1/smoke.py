"""No CLI, file input, free text, automatic loop or active live grant."""
from types import MappingProxyType
import os
import json
from .budget import digest
import httpx
import openai

from . import adapter

# A separately reviewed future change must bind an exact authorization digest.
# No command line or environment switch can enable live mode.
_LIVE_APPROVAL = None
_CASES = MappingProxyType({
    "paint": ("What color is the toy tile?", ("The toy tile is blue.",)),
    "door": ("Can the toy cart enter the shed?",
             ("Only red carts may enter the shed. The toy cart is yellow.",)),
    "maker": ("Who made the paper kite?", ("The paper kite is yellow.",)),
})


def manifest():
    return {name:adapter.request_digest(*case) for name,case in _CASES.items()}


def run(book, case, approval, *, handler=None):
    """One case at a time. A supplied handler always runs inside MockTransport."""
    if type(case) is not str or case not in _CASES:
        raise ValueError("Unknown smoke case")
    frozen = manifest()
    if handler is None and (_LIVE_APPROVAL is None or type(approval) is not str
                            or digest([approval,case,frozen[case]]) != _LIVE_APPROVAL):
        raise PermissionError("No live authorization")
    if handler is not None and not callable(handler):
        raise ValueError("Mock handler required")
    question, passages = _CASES[case]
    with book.transaction() as db:
        row = db.execute("SELECT manifest FROM stages WHERE stage='smoke' AND token=?",
                         (approval,)).fetchone()
        if not row or json.loads(row[0]) != [[k,v] for k,v in frozen.items()]:
            raise ValueError("Full ordered smoke manifest required")
    key = "offline-placeholder" if handler is not None else os.environ.get("OPENAI_API_KEY")
    if not key or not key.strip() or any(ch.isspace() for ch in key):
        raise RuntimeError("Missing or invalid credential")

    def client():
        mock = handler is not None
        http = httpx.Client(transport=httpx.MockTransport(handler) if mock else
                            httpx.HTTPTransport(retries=0,trust_env=False),
                            follow_redirects=False,trust_env=False,timeout=120)
        return openai.OpenAI(api_key=key,organization="",project="",webhook_secret="",
                             base_url="https://api.openai.com/v1/",http_client=http,
                             timeout=120,max_retries=0)

    return adapter._execute(book, name=case, stage="smoke", approval=approval,
                            question=question, passages=passages, client=client,
                            mode="mock_smoke" if handler is not None else "live_smoke")
