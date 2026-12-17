"""Single owner-authorized supplement. No provisioning or write path here."""
from hashlib import sha256
import json

CAMPAIGN = "phase4d-20261212"
ORIGIN = "04d7b27f2eebf08526e58bb2537b901173b88c7f6a45ad4338e4014b21144866"
CONFIG = "2c33458c1facbe1beea67b2732d13760fa9ecb116adb6bbe97eafc359c166411"
# Independent, reviewed SHA-256 of the one immutable owner attestation.
# Never take this from the supplied file, environment or caller.
PIN = None
STAGES = ("D1","D2","D3")
ARTIFACTS = ("protocol-v3.md","criteria.json","design.json.dpapi") + tuple(
    s+"-"+kind+".json.dpapi" for s in STAGES for kind in ("dispatch","keys"))


def smoke_digest(db):
    from .budget import digest
    rows = [db.execute("SELECT * FROM stages WHERE stage='smoke'").fetchall()]
    for table in ("attempts","estimates","events","provenance"):
        rows.append(db.execute("SELECT * FROM "+table+
                    " WHERE id IN (SELECT id FROM attempts WHERE stage='smoke') ORDER BY rowid").fetchall())
    if list(map(len,rows)) != [1,3,3,9,3] or any(
            r[4:] != (6144,None,"estimated") for r in rows[1]):
        raise ValueError("Expected three retained smoke estimates")
    return digest(rows)


def verify(book, db, stage, ordered, owner):
    from .adapter import configuration
    from .budget import digest
    from .contracts import unique
    if not PIN or book.identity != (CAMPAIGN,ORIGIN,CONFIG) or configuration()!=CONFIG:
        raise ValueError("No trusted amendment or identity mismatch")
    folder = book.path.parent/"approved-v3"
    try:
        if {p.name for p in folder.iterdir()} != {"approval.json",*ARTIFACTS}:
            raise ValueError("Missing or conflicting amendment material")
        raw = (folder/"approval.json").read_bytes()
        if sha256(raw).hexdigest()!=PIN:
            raise ValueError("Untrusted amendment")
        rec = json.loads(raw, object_pairs_hook=unique)
        files = {}
        for name in ARTIFACTS:
            content = (folder/name).read_bytes()
            if not content:
                raise ValueError("Empty amendment artifact")
            files[name] = sha256(content).hexdigest()
    except OSError as exc:
        raise ValueError("Cannot verify amendment") from exc
    manifests = rec.get("manifests") if isinstance(rec,dict) else None
    if (not isinstance(manifests,dict) or set(manifests)!=set(STAGES)
            or any(not isinstance(h,str) or len(h)!=64 or
                   any(c not in "0123456789abcdef" for c in h) for h in manifests.values())
            or manifests[stage]!=digest(ordered) or rec.get("approved") is not True
            or rec != dict(identity=list(book.identity),owner=owner,approved=True,
                           smoke=smoke_digest(db),files=files,manifests=manifests)):
        raise ValueError("Amendment binding mismatch")
    return PIN
