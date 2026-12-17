"""Offline, single campaign. Integer microdollars, serialized SQLite writes."""
from contextlib import contextmanager, closing
from decimal import Decimal
import sqlite3
import json
import re
from hashlib import sha256
from pathlib import Path
from . import amendment

CANONICAL = (Path(__file__).resolve().parents[3] /
             "rag-rigorous-evaluation-planning" / "phase4d-feasibility.sqlite")
_PRODUCTION = CANONICAL


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()

LIMIT = 2_000_000
CAPS = {"smoke": 3, "D1": 6, "D2": 8, "D3": 15}
PRIOR = {"smoke": (), "D1": (), "D2": ("D1",), "D3": ("D1", "D2")}
FULL = Decimal("0.006144")


def estimate(meta):
    """Standard USD rates per million. Reasoning is included in completion."""
    if meta.get("service_tier") != "default":
        return None
    p, c, o = meta.get("prompt"), meta.get("cached") or 0, meta.get("output")
    if (any(type(n) is not int for n in (p,c,o)) or not 0 <= c <= p <= 2048
            or p == 0 or not 0 < o <= 1024):
        return None
    return Decimal(750*(p-c)+75*c+4500*o)/1_000_000_000


def micros(amount):
    if not isinstance(amount, Decimal) or not amount.is_finite() or not 0 <= amount <= 1000000:
        raise ValueError("Invalid USD")
    numerator, denominator = amount.as_integer_ratio()
    return -(-numerator * 1000000 // denominator)


class Ledger:
    @classmethod
    def initialize(cls, campaign, protocol, config):
        """Explicit one-time provisioning. Never called during dispatch."""
        if not campaign.strip() or not all(re.fullmatch("[0-9a-f]{64}", x) for x in (protocol,config)):
            raise ValueError("Campaign identity")
        try:
            CANONICAL.touch(exist_ok=False)
        except FileExistsError as exc:
            raise ValueError("Ledger already exists") from exc
        with closing(sqlite3.connect(CANONICAL)) as db, db:
            db.execute("CREATE TABLE identity(campaign,protocol,config)")
            db.execute("CREATE TABLE provenance(id TEXT PRIMARY KEY, metadata TEXT)")
            db.execute("""CREATE TABLE events(id TEXT, kind TEXT, value TEXT, checksum TEXT,
                        created TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(id,kind))""")
            db.execute("CREATE TABLE estimates(id TEXT PRIMARY KEY, usd TEXT, owner TEXT)")
            db.execute("INSERT INTO identity VALUES(?,?,?)",(campaign,protocol,config))
            db.execute("""CREATE TABLE stages(stage TEXT PRIMARY KEY, token TEXT UNIQUE,
                       manifest TEXT, owner TEXT, predecessor TEXT, decision TEXT,
                       verdict TEXT, reviewer TEXT, approved INTEGER, gate_hash TEXT, report_hash TEXT)""")
            db.execute("""CREATE TABLE attempts(
                id TEXT PRIMARY KEY, stage TEXT, inputs INTEGER, outputs INTEGER,
                reserved INTEGER, actual INTEGER, state TEXT)""")
        return cls(campaign,protocol,config)

    def __init__(self, campaign, protocol, config):
        self.identity = campaign, protocol, config
        self.path = CANONICAL
        with self.transaction():
            pass

    @contextmanager
    def transaction(self):
        if self.path != CANONICAL or not self.path.is_file():
            raise ValueError("Missing canonical ledger")
        with closing(sqlite3.connect(self.path.as_uri()+"?mode=rw",uri=True)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT * FROM identity").fetchall() != [self.identity]:
                raise ValueError("Campaign mismatch")
            yield db

    def _amended(self, stage):
        return stage != "smoke" and (self.identity[0] == amendment.CAMPAIGN
                                     or self.path.resolve() == _PRODUCTION.resolve())

    def approve(self, stage, manifest, *, owner):
        if (stage not in CAPS or not owner.strip() or not isinstance(manifest,dict)
                or not 1 <= len(manifest) <= CAPS[stage]
                or stage != "smoke" and len(manifest) != CAPS[stage]
                or any(not k.strip() or not re.fullmatch("[0-9a-f]{64}", v)
                       for k,v in manifest.items())):
            raise ValueError("Invalid stage manifest")
        with self.transaction() as db:
            previous = None
            if PRIOR[stage]:
                row = db.execute("""SELECT decision FROM stages
                    WHERE stage=? AND verdict='pass' AND approved=1""",(PRIOR[stage][-1],)).fetchone()
                if not row:
                    raise ValueError("Prior decision missing or not approved")
                previous = row[0]
            if db.execute("SELECT 1 FROM stages WHERE stage=?", (stage,)).fetchone():
                raise ValueError("Immutable approval")
            ordered = list(manifest.items())
            parts = [self.identity,stage,ordered,owner,previous]
            if self._amended(stage):
                parts.append(amendment.verify(self,db,stage,ordered,owner))
            token = digest(parts)
            db.execute("INSERT INTO stages(stage,token,manifest,owner,predecessor) VALUES(?,?,?,?,?)",
                       (stage,token,json.dumps(ordered),owner,previous))
            return token

    def record_decision(self, approval, verdict, *, owner, approved, gate_digest="", report_digest=""):
        """Record an explicit human attestation, not an inferred count-based pass."""
        if not all(re.fullmatch("[0-9a-f]{64}",h) for h in (gate_digest,report_digest)):
            raise ValueError("Both evaluation artifact digests required")
        if not owner.strip() or type(approved) is not bool or verdict not in ("pass","fail","blocked"):
            raise ValueError("Invalid decision")
        with self.transaction() as db:
            row = db.execute("SELECT stage FROM stages WHERE token=? AND decision IS NULL",
                             (approval,)).fetchone()
            if not row or row[0]=="smoke" or approval.startswith("X29-"):
                raise ValueError("Missing or finalized experimental approval")
            if verdict=="pass" and db.execute(
                    "SELECT count(*) FROM attempts WHERE stage=? AND state IN ('settled','estimated')",row
                    ).fetchone()[0] != CAPS[row[0]]:
                raise ValueError("Incomplete ledger")
            token = digest([approval, verdict, owner, approved, gate_digest, report_digest])
            db.execute("""UPDATE stages SET decision=?, verdict=?, reviewer=?, approved=?,
                       gate_hash=?,report_hash=? WHERE token=?""",
                       (token, verdict,owner,approved,gate_digest,report_digest,approval))

    @staticmethod
    def used(db):
        return db.execute("SELECT coalesce(sum(coalesce(actual,reserved)),0) FROM attempts").fetchone()[0]

    def total(self):
        with self.transaction() as db:
            return Decimal(self.used(db))/1000000

    def summary(self):
        with self.transaction() as db:
            states = dict(db.execute("SELECT state,count(*) FROM attempts GROUP BY state"))
            stages = dict(db.execute("SELECT stage,count(*) FROM attempts GROUP BY stage"))
            reserved,actual = db.execute("SELECT sum(reserved),sum(actual) FROM attempts").fetchone()
            estimates = [Decimal(v) for v, in db.execute("SELECT usd FROM estimates")]
            return dict(states, reserved_usd=Decimal(reserved or 0)/1000000,
                        estimated_usd=sum(estimates) if estimates else None,
                        confirmed_usd=Decimal(actual)/1000000 if actual is not None else None,
                        stages=stages, experimental=sum(stages.get(k, 0)
                        for k in ("D1", "D2", "D3")), usd=Decimal(self.used(db))/1000000)

    def reserve(self, name, *, stage, approval, request_digest, synthetic, inputs, outputs,
                reserve_usd=FULL, wire=None):
        if (not isinstance(name, str) or not name.strip() or stage not in CAPS
                or (stage in ("D1", "smoke") and synthetic is not True)
                or type(inputs) is not int or not 1 <= inputs <= 2048
                or type(outputs) is not int or not 1 <= outputs <= 1024):
            raise ValueError("Approval, stage, identity or estimated token limit")
        cost = micros(reserve_usd)
        with self.transaction() as db:
            if db.execute("SELECT 1 FROM attempts WHERE id=? OR state NOT IN ('settled','estimated')", (name,)).fetchone():
                raise ValueError("Repeated or unreconciled attempt")
            stages = dict(db.execute("SELECT stage,count(*) FROM attempts GROUP BY stage"))
            count = stages.get(stage, 0)
            row = db.execute("SELECT manifest FROM stages WHERE stage=? AND token=? AND decision IS NULL",
                             (stage,approval)).fetchone()
            manifest = json.loads(row[0]) if row else []
            if count >= len(manifest) or manifest[count] != [name,request_digest]:
                raise ValueError("Unapproved or out-of-order request")
            if approval.startswith("X29-"):
                from . import x29_route
                x29_route.verify_reservation(self,db,stage,approval,manifest,wire,inputs,outputs,reserve_usd)
            elif self._amended(stage):
                owner,prior = db.execute("SELECT owner,predecessor FROM stages WHERE stage=?",
                                         (stage,)).fetchone()
                pin = amendment.verify(self,db,stage,manifest,owner)
                if (approval != digest([self.identity,stage,manifest,owner,prior,pin])
                        or reserve_usd != FULL or wire is None):
                    raise ValueError("Stale release or incorrect reservation")
            if count >= CAPS[stage] or cost < micros(FULL) or self.used(db)+cost > LIMIT:
                raise ValueError("Attempt or spending ceiling")
            db.execute("INSERT INTO attempts VALUES(?,?,?,?,?,NULL,'pending')",
                       (name, stage, inputs, outputs, cost))
            if wire is not None:
                if digest(wire) != request_digest:
                    raise ValueError("Reservation payload mismatch")
                self._append(db,name,"request",wire)

    def _binding(self, db, name):
        row = db.execute("""SELECT a.stage,s.token,s.manifest,s.owner,s.predecessor,
                           a.inputs,a.outputs,a.reserved FROM attempts a
                           JOIN stages s ON a.stage=s.stage WHERE a.id=?""",(name,)).fetchone()
        if not row:
            raise ValueError("Missing stage binding")
        stage,token,manifest,owner,previous,*limits = row
        ordered = json.loads(manifest)
        parts = [self.identity,stage,ordered,owner,previous]
        if token.startswith("X29-"):
            from . import x29_route
            if not x29_route.bound(parts,token):
                raise ValueError("X29 record binding")
            return [self.identity,stage,token,digest(ordered),name,dict(ordered)[name],limits]
        if self._amended(stage):
            parts.append(amendment.PIN)
        if (digest(parts) != token
                or name not in dict(ordered)):
            raise ValueError("Approval mismatch")
        return [self.identity,stage,token,digest(ordered),name,dict(ordered)[name],limits]

    def _append(self, db, name, kind, value):
        binding = self._binding(db,name)
        checksum = digest([binding,kind,value])
        raw = json.dumps(value,allow_nan=False)
        if binding[2].startswith("X29-"):
            from .x29_storage import seal
            raw = seal(value)
        db.execute("INSERT INTO events(id,kind,value,checksum) VALUES(?,?,?,?)",
                   (name,kind,raw,checksum))

    def capture(self, name, content, meta, elapsed):
        """Keep only completion payloads and safe identifiers, never HTTP headers."""
        record = dict(http=meta["http"],request_id=meta["request_id"],seconds=elapsed,
                      body_sha256=sha256(content).hexdigest())
        class Fields(dict):
            def __init__(self,pairs):
                super().__init__(pairs)
                self.pairs = pairs

            def values_for(self,key):
                return (v for k,v in self.pairs if k == key)
        try:
            # Strict normalization separately rejects duplicate keys. Keep each
            # recoverable string without archiving unrelated error/debug fields.
            body = json.loads(content,object_pairs_hook=Fields)
            for group in body.values_for("choices"):
                if not isinstance(group,list):
                    continue
                for choice in group:
                    if not isinstance(choice,Fields):
                        continue
                    for message in choice.values_for("message"):
                        if isinstance(message,Fields):
                            for key,value in message.pairs:
                                if key in ("content","refusal") and isinstance(value,str):
                                    record.setdefault("asserted_strings",[]).append([key,value])
            for key,field in (("model","returned"),("id","completion_id"),("service_tier","service_tier")):
                value = body.get(key)
                if isinstance(value,str) and re.fullmatch("[A-Za-z0-9._:-]{1,160}",value):
                    record[field] = value
            usage = body.get("usage")
            if isinstance(usage,dict):
                record["reported"] = {k:usage[k] for k in ("prompt_tokens","completion_tokens",
                                      "total_tokens") if type(usage.get(k)) is int}
                for k,sub in (("prompt_tokens_details","cached_tokens"),
                              ("completion_tokens_details","reasoning_tokens")):
                    if isinstance(usage.get(k),dict) and type(usage[k].get(sub)) is int:
                        record["reported"][sub] = usage[k][sub]
            first = body["choices"][0]
            if first.get("finish_reason") in ("stop","length","content_filter","tool_calls"):
                record["finish"] = first["finish_reason"]
            value = first["message"].get("content")
            if isinstance(value,str):
                record["content"] = value
        except (ValueError,KeyError,IndexError,TypeError,AttributeError,RecursionError):
            record["malformed"] = True
        with self.transaction() as db:
            if (record.get("malformed") and not record.get("asserted_strings")
                    and self._binding(db,name)[2].startswith("X29-")):
                # Keep complete assistant strings from truncated envelopes, never the debug body.
                buf=content.decode("utf-8",errors="replace")
                for match in re.finditer(r'"message"\s*:\s*\{',buf):
                    try:
                        message,_=json.JSONDecoder(object_pairs_hook=Fields).raw_decode(buf,match.end()-1)
                    except (ValueError,RecursionError):
                        continue
                    for key,value in message.pairs:
                        if key in ("content","refusal") and isinstance(value,str):
                            record.setdefault("asserted_strings",[]).append([key,value])
            self._append(db,name,"response",record)

    def recover(self, name):
        with self.transaction() as db:
            binding = self._binding(db,name)
            records = {}
            for kind,raw,checksum in db.execute(
                    "SELECT kind,value,checksum FROM events WHERE id=? ORDER BY rowid",(name,)):
                from .x29_storage import open_event
                value = open_event(raw) if binding[2].startswith("X29-") else json.loads(raw)
                if checksum != digest([binding,kind,value]):
                    raise ValueError("Record integrity failure")
                records[kind] = value
            if digest(records.get("request")) != binding[5]:
                raise ValueError("Missing or mismatched request")
            if "terminal" in records and not records["terminal"]["reason"] and "response" not in records:
                raise ValueError("Missing response")
            return records

    def record_response(self, name, metadata):
        """Usage is not an invoice. Keep every reservation until reconciled."""
        with self.transaction() as db:
            if not db.execute("UPDATE attempts SET state='unknown' WHERE id=? AND state='pending'",
                              (name,)).rowcount:
                raise ValueError("Reservation not pending")
            db.execute("INSERT INTO provenance VALUES(?,?)",(name,json.dumps(metadata,allow_nan=False)))
            self._append(db,name,"terminal",metadata)
            cost = estimate(metadata)
            if cost is not None:
                db.execute("INSERT INTO estimates VALUES(?,?,NULL)",(name,str(cost)))

    def accept_estimate(self, name, *, owner):
        """Release the sequential lock only. Keep the full reservation charged."""
        with self.transaction() as db:
            row = db.execute("""SELECT metadata,usd,reserved FROM attempts JOIN provenance USING(id)
                             JOIN estimates USING(id) WHERE id=? AND state='unknown'""",(name,)).fetchone()
            if not row or not owner.strip():
                raise ValueError("No reviewed usage estimate")
            meta = json.loads(row[0])
            if meta.get("mode") in ("fixture","x29") and not 0 <= meta["seconds"] < 120:
                raise ValueError("Deadline exceeded")
            if meta.get("reason") != "" or meta.get("http") != 200 or micros(Decimal(row[1]))>row[2]:
                raise ValueError("Ambiguous result")
            db.execute("UPDATE estimates SET owner=? WHERE id=?",(owner,name))
            db.execute("UPDATE attempts SET state='estimated' WHERE id=?",(name,))

    def settle(self, name, actual):
        with self.transaction() as db:
            row = db.execute("SELECT reserved FROM attempts WHERE id=? AND state IN ('pending','unknown','estimated')",
                             (name,)).fetchone()
            if not row:
                raise ValueError("No outstanding reservation")
            cost = None if actual is None else micros(actual)
            state = "unknown" if cost is None else "overrun" if cost > row[0] else "settled"
            db.execute("UPDATE attempts SET actual=?, state=? WHERE id=?", (cost, state, name))
