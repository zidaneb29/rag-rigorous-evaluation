"""X29 uses the original three stage slots. No active release pins."""
import json
import multiprocessing as mp
import re
from contextvars import ContextVar
from time import monotonic
from . import adapter, amendment, budget
from .budget import digest
from .contracts import unique
from .status import classify
from .x29 import require, failed_text
from .x29_storage import open_event, verify_storage

PINS = {}  # Future independent, immutable release hashes per block, never supplied by caller.
ACTIVE = ContextVar("X29", default=None)
LIMIT_SECONDS = 120
CONTINUATIONS = {}


def _events(book,db,name):
    binding=book._binding(db,name)
    require(binding[2].startswith("X29-"))
    result={}
    for kind,raw,check in db.execute("SELECT kind,value,checksum FROM events WHERE id=?",(name,)):
        value=open_event(raw)
        require(check==digest([binding,kind,value]))
        result[kind]=value
    require(digest(result.get("request"))==binding[5] and "terminal" in result)
    return result


def _resume(book,db,name,owner,note,events):
    row=db.execute("""SELECT s.owner,a.state,a.actual FROM stages s JOIN attempts a
                       ON a.stage=s.stage WHERE a.id=?""",(name,)).fetchone()
    require(row and row[0]==owner and row[1]=="settled" and row[2] is not None
            and note.strip() and events["terminal"]["reason"])
    return digest(["X29 resume",book._binding(db,name),owner,note,row,
                   {k:v for k,v in events.items() if k!="continuation"}])


def continuation_hash(book,name,owner,note):
    with book.transaction() as db:
        return _resume(book,db,name,owner,note,_events(book,db,name))


def continue_after(book,name,owner,note):
    with book.transaction() as db:
        events=_events(book,db,name)
        pin=_resume(book,db,name,owner,note,events)
        require("continuation" not in events and CONTINUATIONS.get(name)==pin)
        book._append(db,name,"continuation",dict(owner=owner,note=note,pin=pin))


def bound(parts, token):
    pin=PINS.get(parts[1])
    return bool(pin and token=="X29-"+digest([parts,pin]))


def _verify(book,db,bundle,stage):
    if book.path.resolve()==budget._PRODUCTION.resolve():
        verify_storage(book.path)
    require(book.identity==(amendment.CAMPAIGN,amendment.ORIGIN,amendment.CONFIG)
            and adapter.configuration()==amendment.CONFIG and stage in amendment.STAGES
            and amendment.PIN is None and bundle["blocked"] is True and bundle["owner"].strip())
    require(all(re.fullmatch("[0-9a-f]{64}",bundle[k]) for k in
                ("protocol","keys","clearance","freeze","smoke")))
    require(amendment.smoke_digest(db)==bundle["smoke"])
    plans=bundle["manifests"]
    require(set(plans)==set(amendment.STAGES))
    seen=set()
    for s in amendment.STAGES:
        require(len(plans[s])==budget.CAPS[s])
        for name,h in plans[s]:
            require(name.strip() and name not in seen and re.fullmatch("[0-9a-f]{64}",h))
            seen.add(name)
    prior=budget.PRIOR[stage]
    stages={r[0]:r[1:] for r in db.execute(
        "SELECT stage,token,manifest,owner,predecessor,decision FROM stages WHERE stage!='smoke'")}
    require(set(stages) in (set(prior),set(prior)|{stage}))
    previous=None
    for s in prior:
        token,manifest,owner,prev,decision=stages[s]
        require(not decision and prev==previous and owner==bundle["owner"]
                and digest(json.loads(manifest))==digest(plans[s]))
        require(bound([book.identity,s,plans[s],owner,prev],token))
        rows=db.execute("SELECT id,state FROM attempts WHERE stage=? ORDER BY rowid",(s,)).fetchall()
        require([i for i,_ in rows]==[i for i,_ in plans[s]]
                and all(state in ("estimated","settled") for _,state in rows))
        previous=token
    require(not db.execute("SELECT 1 FROM attempts WHERE state NOT IN ('settled','estimated')").fetchone())
    for name, in db.execute("SELECT id FROM attempts WHERE stage!='smoke'"):
        events=_events(book,db,name)
        terminal=events["terminal"]
        if terminal["reason"]:
            approval=events.get("continuation")
            require(approval and approval["pin"]==CONTINUATIONS.get(name)==_resume(
                book,db,name,approval["owner"],approval["note"],events))
        else:
            require("response" in events and 0<=terminal["seconds"]<120 and terminal["http"]==200
                    and terminal["service_tier"]=="default" and terminal["returned"]==adapter.MODEL)
    # Bind subsequent releases to reconciled preceding attempts and event history.
    history=[]
    for s in prior:
        require(PINS.get(s)==digest(["X29",book.identity,bundle,s,stages[s][3],history]))
        for name,h in plans[s]:
            events=db.execute("SELECT kind,value,checksum FROM events WHERE id=? ORDER BY rowid",(name,)).fetchall()
            require(digest(open_event(events[0][1]))==h)
            history.append([events,db.execute("SELECT * FROM attempts WHERE id=?",(name,)).fetchone()])
    return digest(["X29",book.identity,bundle,stage,previous,history]),previous


def release_hash(book,bundle,stage):
    with book.transaction() as db:
        return _verify(book,db,bundle,stage)[0]


def release(book,bundle,stage):
    with book.transaction() as db:
        pin,prev=_verify(book,db,bundle,stage)
        require(PINS.get(stage)==pin and not db.execute("SELECT 1 FROM stages WHERE stage=?",(stage,)).fetchone())
        plan=bundle["manifests"][stage]
        token="X29-"+digest([[book.identity,stage,plan,bundle["owner"],prev],pin])
        db.execute("INSERT INTO stages(stage,token,manifest,owner,predecessor) VALUES(?,?,?,?,?)",
                   (stage,token,json.dumps(plan),bundle["owner"],prev))
        return token


def verify_reservation(book,db,stage,token,manifest,wire,inputs,outputs,cost):
    bundle=ACTIVE.get()
    require(bundle is not None and wire is not None and cost==budget.FULL and outputs==1024)
    pin,prev=_verify(book,db,bundle,stage)
    require(PINS.get(stage)==pin and digest(bundle["manifests"][stage])==digest(manifest)
            and bound([book.identity,stage,manifest,bundle["owner"],prev],token))
    row=db.execute("SELECT owner,predecessor FROM stages WHERE stage=?",(stage,)).fetchone()
    require(row==(bundle["owner"],prev))
    content=json.loads(wire["messages"][1]["content"],object_pairs_hook=unique)
    texts=tuple(p["text"] for p in content["passages"])
    require(wire==adapter._wire(content["question"],texts))
    measured=adapter.counts(content["question"],texts)
    require(inputs==measured["estimate"])
    adapter.check_limits(inputs,measured["evidence_tokens"],outputs)


def _transport(wire,key):
    import httpx,openai
    http=httpx.Client(transport=httpx.HTTPTransport(retries=0,trust_env=False),
                      follow_redirects=False,trust_env=False,timeout=120)
    with openai.OpenAI(api_key=key,organization="",project="",webhook_secret="",
                       base_url="https://api.openai.com/v1/",http_client=http,timeout=120,max_retries=0) as sdk:
        try:
            response=sdk.chat.completions.with_raw_response.create(**wire)
            return response.status_code,response.headers.get("x-request-id"),response.http_response.content
        except openai.APIStatusError as e:
            return e.status_code,e.request_id,e.response.content


def _worker(fn,wire,key,buf,size,deadline):
    try:
        if monotonic()>=deadline:return
        status,rid,body=fn(wire) if fn else _transport(wire,key)
        data=json.dumps([status,rid]).encode()+b"\n"+body
        if len(data)<=len(buf):
            buf[:len(data)]=data
            size.value=len(data)
    except Exception:
        return  # never include provider data or credentials in tracebacks


def supervise(fn,wire,seconds,key=None):
    # Bounded shared memory prevents blocking reads from a half-written pipe.
    deadline=monotonic()+seconds
    ctx=mp.get_context("spawn")
    buf=ctx.RawArray("B",1048576)
    size=ctx.RawValue("i",0)
    proc=ctx.Process(target=_worker,args=(fn,wire,key,buf,size,deadline),daemon=True)
    proc.start()
    try:
        proc.join(max(0,deadline-monotonic()))
        if proc.is_alive() or monotonic()>=deadline:
            raise TimeoutError
        require(proc.exitcode==0 and size.value>0)
        head,body=bytes(buf[:size.value]).split(b"\n",1)
        return (*json.loads(head),body)
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join(2)
        proc.close()


def run(book,bundle,stage,token,name,question,passages,*,fixture=None,key=None):
    require(type(book) is budget.Ledger and token.startswith("X29-"))
    live=book.path.resolve()==budget._PRODUCTION.resolve()
    if live:
        require(fixture is None and isinstance(key,str) and key and not any(c.isspace() for c in key))
    else:
        require(callable(fixture) and key is None)
    wire=adapter._wire(question,passages)
    measured=adapter.counts(question,passages)
    visible=tuple("P"+str(i+1) for i in range(len(passages)))
    active=ACTIVE.set(bundle)
    try:
        book.reserve(name,stage=stage,approval=token,request_digest=digest(wire),synthetic=stage=="D1",
                     inputs=measured["estimate"],outputs=1024,wire=wire)
    finally:
        ACTIVE.reset(active)
    start=monotonic()
    meta=dict(http=None,request_id=None,requested=adapter.MODEL)
    failure=None
    try:
        status,rid,body=supervise(fixture,wire,max(0,LIMIT_SECONDS-(monotonic()-start)),key)
        meta.update(http=status,request_id=adapter._identifier(rid))
        book.capture(name,body,meta,monotonic()-start)
        if status!=200:
            failure="http"
        else:
            outcome,meta=adapter.normalize(json.loads(body,object_pairs_hook=unique),rid,visible)
            if meta.get("service_tier")!="default":failure="tier"
    except TimeoutError:
        failure="timeout"
    except (ValueError,RecursionError,OSError,TypeError):
        failure="transport_or_envelope"
    elapsed=monotonic()-start
    if elapsed>=LIMIT_SECONDS:
        failure="timeout"
    if failure or outcome.kind=="failed":
        raw=failed_text(book.recover(name).get("response",{}))
        outcome=classify(raw,visible,http=meta["http"],choices=0,complete=False,finish=None,
                         error=failure or outcome.reason)
    meta.update(**measured,seconds=elapsed,mode="x29" if live else "fixture",
                requested_tier="default",request_digest=digest(wire),
                response_digest=digest(outcome.parsed.raw),reason=outcome.reason)
    book.record_response(name,meta)
    return adapter.Result(outcome,meta)
