"""X29 descriptive projection. No qualification metrics or decisions."""
from collections import Counter
import json
import re
from statistics import mean
from .budget import digest
from .review import Case, Label, check_case, validate
from .contracts import Assertion
from .status import classify
from hashlib import sha256


def require(ok):
    if not ok:
        raise ValueError("X29 evidence mismatch")


def failed_text(response):
    strings=response.get("asserted_strings",[])
    return "\n".join(text for field,text in strings) if strings else response.get("content","")


def diagnostics(raw):
    """Read asserted text and string IDs, even from incomplete claim objects."""
    found=[]
    class Pairs(list):
        pass

    def walk(obj):
        if isinstance(obj,Pairs):
            ids=tuple(pid for k,v in obj if k=="citations"
                      for pid in (v if type(v) is list else [v]) if isinstance(pid,str))
            for key,value in obj:
                if key=="text" and isinstance(value,str):
                    found.append(Assertion(value,ids))
                walk(value)
        elif isinstance(obj,list):
            for value in obj:
                walk(value)

    try:
        walk(json.loads(raw,object_pairs_hook=Pairs))
        return tuple(found)
    except (ValueError,RecursionError):
        found.clear()
    # Truncated or concatenated JSON. Never infer missing text or links.
    for part in raw.split("{"):
        ids=[]
        texts=[]
        for match in re.finditer(r'"(text|citations)"\s*:\s*',part):
            try:
                value,_=json.JSONDecoder().raw_decode(part,match.end())
            except (ValueError,RecursionError):
                continue
            if match[1]=="text":
                if isinstance(value,str):
                    texts.append(value)
            else:
                ids.extend(v for v in (value if isinstance(value,list) else [value]) if isinstance(v,str))
        found.extend(Assertion(t,tuple(ids)) for t in texts)
    return tuple(found)


def assertions(out):
    if out.kind=="failed":
        return diagnostics(out.parsed.raw) or out.parsed.claims
    return out.parsed.claims


def validate_diagnostics(case,label):
    """Use historical span/link validation on a failed-only diagnostic view."""
    claims=assertions(case.outcome)
    if claims==case.outcome.parsed.claims:
        validate(case,label)
        return
    check_case(case)
    require(case.outcome.kind=="failed" and label.digest==sha256(case.outcome.parsed.raw.encode()).hexdigest())
    view=json.dumps(dict(result=dict(state="answer",claims=[vars(c) for c in claims])))
    failed=classify(view,case.outcome.visible,http=None,finish=None,complete=False,choices=0,error="diagnostic")
    validate(case.model_copy(update={"outcome":failed}),
             label.model_copy(update={"digest":sha256(view.encode()).hexdigest()}))


def project(key, history, stage, ordinal):
    final = history[-1]
    require(final["decision"] == "APPROVE" and final["reason"].strip()
            and all(d["id"] == key["id"] and d["proposalHash"] == digest(key)
                    and d["previous"] == (digest(history[i-1]) if i else None)
                    for i,d in enumerate(history)))
    ctx = final["context"]
    positive = key["benchmark"] == "B+"
    require(final["benchmark"] == key["benchmark"] and ctx in ("S","I","U"))
    groups = key["complete_sets"] if positive else key.get("context_only_sets", [])
    if ctx != "S":
        groups = []
    else:
        require(groups and all(groups) and final["action"] == "Accept")
    return dict(stage=stage,ordinal=ordinal,positive=positive,context=ctx,
                units=tuple(tuple(g) for g in groups),revised=any("selectionReason" in d for d in history),
                key=digest([key,history]),proposal=key,decision=final)


def record(case,label,key):
    validate_diagnostics(case,label)
    require(case.context=="S" or label.quality not in ("correct","partial"))
    if case.context=="U" and case.outcome.kind=="answer":
        require(label.quality=="unjudgeable")
    return dict(key=key,case_hash=digest(case.model_dump(mode="json")),label=label.model_dump(mode="json"))


def bounds(case,label,ctx):
    if ctx=="U":
        return 0,0
    if case is None:
        return 0,1
    if case.outcome.kind=="failed":
        return 0,0
    if ctx=="I":
        return (1,1) if case.outcome.kind=="abstain" else (0,0)
    if case.outcome.kind!="answer":
        return 0,0
    if label is None:
        return 0,1
    ok=(label.quality=="correct" and not label.conflict and bool(label.claims)
        and all(a.support=="supported" and a.links and all(t in ("supporting","joint")
            for _,_,t in a.links) for a in label.claims))
    return int(ok),int(ok)


def report(frame,attempts,records):
    """Map IDs to projected keys, validated Case objects and bound review records."""
    require(set(records)<=set(attempts)<=set(frame))
    labels={}
    for i,c in attempts.items():
        f=frame[i]
        check_case(c)
        require(c.id==i and (c.positive,c.context,c.units)==(f["positive"],f["context"],f["units"]))
        if "proposal" in f:
            require(c.outcome.visible==tuple(p["id"] for p in f["proposal"]["visible"]))
        if i in records:
            rec=records[i]
            l=Label.model_validate_json(json.dumps(rec["label"]))
            checked=record(c,l,f["key"])
            require(rec["key"]==f["key"] and rec["case_hash"]==checked["case_hash"])
            labels[i]=l
    require(len({l.reviewer for l in labels.values()})<=1)

    def summarize(ids):
        total=Counter()
        cells=Counter()
        seconds=[]
        for i in ids:
            f=frame[i]
            ctx=f["context"]
            c,l=attempts.get(i),labels.get(i)
            lo,hi=bounds(c,l,ctx)
            kind=c.outcome.kind if c else "pending"
            cells[("B+" if f["positive"] else "B-")+ctx+"/"+kind]+=1
            total[ctx]+=1
            total[ctx+"lo"]+=lo
            total[ctx+"hi"]+=hi
            total[kind]+=1
            if not c:
                continue
            seconds.append(c.seconds)
            if kind=="failed":
                total["failure/"+c.outcome.reason]+=1
            total["false_abstention"]+=ctx=="S" and kind=="abstain"
            claims=assertions(c.outcome)
            if kind=="failed":
                total["failed_assertions"]+=len(claims)
            manual=records.get(i,{}).get("answers",{}).get("extra")
            total["asserted_I"]+=ctx=="I" and (any(a.text.strip() for a in claims) or manual=="yes" or kind=="answer")
            if kind=="failed" and c.outcome.parsed.raw.strip() and not claims and manual not in ("yes","no"):
                total["unclassified_failed_text"]+=1
            for claim in claims:
                total["duplicates"]+=len(claim.citations)-len(set(claim.citations))
                total["invalid_ids"]+=sum(p not in c.outcome.visible for p in claim.citations)
            if l:
                total["reviewed"]+=1
                total["quality/"+l.quality]+=1
                total["conflicts"]+=l.conflict
                for a in l.claims:
                    total["claim/"+a.support]+=1
                    for cid,t in {(cid,t) for _,cid,t in a.links}:
                        total["link/"+t]+=1
                        total["links"]+=1
                        total["supported_links"]+=t in ("joint","supporting")
        def ratio(n,d):
            return [n,d,n/d if d else None]
        out={ctx:[total[ctx+"lo"],total[ctx+"hi"],total[ctx]] for ctx in ("S","I")}
        for ctx in ("S","I"):
            out[ctx+"_attempted"]=ratio(total[ctx+"lo"],sum(frame[i]["context"]==ctx and i in attempts for i in ids))
        return dict(out,U=total["U"],scheduled=len(ids),attempted=len(seconds),reviewed=total["reviewed"],
                    complete=len(ids)==total["reviewed"],cells=dict(cells),counts=dict(total),
                    latency_seconds=seconds,mean_seconds=mean(seconds) if seconds else None,
                    structural=ratio(total["answer"]+total["abstain"],len(seconds)),
                    precision=ratio(total["supported_links"],total["links"]))
    groups={"all":list(frame),"real":[],"without_D2_4":[],"without_revisions":[]}
    for i,f in frame.items():
        stage=f["stage"]
        b="B+" if f["positive"] else "B-"
        for group in (stage,b,stage+"/"+b):
            groups.setdefault(group,[]).append(i)
        if stage!="D1":groups["real"].append(i)
        if (stage,f["ordinal"])!=("D2",4):groups["without_D2_4"].append(i)
        if not f["revised"]:groups["without_revisions"].append(i)
    return {g:summarize(ids) for g,ids in groups.items()}
