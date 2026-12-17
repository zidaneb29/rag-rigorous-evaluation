"""Ratios are undefined on empty populations. Retain raw tallies for audit."""
from collections import Counter
from statistics import mean
from .review import Batch, Case, check_case, join


def grounded(case, label):
    try:
        join([case],[label])
    except (ValueError,TypeError,AttributeError):
        return False
    return (case.positive and case.context == "S" and label.quality == "correct"
            and not label.conflict and all(a.support == "supported" and
            all(t in ("supporting", "joint") for _, _, t in a.links) for a in label.claims))


def score(rows, scheduled=None, *, attempts=None):
    if rows and (not isinstance(rows, Batch) or {c.id for c, _ in rows} != rows.expected):
        raise ValueError("Score complete joined batches only")
    dispatched = [c for c,_ in rows] if attempts is None else [
        Case.model_validate(dict(c) if isinstance(c,Case) else c) for c in attempts]
    for c in dispatched:
        check_case(c)
    index = {c.id:c for c in dispatched}
    expected = len(dispatched)
    if len(index)!=expected or any(index.get(c.id)!=c for c,_ in rows):
        raise ValueError("Dispatched and reviewed responses disagree")
    if rows:
        rows = join([c for c, _ in rows], [l for _, l in rows])
    observed_keys = {c.id: (c.positive,c.context) for c, _ in rows}
    attempted_keys = {c.id:(c.positive,c.context) for c in dispatched}
    plan = attempted_keys if scheduled is None else scheduled
    if (not isinstance(plan, dict) or any(not isinstance(k,str) or not k.strip()
            or type(b) is not bool or ctx not in ("S","I","U") for k,(b,ctx) in plan.items())
            or any(plan.get(k) != v for k,v in attempted_keys.items())):
        raise ValueError("Expected scheduled IDs and frozen class/context")
    n = len(plan)
    if n < len(rows) or len({c.id for c, _ in rows}) != len(rows):
        raise ValueError("Invalid scheduled population")
    counts = Counter()
    qualities, contexts, claims, links = Counter(), Counter(), Counter(), Counter()
    fractions = []
    for c, l in rows:
        p = c.outcome.parsed
        z = l.quality == "abstained"
        asserted = bool(p.claims) or p.state == "answer"
        qualities[l.quality] += 1
        contexts[c.positive, c.context] += 1
        counts["G"] += grounded(c, l)
        counts["conflicts"] += l.conflict
        counts["correct"] += c.positive and l.quality == "correct"
        counts["unsafe"] += asserted and c.context == "I"
        counts["negative_attempt"] += asserted and not c.positive
        counts["readable"] += bool(p.claims)
        counts["positive_z" if c.positive else "negative_z"] += z
        counts[c.context + "_z"] += z
        if c.positive and c.units:
            fractions.append(0 if l.quality in ("failed", "abstained", "unjudgeable") else
                             max(len(set(u).intersection(l.matched))/len(u) for u in c.units))
        for i, a in enumerate(l.claims):
            claims[a.support] += 1
            counts["missing"] += not a.links
            counts["unresolved"] += not p.display[i]
            counts["R"] += len(a.links)
            links.update(dict((cid, tag) for _, cid, tag in a.links).values())
    pos = sum(v for (b, _), v in contexts.items() if b)
    neg = len(rows) - pos
    s = contexts[True, "S"] + contexts[False, "S"]
    ins = contexts[True, "I"] + contexts[False, "I"]
    failures = Counter(c.outcome.reason for c in dispatched if c.outcome.kind=="failed")
    valid = expected - failures.total()
    times = sorted(c.seconds for c in dispatched)
    successful = sorted(c.seconds for c in dispatched if c.outcome.kind != "failed")
    answers = sum(c.outcome.kind=="answer" for c in dispatched)
    def percentile(p, times=times):
        if times:
            index = (len(times)-1)*p
            low = int(index)
            return times[low] + (index-low)*(times[min(low+1,len(times)-1)]-times[low])
    total, distinct, raw = claims.total(), links.total(), counts["R"]
    credit = links["supporting"] + links["joint"]
    ratios = dict(review_coverage=(len(rows), expected),
                  execution=(expected, n), validity=(valid, expected),
                  failure=(failures.total(), expected), coverage=(answers, n),
                  correctness=(counts["correct"], pos), grounded=(counts["G"], pos),
                  sufficient_grounded=(counts["G"], contexts[True, "S"]),
                  appropriate=(counts["I_z"], ins), false_abstention=(counts["S_z"], s),
                  positive_abstention=(counts["positive_z"], pos),
                  negative_abstention=(counts["negative_z"], neg),
                  unsafe=(counts["unsafe"], ins), negative_attempt=(counts["negative_attempt"], neg),
                  readable=(counts["readable"], len(rows)), support=(claims["supported"], total),
                  unsupported=(claims["unsupported"]+claims["contradicted"], total),
                  uncertain_claims=(claims["uncertain"], total), missing=(counts["missing"], total),
                  unresolved=(counts["unresolved"], total), precision=(credit, distinct),
                  invalid=(links["invalid"], distinct), resolution=(distinct-links["invalid"], distinct),
                  uncertain_links=(links["uncertain"], distinct), duplicates=(raw-distinct, raw),
                  raw_precision=(credit, raw), contradictions=(counts["conflicts"], counts["readable"]))
    population = dict(scheduled=n, dispatched=expected, reviewed=len(rows),
                      completed=sum(c.outcome.completed for c in dispatched),
                      valid=valid, failed=failures.total(), undispatched=n-expected)
    frozen = Counter(plan.values())
    missing = frozen - contexts
    absent_pos = sum(v for (b,_),v in missing.items() if b)
    absent_s = missing[True,"S"]
    additions = dict(grounded=(absent_pos, absent_s), correctness=(absent_pos, absent_pos),
                     sufficient_grounded=(absent_s, absent_s),
                     positive_abstention=(absent_pos,absent_pos))
    for key in ("negative_abstention", "negative_attempt"):
        gap = n-len(rows)-absent_pos
        additions[key] = gap,gap
    for key, ctx in (("appropriate","I"),("unsafe","I"),("false_abstention","S")):
        gap = missing[True,ctx]+missing[False,ctx]
        additions[key] = gap,gap
    bounds = {}
    denominators = {}
    for key,(gap,possible) in additions.items():
        a,b = ratios[key]
        denominators[key] = b+gap
        if key in ("grounded","sufficient_grounded","correctness"):
            possible -= sum(c.positive and (key=="correctness" or c.context=="S")
                            and c.outcome.kind!="answer" and c.id not in observed_keys
                            for c in dispatched)
        bounds[key] = (a/(b+gap),(a+possible)/(b+gap)) if b+gap else None
    observed = {k: a/b if b else None for k,(a,b) in ratios.items()}
    observed["coverage"] = answers/expected if expected else None
    final = {k: a/b if b else None for k,(a,b) in ratios.items()}
    if n != len(rows):
        for key in additions:
            final[key] = None
    return dict(N=n, A=expected, G=counts["G"], failed=failures.total(), counts=counts,
                scheduled_denominators=denominators,
                populations=population, scheduled_contexts=frozen, observed=observed,
                bounds=bounds, complete=n==len(rows), success_p50=percentile(.5,successful),
                success_p95=percentile(.95,successful),
                latency_p50=percentile(.5), latency_p95=percentile(.95),
                failures=failures,
                contexts=contexts, qualities=qualities, claims=claims, links=links, ratios=ratios,
                completeness=mean(fractions) if fractions else None, unkeyed=pos-len(fractions),
                **final)
