"""Run models on litmus tests and project final states onto observables."""
import sys
import litmus
from litmus import parse, observables, eval_cond


def project(test, outs):
    regs, locs = observables(test)
    res = set()
    for (rg, mm) in outs:
        r = dict(rg)
        m = dict(mm)
        res.add((tuple((k, r[k]) for k in regs), tuple((l, m[l]) for l in locs)))
    return res


def holds(test, state):
    rg, mm = state
    regs = dict(rg)
    mem = dict(mm)
    return eval_cond(test.cond, regs, mem, test)


def verdict(test, states):
    """'Ok' if the condition (exists) is satisfiable / forall holds."""
    sat = [holds(test, s) for s in states]
    if test.cond_kind == 'exists':
        return any(sat)
    if test.cond_kind == '~exists':
        return not any(sat)
    return all(sat)


def fmt_state(test, st):
    regs, mem = st
    parts = ['%d:x%d=0x%x' % (k[0], k[1], v) for k, v in regs]
    parts += ['%s=0x%x' % (l, v) for l, v in mem]
    return '; '.join(parts)


def run_axiomatic(test, rule=None, **kw):
    import axiomatic
    m = axiomatic.Model(test, rule=rule, **kw)
    return m.run()


if __name__ == '__main__':
    path = sys.argv[1]
    rule = sys.argv[2] if len(sys.argv) > 2 else None
    t = parse(open(path).read())
    outs = run_axiomatic(t, None if rule in (None, 'none') else rule)
    ps = project(t, outs)
    for s in sorted(ps):
        print(fmt_state(t, s), '  *' if holds(t, s) else '')
    print('condition', t.cond_kind, 'satisfied' if verdict(t, ps) else 'not satisfied')
