"""Verification suite for the paper on the mixed-size RSW gap of RVWMO.

    python verify.py          # key tests on every model, a sample of the generated tests
                              # re-run and compared with results/, and the claims of the
                              # paper checked on the stored results (about a minute)
    python verify.py --full   # re-run every generated test (several hours on two cores)

Python 3.8 or later, standard library only.
"""
import gzip
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import litmus      # noqa: E402
import axiomatic   # noqa: E402
import flat        # noqa: E402
import gen         # noqa: E402
from driver import project, verdict   # noqa: E402
from search import observed           # noqa: E402

MODELS = {
    'ax': ('ax', None), 'axL': ('ax', 'L'), 'axLfix': ('ax', 'Lfix'), 'axP': ('ax', 'P'),
    'axPfix': ('ax', 'Pfix'), 'axS': ('ax', 'Pstar'),
    'opM': ('op', ('manual', False)), 'opR': ('op', ('rmem2021', False)),
    'opMx': ('op', ('manual', True)),
}

# expected verdicts, in the order of ORDER: A = the outcome is allowed, F = forbidden
ORDER = ['ax', 'axL', 'axLfix', 'axP', 'axPfix', 'axS', 'opM', 'opR', 'opMx']
EXPECTED = {
    'KI-19': 'A F F F F F F F F',
    'KI-20': 'A F F F F F F F F',
    'KI-21': 'A F F F F F F A F',
    'NEW-1': 'A A A F F F F F F',
    'NEW-2': 'A A A A A F F F F',
    'AMO-1': 'A A A A A A F F A',
}


def run(t, key):
    kind, opt = MODELS[key]
    if kind == 'ax':
        return axiomatic.Model(t, rule=opt).run()
    sem, fix = opt
    return flat.Model(t, semantics=sem, amo_fix=fix).run()


def key_tests():
    litmus.set_plain_annotations('rcsc')
    ok = True
    for name, exp in EXPECTED.items():
        t = litmus.parse((HERE / 'tests' / ('%s.litmus' % name)).read_text())
        got = ' '.join('A' if verdict(t, project(t, run(t, k))) else 'F' for k in ORDER)
        flag = 'ok' if got == exp else 'MISMATCH'
        ok &= got == exp
        print('  %-6s %s   %s' % (name, got, flag))
    return ok


def load(kind):
    p = HERE / 'results' / ('search-%s.jsonl' % kind)
    opener = open if p.exists() else (lambda q, *a: gzip.open(str(q) + '.gz', 'rt'))
    with opener(p) as fh:
        return {json.loads(l)['name']: json.loads(l) for l in fh}


def generated():
    return {'family': gen.family(), 'family4': gen.family4(), 'random': gen.random_tests(3000, 7)}


def sample_rerun(full):
    litmus.set_plain_annotations('rcsc')
    ok = True
    for kind, tests in generated().items():
        stored = load(kind)
        step = 1 if full else max(1, len(tests) // 25)
        picked = tests[::step]
        t0 = time.time()
        bad = 0
        for nm, text in picked:
            rec = stored[nm]
            t = litmus.parse(text)
            for key, want in rec['sets'].items():
                got = sorted(json.dumps([list(map(list, x[0])), list(map(list, x[1]))])
                             for x in {observed(t, o) for o in run(t, key)})
                if got != want:
                    bad += 1
                    print('  MISMATCH', kind, nm, key)
        ok &= bad == 0
        print('  %-8s %5d of %5d tests re-run, %d mismatches (%.0f s)'
              % (kind, len(picked), len(tests), bad, time.time() - t0))
    return ok


def claims():
    """The relations between the models that the paper states, on all stored results."""
    sys.path.insert(0, str(HERE / 'paper'))
    import make_tables
    for kind in ['family', 'family4', 'random']:
        recs = list(load(kind).values())
        for r in recs:
            r['S'] = {k: set(v) for k, v in r['sets'].items()}
        make_tables.check(recs, kind)
        diff = lambda a, b: sum(1 for r in recs if r['S'][a] != r['S'][b])
        if kind != 'random':
            assert diff('axS', 'opM') == 0, kind
        else:
            assert diff('axS', 'opMx') == 0
        print('  %-8s %5d tests: RVWMO %d, rule L %d, rule P %d, rule C %d differ from the machine'
              % (kind, len(recs), diff('ax', 'opM'), diff('axL', 'opM'), diff('axP', 'opM'),
                 diff('axS', 'opM')))
    return True


def main():
    full = '--full' in sys.argv
    print('key tests (%s)' % ' '.join(ORDER))
    a = key_tests()
    print('generated tests')
    b = sample_rerun(full)
    print('claims of the paper on the stored results')
    c = claims()
    if not (a and b and c):
        raise SystemExit('verification FAILED')
    print('all checks passed')


if __name__ == '__main__':
    main()
