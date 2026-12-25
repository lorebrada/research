"""Run every model on a set of generated tests and record discrepancies.

usage: python3 search.py family|family4|random [n] [seed] | dir <path> <tag>
Writes results/search-<kind>.jsonl, one record per test:
  name, sizes of outcome sets per model, and for each ordered pair of
  models (X, Y) one witness outcome allowed by X and not by Y.
"""
import json
import os
import sys
import signal
import time
import multiprocessing as mp

import litmus
import axiomatic
import flat
import gen

ALL_MODELS = [('ax', 'ax', None), ('axL', 'ax', 'L'), ('axLfix', 'ax', 'Lfix'),
              ('axP', 'ax', 'P'), ('axPfix', 'ax', 'Pfix'), ('axS', 'ax', 'Pstar'),
              ('opM', 'op', 'manual'), ('opR', 'op', 'rmem2021'),
              ('opMx', 'op', 'manual+amofix')]
_sel = os.environ.get('MODELS')
MODELS = [m for m in ALL_MODELS if not _sel or m[0] in _sel.split(',')]


class Timeout(Exception):
    pass


def _alarm(*a):
    raise Timeout()


def observed(test, out):
    """Project a full outcome on registers written by memory loads and on
    memory (registers that only hold addresses or constants are dropped)."""
    rg, mm = out
    regs = dict(rg)
    keep = []
    for tid, code in enumerate(test.code):
        for ins in code:
            if ins.op in ('load', 'lr', 'amo', 'sc') and ins.rd:
                keep.append((tid, ins.rd))
    keep = sorted(set(keep))
    return (tuple(('%d:x%d' % k, regs[k]) for k in keep), mm)


def run_one(args):
    name, text, tmo = args
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(tmo)
    t0 = time.time()
    rec = {'name': name}
    try:
        litmus.set_plain_annotations('rcsc')
        t = litmus.parse(text)
        sets = {}
        for key, kind, opt in MODELS:
            if kind == 'ax':
                outs = axiomatic.Model(t, rule=opt).run()
            else:
                sem, _, fix = opt.partition('+')
                outs = flat.Model(t, semantics=sem, amo_fix=bool(fix)).run()
            sets[key] = {observed(t, o) for o in outs}
        signal.alarm(0)
    except Timeout:
        rec['status'] = 'timeout'
        return rec
    except litmus.Unsupported as e:
        signal.alarm(0)
        rec['status'] = 'unsupported:' + str(e)
        return rec
    except Exception as e:
        signal.alarm(0)
        rec['status'] = 'error:' + repr(e)[:200]
        return rec
    rec['status'] = 'ok'
    rec['time'] = round(time.time() - t0, 3)
    rec['n'] = {k: len(v) for k, v in sets.items()}
    diffs = {}
    keys = [k for k, _, _ in MODELS]
    for a in keys:
        for b in keys:
            if a != b:
                d = sets[a] - sets[b]
                if d:
                    diffs['%s-%s' % (a, b)] = [list(map(list, x[0])) + [list(map(list, x[1]))]
                                               for x in sorted(d)[:2]]
                    diffs['%s-%s#' % (a, b)] = len(d)
    rec['diffs'] = diffs
    rec['sets'] = {k: sorted(json.dumps([list(map(list, x[0])), list(map(list, x[1]))])
                             for x in v) for k, v in sets.items()}
    return rec


def main():
    kind = sys.argv[1]
    tag = kind
    if kind == 'family':
        tests = gen.family(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif kind == 'family4':
        tests = gen.family4()
    elif kind == 'dir':
        import glob
        tests = []
        for p in sorted(glob.glob(sys.argv[2] + '/*.litmus')):
            text = open(p).read()
            tests.append((text.split('\n', 1)[0].split()[1], text))
        tag = sys.argv[3]
    elif kind == 'random':
        n = int(sys.argv[2])
        seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        tests = gen.random_tests(n, seed)
    else:
        raise SystemExit('kind?')
    tmo = int(os.environ.get('TMO', '120'))
    os.makedirs('results', exist_ok=True)
    if kind != 'dir':
        os.makedirs('results/tests-' + tag, exist_ok=True)
        for nm, text in tests:
            open('results/tests-%s/%s.litmus' % (tag, nm.replace('/', '_')), 'w').write(text)
    out = open('results/search-%s.jsonl' % tag, 'w')
    stats = {}
    with mp.Pool(int(os.environ.get('NPROC', '2'))) as pool:
        for rec in pool.imap_unordered(run_one, [(n, t, tmo) for n, t in tests], chunksize=2):
            out.write(json.dumps(rec) + '\n')
            out.flush()
            stats[rec['status']] = stats.get(rec['status'], 0) + 1
    print(tag, len(tests), stats)


if __name__ == '__main__':
    main()
