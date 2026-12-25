"""Verdict of every model on the hand-written tests in tests/.

usage: python3 keytests.py [files...]
Prints A (the exists condition is reachable) or F (forbidden) per model.
"""
import sys
import glob
import time
import litmus
import axiomatic
import flat
from driver import project, verdict

MODELS = [('ax', 'ax', None), ('axL', 'ax', 'L'), ('axLfix', 'ax', 'Lfix'),
          ('axP', 'ax', 'P'), ('axPfix', 'ax', 'Pfix'), ('axS', 'ax', 'Pstar'),
          ('opM', 'op', 'manual'), ('opR', 'op', 'rmem2021')]


def verdicts(path):
    litmus.set_plain_annotations('rcsc')
    t = litmus.parse(open(path).read())
    row = {}
    for key, kind, opt in MODELS:
        if kind == 'ax':
            outs = axiomatic.Model(t, rule=opt).run()
        else:
            outs = flat.Model(t, semantics=opt).run()
        row[key] = 'A' if verdict(t, project(t, outs)) else 'F'
    return t.name, row


if __name__ == '__main__':
    files = sys.argv[1:] or sorted(glob.glob('tests/*.litmus'))
    print('%-8s ' % 'test' + ' '.join('%-6s' % k for k, _, _ in MODELS))
    for f in files:
        t0 = time.time()
        name, row = verdicts(f)
        print('%-8s ' % name + ' '.join('%-6s' % row[k] for k, _, _ in MODELS),
              '  (%.1fs)' % (time.time() - t0))
