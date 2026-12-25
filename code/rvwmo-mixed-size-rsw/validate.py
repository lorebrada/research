"""Validate a model against rmem (flat.logs) or herd (herd.logs) final states.

usage: python3 validate.py {axiomatic|flat} [limit] [filter-substring]
Writes results/validate-<model>.tsv with one row per test.
"""
import os
import sys
import time
import signal
import multiprocessing as mp
import litmus
import logs

SUITE = os.environ.get('SUITE', '/tmp/litmus-tests-riscv')


def name_to_path():
    m = {}
    for root, _, files in os.walk(os.path.join(SUITE, 'tests', 'non-mixed-size')):
        for f in files:
            if f.endswith('.litmus'):
                p = os.path.join(root, f)
                try:
                    first = open(p).readline().split()
                    m.setdefault(first[1], p)
                except Exception:
                    pass
    return m


def state_key(test, out, keys):
    (rg, mm) = out
    regs = dict(rg)
    mem = dict(mm)
    vals = []
    for k in keys:
        if ':' in k:
            th, r = k.split(':')
            vals.append(regs[(int(th), litmus.reg(r))])
        else:
            vals.append(mem[k])
    return tuple(vals)


class Timeout(Exception):
    pass


def _alarm(*a):
    raise Timeout()


def check_one(args):
    model, name, path, ref_states, tmo = args
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(tmo)
    t0 = time.time()
    try:
        test = litmus.parse(open(path).read())
        if model == 'axiomatic':
            import axiomatic
            rule = os.environ.get('RULE') or None
            outs = axiomatic.Model(test, rule=rule).run()
        else:
            import flat
            outs = flat.Model(test, semantics=os.environ.get('SEM', 'manual')).run()
        signal.alarm(0)
    except litmus.Unsupported as e:
        signal.alarm(0)
        return (name, 'unsupported', str(e)[:60], time.time() - t0)
    except Timeout:
        return (name, 'timeout', '', time.time() - t0)
    except Exception as e:
        signal.alarm(0)
        import traceback
        return (name, 'error', repr(e)[:200] + ' ' + traceback.format_exc().replace('\n', ' | ')[-400:], time.time() - t0)
    keys = list(ref_states[0].keys()) if ref_states else []

    def val(v):
        if isinstance(v, tuple):
            return test.addr.get(v[1], -1)
        return v & litmus.XLEN_MASK
    ref = {tuple(val(s[k]) for k in keys) for s in ref_states}
    try:
        mine = {state_key(test, o, keys) for o in outs}
    except Exception as e:
        return (name, 'error', 'projection ' + repr(e)[:100], time.time() - t0)
    if mine == ref:
        return (name, 'same', '', time.time() - t0)
    extra = mine - ref
    missing = ref - mine
    return (name, 'DIFF', 'extra=%s missing=%s keys=%s' % (sorted(extra)[:4], sorted(missing)[:4], keys),
            time.time() - t0)


def main():
    model = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9
    filt = sys.argv[3] if len(sys.argv) > 3 else ''
    tmo = int(os.environ.get('TMO', '60'))
    logfile = 'herd.logs' if model == 'axiomatic' else 'flat.logs'
    ref = logs.parse_log(os.path.join(SUITE, 'model-results', logfile))
    n2p = name_to_path()
    jobs = []
    for name, (p, states) in sorted(ref.items()):
        if filt and not filt.startswith('@') and filt not in name:
            continue
        path = p and os.path.join(SUITE, p) or n2p.get(name)
        if not path or not os.path.exists(path):
            continue
        if filt.startswith('@') and filt[1:] not in open(path).read():
            continue
        jobs.append((model, name, path, states, tmo))
    jobs = jobs[:limit]
    os.makedirs('results', exist_ok=True)
    tag = os.environ.get('TAG') or model + (('-' + os.environ['RULE']) if os.environ.get('RULE') else '')
    out = open('results/validate-%s.tsv' % tag, 'w')
    counts = {}
    with mp.Pool(int(os.environ.get('NPROC', '2'))) as pool:
        for r in pool.imap_unordered(check_one, jobs, chunksize=4):
            counts[r[1]] = counts.get(r[1], 0) + 1
            out.write('\t'.join([r[0], r[1], '%.2f' % r[3], r[2]]) + '\n')
            out.flush()
    print(model, counts)


if __name__ == '__main__':
    main()
