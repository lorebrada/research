"""Generators of mixed-size litmus tests.

family(): a structured family built around the mixed-size RSW pattern.
  Hart 0 (observer):  lw a0,0(s0) ; fence rw,rw ; sw t1,0(s1)
  Hart 1 (worker):    [pre] A [mid] M chain B
  A and M are two loads of y (8 bytes) that may read the same write for
  the bytes they share; the chain carries M's value (or M's position) to
  the store B to x that hart 0 observes.

random_tests(): uniform random two-hart programs over a small mixed-size
  instruction grammar, for discrepancies outside the structured family.
"""
import itertools
import random

HEADER = '''RISCV {name}
"{desc}"
{{
uint64_t x; uint64_t y; uint64_t z; uint64_t w;
0:s0=x; 0:s1=y; 0:s2=z;
1:s0=x; 1:s1=y; 1:s2=z; 1:s3=w;
}}
'''

OBS = ['li t1,1', 'lw a0,0(s0)', 'fence rw,rw', 'sw t1,0(s1)']

AM_PAIRS = {
    'ld.lw4': ('ld a1,0(s1)', 'lw a2,4(s1)'),      # KI-20 shape
    'ld.lw0': ('ld a1,0(s1)', 'lw a2,0(s1)'),      # shared bytes written by hart 0
    'lw4.ld': ('lw a1,4(s1)', 'ld a2,0(s1)'),      # A inside M
    'ld.lh6': ('ld a1,0(s1)', 'lh a2,6(s1)'),      # 2-byte M
    'ld.ld':  ('ld a1,0(s1)', 'ld a2,0(s1)'),      # same size (control)
    'lw4.lw4': ('lw a1,4(s1)', 'lw a2,4(s1)'),    # same size (control)
}

PRE = {
    'none': [],
    'st4': ['sw t1,4(s1)'],                        # KI-21 shape
}

MID = {
    'none': [],
    'fence.r.r': ['fence r,r'],
    'amo.z': ['amoswap.w a6,t1,0(s2)'],
}

# chain links. Each takes the register holding the current value (cur)
# and a fresh-name counter; returns (instructions, new_cur, terminal_ok)
# Nonterminal links produce a new value register; the chain ends with a
# terminal link that writes x.


def link_addr_ld(cur, n):
    t, s, r = 't%d' % (3 + n % 3), 's%d' % (4 + n), 'a%d' % (3 + n)
    return ['xor %s,%s,%s' % (t, cur, cur), 'add %s,s2,%s' % (s, t), 'lw %s,0(%s)' % (r, s)], r


def link_data_rfi(cur, n):
    t, r = 't%d' % (3 + n % 3), 'a%d' % (3 + n)
    return ['addi %s,%s,1' % (t, cur), 'sw %s,0(s3)' % t, 'lw %s,0(s3)' % r], r


def link_addr_rfi(cur, n):
    t, s, r = 't%d' % (3 + n % 3), 's%d' % (4 + n), 'a%d' % (3 + n)
    return ['xor %s,%s,%s' % (t, cur, cur), 'add %s,s3,%s' % (s, t), 'sw t1,0(%s)' % s,
            'lw %s,0(s3)' % r], r


def link_data_amo(cur, n):
    t, r = 't%d' % (3 + n % 3), 'a%d' % (3 + n)
    return ['addi %s,%s,1' % (t, cur), 'amoswap.w %s,%s,0(s3)' % ('a7', t), 'lw %s,0(s3)' % r], r


def link_fence(cur, n):
    r = 'a%d' % (3 + n)
    return ['fence r,r', 'lw %s,0(s2)' % r], r


def link_ctrl_ld(cur, n):
    r = 'a%d' % (3 + n)
    lab = 'L%d' % n
    return ['bne %s,x0,%s' % (cur, lab), '%s:' % lab, 'lw %s,0(s2)' % r], r


NONTERM = {
    'addr-ld': link_addr_ld,
    'data-rfi': link_data_rfi,
    'addr-rfi': link_addr_rfi,
    'data-amo': link_data_amo,
    'fence-ld': link_fence,
    'ctrl-ld': link_ctrl_ld,
}


def term_addr(cur):
    return ['xor t6,%s,%s' % (cur, cur), 'add s11,s0,t6', 'sw t1,0(s11)']


def term_data(cur):
    return ['addi t6,%s,1' % cur, 'sw t6,0(s0)']


def term_ctrl(cur):
    return ['bne %s,x0,LE' % cur, 'LE:', 'sw t1,0(s0)']


def term_fence(cur):
    return ['fence r,w', 'sw t1,0(s0)']


def term_rl(cur):
    return ['sw.rl t1,0(s0)']


def term_addrpo(cur):
    # address dependency to an unrelated access, then the store (rule 13)
    return ['xor t6,%s,%s' % (cur, cur), 'add s11,s2,t6', 'lw a7,0(s11)', 'sw t1,0(s0)']


TERM = {
    'addr': term_addr,
    'data': term_data,
    'ctrl': term_ctrl,
    'fence': term_fence,
    'rl': term_rl,
    'addr-po': term_addrpo,
}


def render(name, desc, p0, p1):
    rows = max(len(p0), len(p1))
    p0 = p0 + [''] * (rows - len(p0))
    p1 = p1 + [''] * (rows - len(p1))
    w0 = max(len(s) for s in p0 + ['P0']) + 1
    w1 = max(len(s) for s in p1 + ['P1']) + 1
    out = HEADER.format(name=name, desc=desc)
    out += ' %s| %s;\n' % ('P0'.ljust(w0), 'P1'.ljust(w1))
    for a, b in zip(p0, p1):
        out += ' %s| %s;\n' % (a.ljust(w0), b.ljust(w1))
    out += 'exists (0:a0=1)\n'
    return out


def worker(pre, am, mid, chain, term):
    A, M = AM_PAIRS[am]
    prog = ['li t1,1'] + PRE[pre] + [A] + MID[mid] + [M]
    cur = 'a2'
    for n, l in enumerate(chain):
        ins, cur = NONTERM[l](cur, n)
        prog += ins
    prog += TERM[term](cur)
    return prog


def family(max_chain=2):
    tests = []
    for pre in PRE:
        for am in AM_PAIRS:
            for mid in MID:
                for k in range(max_chain + 1):
                    for chain in itertools.product(sorted(NONTERM), repeat=k):
                        for term in TERM:
                            nm = 'F+%s+%s+%s+%s+%s' % (pre, am, mid, '-'.join(chain) or 'direct', term)
                            p1 = worker(pre, am, mid, list(chain), term)
                            tests.append((nm, render(nm, 'structured family', OBS, p1)))
    return tests


# ----------------------------------------------------------------------
# random generator

LOCS = [('s1', 8), ('s2', 8)]


def rand_mem(rng, h, regs):
    """A random memory instruction on y or z (hart h)."""
    base, _ = rng.choice(LOCS)
    kind = rng.choice(['ld', 'lw', 'lw4', 'lh', 'sw', 'sw4', 'sd', 'sh', 'amo'])
    dst = 'a%d' % rng.randint(1, 5)
    src = rng.choice(['t1'] + regs) if regs else 't1'
    if kind == 'ld':
        return 'ld %s,0(%s)' % (dst, base), dst
    if kind == 'lw':
        return 'lw %s,0(%s)' % (dst, base), dst
    if kind == 'lw4':
        return 'lw %s,4(%s)' % (dst, base), dst
    if kind == 'lh':
        return 'lh %s,%d(%s)' % (dst, rng.choice([0, 2, 4, 6]), base), dst
    if kind == 'sw':
        return 'sw %s,0(%s)' % (src, base), None
    if kind == 'sw4':
        return 'sw %s,4(%s)' % (src, base), None
    if kind == 'sd':
        return 'sd %s,0(%s)' % (src, base), None
    if kind == 'sh':
        return 'sh %s,%d(%s)' % (src, rng.choice([0, 2, 4, 6]), base), None
    return 'amoswap.w %s,%s,%s(%s)' % (dst, src, rng.choice(['0', '4']), base), dst


def random_worker(rng, length):
    prog = ['li t1,1']
    loaded = []
    for k in range(length):
        r = rng.random()
        if loaded and r < 0.25:
            # address dependency into the next memory access
            cur = rng.choice(loaded)
            prog += ['xor t3,%s,%s' % (cur, cur), 'add s%d,s2,t3' % (4 + k)]
            ins, dst = rand_mem(rng, 1, loaded)
            # retarget the access through the dependent base
            parts = ins.rsplit('(', 1)
            ins = parts[0] + '(s%d)' % (4 + k)
            prog.append(ins)
        elif loaded and r < 0.35:
            cur = rng.choice(loaded)
            prog += ['addi t4,%s,1' % cur]
            prog.append(rng.choice(['sw t4,0(s2)', 'sw t4,4(s1)', 'sd t4,0(s2)']))
            dst = None
        elif r < 0.45:
            prog.append(rng.choice(['fence r,r', 'fence r,w', 'fence w,w', 'fence rw,rw',
                                    'fence.tso']))
            dst = None
        else:
            ins, dst = rand_mem(rng, 1, loaded)
            prog.append(ins)
        if dst and dst not in loaded:
            loaded.append(dst)
    # final observed store, maybe dependent
    if loaded and rng.random() < 0.7:
        cur = rng.choice(loaded)
        prog += rng.choice([term_addr, term_data, term_ctrl, term_addrpo])(cur)
    else:
        prog += rng.choice([['sw t1,0(s0)'], ['fence r,w', 'sw t1,0(s0)'], ['sw.rl t1,0(s0)']])
    return prog


OBSERVERS = [
    ['li t1,1', 'lw a0,0(s0)', 'fence rw,rw', 'sw t1,0(s1)'],
    ['li t1,1', 'lw a0,0(s0)', 'fence rw,rw', 'sw t1,4(s1)'],
    ['li t1,1', 'lw a0,0(s0)', 'fence rw,rw', 'sd t1,0(s1)'],
    ['li t1,1', 'lw a0,0(s0)', 'fence rw,rw', 'sw t1,0(s2)'],
    ['li t1,1', 'lw a0,0(s0)', 'fence rw,rw', 'sh t1,6(s1)'],
]


def random_tests(n, seed=1, lo=3, hi=7):
    rng = random.Random(seed)
    out = []
    for k in range(n):
        p0 = rng.choice(OBSERVERS)
        p1 = random_worker(rng, rng.randint(lo, hi))
        nm = 'R%d' % k
        out.append((nm, render(nm, 'random seed %d' % seed, p0, p1)))
    return out


# ----------------------------------------------------------------------
# family 4: a second mixed-size pair (n, n2) on z in the middle of the
# chain from m to the final store, as in NEW-2.
AM2 = {
    'ld.lw4': ('ld a1,0(s1)', 'lw a2,4(s1)'),
    'ld.lw0': ('ld a1,0(s1)', 'lw a2,0(s1)'),
    'ld.lh6': ('ld a1,0(s1)', 'lh a2,6(s1)'),
}
M2N = {
    'rfi': (['addi t2,a2,1', 'sw t2,0(s2)'], 's2'),
    'amo': (['addi t2,a2,1', 'amoswap.w a6,t2,0(s2)'], 's2'),
    'fence': (['fence r,r'], 's2'),
    'addr': (['xor t2,a2,a2', 'add s5,s2,t2'], 's5'),
}
NM4 = {
    'ld.lw4': ('ld a3,0(%s)', 'lw a4,4(%s)'),
    'ld.lh6': ('ld a3,0(%s)', 'lh a4,6(%s)'),
    'ld.lw0': ('ld a3,0(%s)', 'lw a4,0(%s)'),
}


def family4(max_chain=1):
    tests = []
    for am in AM2:
        for m2n in M2N:
            for nm4 in NM4:
                for k in range(max_chain + 1):
                    for chain in itertools.product(sorted(NONTERM), repeat=k):
                        for term in TERM:
                            A, M = AM2[am]
                            ins, base = M2N[m2n]
                            N, N2 = NM4[nm4]
                            prog = ['li t1,1', A, M] + ins + [N % base, N2 % base]
                            cur = 'a4'
                            for n, l in enumerate(chain):
                                lins, cur = NONTERM[l](cur, n + 2)
                                prog += lins
                            prog += TERM[term](cur)
                            nm = 'K+%s+%s+%s+%s+%s' % (am, m2n, nm4, '-'.join(chain) or 'direct', term)
                            tests.append((nm, render(nm, 'fourth family', OBS, prog)))
    return tests
