"""Parse rmem (flat.logs) and herd (herd.logs) result logs of the RISC-V
litmus suite into {name: (path or None, set of states)}."""
import os
import re

SUITE = os.environ.get('SUITE', '/tmp/litmus-tests-riscv')


def parse_state_line(line):
    st = {}
    for part in line.strip().split(';'):
        part = part.strip()
        if not part:
            continue
        k, v = part.split('=')
        v = v.strip()
        try:
            st[k.strip()] = int(v, 0)
        except ValueError:
            st[k.strip()] = ('loc', v)
    return st


def parse_log(path):
    res = {}
    lines = open(path).read().split('\n')
    i = 0
    cur_path = None
    while i < len(lines):
        l = lines[i]
        if l.startswith('#Command line:'):
            cur_path = l.split()[-1]
        if l.startswith('Test '):
            name = l.split()[1]
            n = int(lines[i + 1].split()[1])
            states = []
            for k in range(n):
                states.append(parse_state_line(lines[i + 2 + k]))
            res[name] = (cur_path, states)
            cur_path = None
            i += 2 + n
            continue
        i += 1
    return res
