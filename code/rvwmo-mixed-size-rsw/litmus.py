"""Parser for RISC-V litmus tests in the herd/rmem format.

Produces a Test with per-hart instruction lists, initial registers,
memory layout and the final condition. Only the instruction subset used
by the RVWMO litmus suite (plus the Zalasr annotations) is supported;
anything else raises Unsupported.
"""
import re

XLEN_MASK = (1 << 64) - 1


class Unsupported(Exception):
    pass


ABI = {'zero': 0, 'ra': 1, 'sp': 2, 'gp': 3, 'tp': 4, 't0': 5, 't1': 6, 't2': 7,
       's0': 8, 'fp': 8, 's1': 9, 'a0': 10, 'a1': 11, 'a2': 12, 'a3': 13, 'a4': 14,
       'a5': 15, 'a6': 16, 'a7': 17, 's2': 18, 's3': 19, 's4': 20, 's5': 21,
       's6': 22, 's7': 23, 's8': 24, 's9': 25, 's10': 26, 's11': 27, 't3': 28,
       't4': 29, 't5': 30, 't6': 31}


def reg(name):
    name = name.strip().lower()
    if name in ABI:
        return ABI[name]
    m = re.fullmatch(r'x(\d+)', name)
    if m and int(m.group(1)) < 32:
        return int(m.group(1))
    raise Unsupported('bad register ' + name)


SIZES = {'b': 1, 'h': 2, 'w': 4, 'd': 8}
TYPE_SIZES = {'uint8_t': 1, 'int8_t': 1, 'uint16_t': 2, 'int16_t': 2,
              'uint32_t': 4, 'int32_t': 4, 'int': 4, 'uint64_t': 8,
              'int64_t': 8, 'long': 8}


class Instr:
    """A decoded instruction.

    op: one of 'alu', 'load', 'store', 'lr', 'sc', 'amo', 'fence', 'fencei',
        'fencetso', 'branch', 'nop'
    """
    __slots__ = ('op', 'text', 'rd', 'rs1', 'rs2', 'imm', 'size', 'signed', 'aq',
                 'rl', 'alu', 'amo', 'pr', 'pw', 'sr', 'sw', 'target', 'rcpc')

    def __init__(self, op, text, **kw):
        self.op = op
        self.text = text
        self.rd = kw.get('rd')
        self.rs1 = kw.get('rs1')
        self.rs2 = kw.get('rs2')
        self.imm = kw.get('imm', 0)
        self.size = kw.get('size')
        self.signed = kw.get('signed', True)
        self.aq = kw.get('aq', False)
        self.rl = kw.get('rl', False)
        self.alu = kw.get('alu')
        self.amo = kw.get('amo')
        self.pr = kw.get('pr', False)
        self.pw = kw.get('pw', False)
        self.sr = kw.get('sr', False)
        self.sw = kw.get('sw', False)
        self.target = kw.get('target')
        # RCpc: annotations on plain loads/stores in the historical litmus
        # suite (lw.aq, sw.rl) were RCpc; Zalasr (2025) makes them RCsc.
        self.rcpc = kw.get('rcpc', False)

    # static register information (x0 is never a source or destination)
    def srcs(self):
        if self.op == 'alu':
            return [r for r in (self.rs1, self.rs2) if r is not None and r != 0]
        if self.op in ('load', 'lr'):
            return [self.rs1] if self.rs1 else []
        if self.op in ('store', 'sc', 'amo'):
            return [r for r in (self.rs1, self.rs2) if r]
        if self.op == 'branch':
            return [r for r in (self.rs1, self.rs2) if r]
        return []

    def addr_srcs(self):
        if self.op in ('load', 'lr', 'store', 'sc', 'amo'):
            return [self.rs1] if self.rs1 else []
        return []

    def data_srcs(self):
        if self.op in ('store', 'sc', 'amo'):
            return [self.rs2] if self.rs2 else []
        return []

    def dsts(self):
        if self.op in ('alu', 'load', 'lr', 'sc', 'amo') and self.rd:
            return [self.rd]
        return []

    def carries(self):
        # RVWMO: non-memory instructions carry a dependency from every
        # source to every destination; memory instructions do not.
        return self.op == 'alu'

    def is_mem(self):
        return self.op in ('load', 'store', 'lr', 'sc', 'amo')

    def __repr__(self):
        return self.text


# Annotated plain loads/stores: RCpc (historical litmus suite) or RCsc
# (ratified Zalasr). Set with set_plain_annotations('rcpc'|'rcsc').
RCPC_PLAIN = [True]


def set_plain_annotations(kind):
    RCPC_PLAIN[0] = (kind == 'rcpc')


MEM_RE = re.compile(r'^\s*(-?\w*)\s*\(\s*(\w+)\s*\)\s*$')


def parse_mem(arg):
    m = MEM_RE.match(arg)
    if not m:
        raise Unsupported('bad memory operand ' + arg)
    off = m.group(1)
    off = int(off, 0) if off not in ('', None) else 0
    return off, reg(m.group(2))


def parse_imm(s):
    return int(s.strip(), 0)


def split_args(s):
    return [a.strip() for a in s.split(',')] if s.strip() else []


def decode(text, labels_after):
    """Decode one instruction. labels_after: set of labels that are defined
    immediately after this instruction (used to accept branches to the next
    instruction only)."""
    t = text.strip()
    if not t:
        return None
    parts = t.split(None, 1)
    mn = parts[0].lower()
    args = split_args(parts[1]) if len(parts) > 1 else []

    def ann(suffixes):
        aq = 'aq' in suffixes
        rl = 'rl' in suffixes
        return aq, rl

    if mn in ('nop',):
        return Instr('nop', t)
    if mn == 'li':
        return Instr('alu', t, rd=reg(args[0]), rs1=0, imm=parse_imm(args[1]), alu='addi')
    if mn == 'mv':
        return Instr('alu', t, rd=reg(args[0]), rs1=reg(args[1]), imm=0, alu='addi')
    if mn in ('addi', 'ori', 'xori', 'andi', 'slli', 'srli'):
        return Instr('alu', t, rd=reg(args[0]), rs1=reg(args[1]), imm=parse_imm(args[2]), alu=mn)
    if mn in ('add', 'sub', 'xor', 'or', 'and', 'sll', 'srl'):
        return Instr('alu', t, rd=reg(args[0]), rs1=reg(args[1]), rs2=reg(args[2]), alu=mn)
    if mn in ('bne', 'beq', 'blt', 'bge', 'bltu', 'bgeu'):
        tgt = args[2]
        if tgt not in labels_after:
            raise Unsupported('branch to a non-adjacent label')
        return Instr('branch', t, rs1=reg(args[0]), rs2=reg(args[1]), target=tgt)
    if mn == 'fence.i':
        return Instr('fencei', t)
    if mn == 'fence.tso':
        return Instr('fencetso', t)
    if mn == 'fence':
        if len(args) == 0:
            args = ['rw', 'rw']
        if len(args) != 2:
            raise Unsupported('fence ' + t)
        p, s = args[0].lower(), args[1].lower()
        return Instr('fence', t, pr='r' in p, pw='w' in p, sr='r' in s, sw='w' in s)

    segs = mn.split('.')
    base = segs[0]
    suff = segs[1:]
    # loads: lb lh lw ld lbu lhu lwu (+ .aq / .aq.rl / .aqrl)
    m = re.fullmatch(r'l([bhwd])(u?)', base)
    if m and base not in ('lr',):
        size = SIZES[m.group(1)]
        aqrl = set()
        for s in suff:
            if s == 'aqrl':
                aqrl |= {'aq', 'rl'}
            else:
                aqrl.add(s)
        if aqrl - {'aq', 'rl'}:
            raise Unsupported(t)
        aq, rl = ann(aqrl)
        off, rs1 = parse_mem(args[1])
        return Instr('load', t, rd=reg(args[0]), rs1=rs1, imm=off, size=size,
                     signed=(m.group(2) == ''), aq=aq, rl=rl, rcpc=RCPC_PLAIN[0])
    m = re.fullmatch(r's([bhwd])', base)
    if m:
        size = SIZES[m.group(1)]
        aqrl = set()
        for s in suff:
            if s == 'aqrl':
                aqrl |= {'aq', 'rl'}
            else:
                aqrl.add(s)
        if aqrl - {'aq', 'rl'}:
            raise Unsupported(t)
        aq, rl = ann(aqrl)
        off, rs1 = parse_mem(args[1])
        return Instr('store', t, rs2=reg(args[0]), rs1=rs1, imm=off, size=size, aq=aq, rl=rl,
                     rcpc=RCPC_PLAIN[0])
    if base in ('lr', 'sc') or base.startswith('amo'):
        if not suff or suff[0] not in ('w', 'd'):
            raise Unsupported(t)
        size = SIZES[suff[0]]
        rest = set()
        for s in suff[1:]:
            if s == 'aqrl':
                rest |= {'aq', 'rl'}
            else:
                rest.add(s)
        if rest - {'aq', 'rl'}:
            raise Unsupported(t)
        aq, rl = ann(rest)
        if base == 'lr':
            off, rs1 = parse_mem(args[1])
            return Instr('lr', t, rd=reg(args[0]), rs1=rs1, imm=off, size=size, aq=aq, rl=rl)
        if base == 'sc':
            off, rs1 = parse_mem(args[2])
            return Instr('sc', t, rd=reg(args[0]), rs2=reg(args[1]), rs1=rs1, imm=off,
                         size=size, aq=aq, rl=rl)
        op = base[3:]
        if op not in ('swap', 'add', 'or', 'and', 'xor', 'max', 'min', 'maxu', 'minu'):
            raise Unsupported(t)
        off, rs1 = parse_mem(args[2])
        return Instr('amo', t, rd=reg(args[0]), rs2=reg(args[1]), rs1=rs1, imm=off,
                     size=size, aq=aq, rl=rl, amo=op)
    raise Unsupported('instruction ' + t)


def strip_comments(s):
    out = []
    depth = 0
    i = 0
    while i < len(s):
        if s.startswith('(*', i):
            depth += 1
            i += 2
            continue
        if depth and s.startswith('*)', i):
            depth -= 1
            i += 2
            continue
        if not depth:
            out.append(s[i])
        i += 1
    return ''.join(out)


class Test:
    def __init__(self):
        self.name = None
        self.code = []          # list per hart of [Instr]
        self.init_regs = {}     # (tid, reg) -> int or ('loc', name)
        self.loc_size = {}      # name -> size
        self.init_mem = {}      # name -> int
        self.addr = {}          # name -> base address
        self.cond_kind = None   # 'exists' | 'forall' | '~exists'
        self.cond = None        # expression tree
        self.reg_types = {}

    @property
    def nharts(self):
        return len(self.code)

    def loc_of_addr(self, a):
        for n, b in self.addr.items():
            if b <= a < b + self.loc_size[n]:
                return n
        return None


def tokenize_cond(s):
    toks = re.findall(r'/\\|\\/|~|\(|\)|[A-Za-z_0-9:\[\]\.]+|=|-?0x[0-9a-fA-F]+|-?\d+', s)
    return toks


def parse_cond(s):
    toks = tokenize_cond(s)
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def eat(t=None):
        tok = toks[pos[0]]
        if t is not None and tok != t:
            raise Unsupported('condition parse error near ' + str(tok))
        pos[0] += 1
        return tok

    def p_or():
        a = p_and()
        while peek() == '\\/':
            eat()
            a = ('or', a, p_and())
        return a

    def p_and():
        a = p_not()
        while peek() == '/\\':
            eat()
            a = ('and', a, p_not())
        return a

    def p_not():
        if peek() == '~':
            eat()
            return ('not', p_not())
        if peek() == 'not':
            eat()
            return ('not', p_not())
        if peek() == '(':
            eat('(')
            a = p_or()
            eat(')')
            return a
        if peek() == 'true':
            eat()
            return ('true',)
        if peek() == 'false':
            eat()
            return ('false',)
        lhs = eat()
        eat('=')
        rhs = eat()
        return ('eq', lhs, rhs)

    e = p_or()
    if pos[0] != len(toks):
        raise Unsupported('trailing tokens in condition')
    return e


def parse_value(v, test):
    v = v.strip()
    if re.fullmatch(r'-?(0x[0-9a-fA-F]+|\d+)', v):
        return int(v, 0) & XLEN_MASK
    return ('loc', v)


def parse(text):
    t = Test()
    lines = text.split('\n')
    head = lines[0].split()
    if not head or head[0].upper() != 'RISCV':
        raise Unsupported('not a RISCV test')
    t.name = head[1] if len(head) > 1 else 'anon'
    body = '\n'.join(lines[1:])
    body = strip_comments(body)
    # drop quoted comment strings (may span lines)
    body = re.sub(r'"[^"]*"', '', body, flags=re.S)
    lb = body.index('{')
    rb = body.index('}', lb)
    init = body[lb + 1:rb]
    rest = body[rb + 1:]
    # initial state
    for decl in re.split(r'[;\n]', init):
        decl = decl.strip()
        if not decl:
            continue
        m = re.fullmatch(r'([A-Za-z_0-9]+)\s+(\d+:)?([A-Za-z_0-9]+)\s*(=\s*(.+))?', decl)
        if m and m.group(1) in TYPE_SIZES:
            ty, th, name, _, val = m.groups()
            if th:
                t.reg_types[(int(th[:-1]), name)] = ty
                if val is not None:
                    t.init_regs[(int(th[:-1]), reg(name))] = parse_value(val, t)
            else:
                t.loc_size[name] = TYPE_SIZES[ty]
                if val is not None:
                    t.init_mem[name] = parse_value(val, t)
            continue
        m = re.fullmatch(r'(\d+):([A-Za-z_0-9]+)\s*=\s*(.+)', decl)
        if m:
            t.init_regs[(int(m.group(1)), reg(m.group(2)))] = parse_value(m.group(3), t)
            continue
        m = re.fullmatch(r'([A-Za-z_][A-Za-z_0-9]*)\s*=\s*(.+)', decl)
        if m:
            t.init_mem[m.group(1)] = parse_value(m.group(2), t)
            continue
        raise Unsupported('init declaration ' + decl)
    # code block: lines until the condition keyword
    m = re.search(r'^\s*(~\s*exists|exists|forall|locations|filter)', rest, flags=re.M)
    code = rest[:m.start()] if m else rest
    tail = rest[m.start():] if m else ''
    rows = [r for r in code.split('\n') if r.strip()]
    if not rows:
        raise Unsupported('no code')
    header = [c.strip() for c in rows[0].strip().rstrip(';').split('|')]
    nh = len(header)
    for i, h in enumerate(header):
        if h != 'P%d' % i:
            raise Unsupported('bad thread header')
    cells = [[] for _ in range(nh)]
    for r in rows[1:]:
        r = r.strip()
        if r.endswith(';'):
            r = r[:-1]
        cols = r.split('|')
        if len(cols) != nh:
            raise Unsupported('ragged code row')
        for i, c in enumerate(cols):
            cells[i].append(c.strip())
    for i in range(nh):
        seq = [c for c in cells[i] if c]
        # labels
        instrs = []
        pending_labels = []
        items = []
        for c in seq:
            mm = re.fullmatch(r'([A-Za-z_][A-Za-z_0-9]*):\s*(.*)', c)
            if mm and not re.match(r'^\d', mm.group(1)):
                items.append(('label', mm.group(1)))
                if mm.group(2).strip():
                    items.append(('ins', mm.group(2).strip()))
            else:
                items.append(('ins', c))
        for k, (kind, val) in enumerate(items):
            if kind == 'label':
                continue
            after = set()
            j = k + 1
            while j < len(items) and items[j][0] == 'label':
                after.add(items[j][1])
                j += 1
            ins = decode(val, after)
            if ins is not None:
                instrs.append(ins)
        t.code.append(instrs)
    # condition
    tail = tail.strip()
    mm = re.match(r'(locations\s*\[[^\]]*\]\s*)', tail)
    if mm:
        tail = tail[mm.end():].strip()
    mm = re.match(r'filter\s*(\(.*?\))\s*(?=exists|forall|~)', tail, flags=re.S)
    if mm:
        raise Unsupported('filter')
    mm = re.match(r'(~\s*exists|exists|forall)(.*)$', tail, flags=re.S)
    if not mm:
        raise Unsupported('no condition')
    kind = re.sub(r'\s+', '', mm.group(1))
    t.cond_kind = kind
    t.cond = parse_cond(mm.group(2).strip())
    # memory layout: every location named anywhere
    names = set(t.loc_size) | set(t.init_mem)
    for v in t.init_regs.values():
        if isinstance(v, tuple):
            names.add(v[1])
    for v in t.init_mem.values():
        if isinstance(v, tuple):
            names.add(v[1])

    def cond_names(e):
        if e[0] == 'eq':
            lhs, rhs = e[1], e[2]
            out = set()
            if ':' not in lhs:
                out.add(re.sub(r'\[.*', '', lhs))
            if not re.fullmatch(r'-?(0x[0-9a-fA-F]+|\d+)', rhs):
                out.add(rhs)
            return out
        if e[0] in ('and', 'or'):
            return cond_names(e[1]) | cond_names(e[2])
        if e[0] == 'not':
            return cond_names(e[1])
        return set()
    names |= cond_names(t.cond)
    for n in sorted(names):
        t.loc_size.setdefault(n, 8)
    base = 0x1000
    for n in sorted(names):
        t.addr[n] = base
        base += 0x100
    # resolve symbolic register and memory values
    for k, v in list(t.init_regs.items()):
        if isinstance(v, tuple):
            t.init_regs[k] = t.addr[v[1]]
    for k, v in list(t.init_mem.items()):
        if isinstance(v, tuple):
            t.init_mem[k] = t.addr[v[1]]
    return t


def observables(test):
    """Registers and locations mentioned in the final condition."""
    regs, locs = [], []

    def walk(e):
        if e[0] == 'eq':
            lhs = e[1]
            if ':' in lhs:
                th, r = lhs.split(':')
                key = (int(th), reg(r))
                if key not in regs:
                    regs.append(key)
            else:
                if lhs not in locs:
                    locs.append(lhs)
        elif e[0] in ('and', 'or'):
            walk(e[1])
            walk(e[2])
        elif e[0] == 'not':
            walk(e[1])
    walk(test.cond)
    return regs, locs


def eval_cond(e, regs, mem, test):
    k = e[0]
    if k == 'true':
        return True
    if k == 'false':
        return False
    if k == 'and':
        return eval_cond(e[1], regs, mem, test) and eval_cond(e[2], regs, mem, test)
    if k == 'or':
        return eval_cond(e[1], regs, mem, test) or eval_cond(e[2], regs, mem, test)
    if k == 'not':
        return not eval_cond(e[1], regs, mem, test)
    lhs, rhs = e[1], e[2]
    if re.fullmatch(r'-?(0x[0-9a-fA-F]+|\d+)', rhs):
        val = int(rhs, 0) & XLEN_MASK
    else:
        val = test.addr[rhs]
    if ':' in lhs:
        th, r = lhs.split(':')
        return regs[(int(th), reg(r))] == val
    return mem[lhs] == val
