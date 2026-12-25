"""Executable RVWMO axiomatic model, byte-granular (mixed-size).

The model follows the normative text of the RISC-V ISA manual, chapter
"RVWMO Memory Consistency Model": preserved program order rules 1-13,
the load value axiom, the atomicity axiom (progress is vacuous on finite
tests). An execution is allowed iff a global memory order exists.

The search places memory operations one at a time in global memory order.
When a load is placed, the load value axiom fixes, byte by byte, the store
it reads: the gmo-latest store among those already placed and those that
precede the load in program order. Rules that depend on reads-from (2, 3,
12) are checked as soon as both ends are known.

Optional extra rules (the subject of the paper) are selected with `rule`:
  None        base RVWMO
  'L'         the rule proposed in the manual's Known Issues section:
              a <ppo b if a, m loads, a <po m <po b, a and m read a common
              byte x with no store to x between them, m <ppo b, b a store
  'Lfix'      the same rule iterated to a fixpoint (m <ppo b may itself use
              the new rule)
  'P'         m <ppo+ b instead of m <ppo b (transitive base ppo)
  'Pfix'      'P' iterated, with po-loc-no-w chains closed transitively
  'Pstar'     least fixpoint: every store b is preceded in gmo by every
              event from which b is reachable by a path of ppo and ovl
              steps, i.e. gmo contains (ppo | ovl)+ ; [W]
"""
from semantics import to_bytes, from_bytes, load_value, amo_new, alu, MASK


class Ev:
    __slots__ = ('id', 'tid', 'idx', 'k', 'R', 'W', 'addr', 'size', 'bytes', 'acq',
                 'rel', 'rcsc', 'lr', 'sc', 'amo', 'ins')

    def __repr__(self):
        t = ('RW' if self.R and self.W else 'R' if self.R else 'W')
        return 'e%d[%d:%d %s %s@%x]' % (self.id, self.tid, self.idx, t, self.ins.text, self.addr)


class Hart:
    def __init__(self, tid, code, init_regs):
        self.tid = tid
        self.code = code
        self.init = init_regs
        n = len(code)
        # static def-use: for each instruction and source register, the
        # po-latest earlier instruction that writes it (None = initial)
        self.defn = []
        last = {}
        for j, ins in enumerate(code):
            d = {}
            for r in set(ins.srcs()):
                d[r] = last.get(r)
            self.defn.append(d)
            for r in ins.dsts():
                last[r] = j
        self.final_def = dict(last)
        # syntactic dependencies: deps[j][r] = set of instruction indices
        # that j depends on via source register r
        self.deps = []
        for j, ins in enumerate(code):
            dd = {}
            for r in set(ins.srcs()):
                dd[r] = self._dep_via(j, r)
            self.deps.append(dd)

    def _dep_via(self, j, r):
        d = self.defn[j].get(r)
        if d is None:
            return frozenset()
        s = {d}
        di = self.code[d]
        if di.carries():
            for p in set(di.srcs()):
                s |= self._dep_via(d, p)
        return frozenset(s)

    def addr_deps(self, j):
        s = set()
        for r in self.code[j].addr_srcs():
            s |= self.deps[j].get(r, frozenset())
        return s

    def data_deps(self, j):
        s = set()
        for r in self.code[j].data_srcs():
            s |= self.deps[j].get(r, frozenset())
        return s

    def all_deps(self, j):
        s = set()
        for r in self.code[j].srcs():
            s |= self.deps[j].get(r, frozenset())
        return s


class Unknown(Exception):
    pass


class Model:
    def __init__(self, test, rule=None, rule2_amo=True):
        self.t = test
        self.rule = rule
        self.rule2_amo = rule2_amo
        self.harts = [Hart(tid, code, {r: v for (th, r), v in test.init_regs.items() if th == tid})
                      for tid, code in enumerate(test.code)]
        self.sc_list = [(tid, j) for tid, h in enumerate(self.harts)
                        for j, ins in enumerate(h.code) if ins.op == 'sc']
        # static addresses: evaluate address registers assuming loaded
        # values only reach addresses through x^x (the litmus idiom)
        self.addr_of = {}
        for tid, h in enumerate(self.harts):
            for j, ins in enumerate(h.code):
                if ins.is_mem():
                    self.addr_of[(tid, j)] = (self._static_val(h, j, ins.rs1) + ins.imm) & MASK

    # ------------------------------------------------------------------
    def _static_val(self, h, j, r):
        """Value of register r as read by instruction j, when it does not
        depend on memory. Raises Unknown otherwise."""
        if r == 0:
            return 0
        d = h.defn[j].get(r)
        if d is None:
            return h.init.get(r, 0)
        ins = h.code[d]
        if ins.op != 'alu':
            raise Unknown()
        if ins.alu in ('xor', 'sub') and ins.rs1 == ins.rs2:
            return 0
        a = self._static_val(h, d, ins.rs1) if ins.rs1 else 0
        b = self._static_val(h, d, ins.rs2) if ins.rs2 is not None and ins.rs2 else 0
        return alu(ins, a, b)

    # ------------------------------------------------------------------
    def build_events(self, sc_ok):
        evs = []
        self.ev_of = {}      # (tid, j) -> [event ids]
        for tid, h in enumerate(self.harts):
            for j, ins in enumerate(h.code):
                if not ins.is_mem():
                    continue
                if ins.op == 'sc' and not sc_ok[(tid, j)]:
                    self.ev_of[(tid, j)] = []
                    continue
                a = self.addr_of[(tid, j)]
                sz = ins.size
                comps = [(a, sz)] if a % sz == 0 else [(a + k, 1) for k in range(sz)]
                if len(comps) > 1 and ins.op in ('amo', 'lr', 'sc'):
                    raise Unknown()
                ids = []
                for k, (ca, cs) in enumerate(comps):
                    e = Ev()
                    e.id = len(evs)
                    e.tid, e.idx, e.k = tid, j, k
                    e.R = ins.op in ('load', 'lr', 'amo')
                    e.W = ins.op in ('store', 'sc', 'amo')
                    e.addr, e.size = ca, cs
                    e.bytes = frozenset(range(ca, ca + cs))
                    # annotations (all RCsc in RVWMO instructions)
                    e.acq = ins.aq and ins.op in ('load', 'lr', 'amo', 'store', 'sc')
                    e.rel = ins.rl and ins.op in ('load', 'store', 'sc', 'amo', 'lr')
                    e.rcsc = (e.acq or e.rel) and not ins.rcpc
                    e.lr = ins.op == 'lr'
                    e.sc = ins.op == 'sc'
                    e.amo = ins.op == 'amo'
                    e.ins = ins
                    evs.append(e)
                    ids.append(e.id)
                self.ev_of[(tid, j)] = ids
        self.evs = evs
        return evs

    # ------------------------------------------------------------------
    def static_ppo(self):
        """Rules 1, 4-11, 13 (reads-from independent). Returns pred sets."""
        evs = self.evs
        n = len(evs)
        pred = [set() for _ in range(n)]
        self.why = {}
        for h in self.harts:
            tid = h.tid
            mem = [(j, i) for j, ins in enumerate(h.code) for i in self.ev_of.get((tid, j), [])]
            for x in range(len(mem)):
                ja, a = mem[x]
                ea = evs[a]
                for y in range(x + 1, len(mem)):
                    jb, b = mem[y]
                    eb = evs[b]
                    if ja == jb:
                        continue   # components of one instruction: unordered
                    reasons = []
                    if eb.W and (ea.bytes & eb.bytes):
                        reasons.append(1)
                    if self._fence_orders(h, ja, jb, ea, eb):
                        reasons.append(4)
                    if ea.acq:
                        reasons.append(5)
                    if eb.rel:
                        reasons.append(6)
                    if ea.rcsc and eb.rcsc:
                        reasons.append(7)
                    if ea.lr and eb.sc and self._paired(h, ja, jb):
                        reasons.append(8)
                    if ja in h.addr_deps(jb):
                        reasons.append(9)
                    if eb.W and ja in h.data_deps(jb):
                        reasons.append(10)
                    if eb.W and self._ctrl_dep(h, ja, jb):
                        reasons.append(11)
                    if eb.W and any(ja in h.addr_deps(m) for m in range(ja + 1, jb)
                                    if h.code[m].is_mem() and self.ev_of.get((tid, m))):
                        reasons.append(13)
                    if reasons:
                        pred[b].add(a)
                        self.why[(a, b)] = reasons
        return pred

    def _fence_orders(self, h, ja, jb, ea, eb):
        for m in range(ja + 1, jb):
            ins = h.code[m]
            if ins.op == 'fence':
                okp = (ea.R and ins.pr) or (ea.W and ins.pw)
                oks = (eb.R and ins.sr) or (eb.W and ins.sw)
                if okp and oks:
                    return True
            elif ins.op == 'fencetso':
                if (ea.W and eb.W) or ea.R:
                    return True
        return False

    def _paired(self, h, ja, jb):
        for m in range(ja + 1, jb):
            if h.code[m].op in ('lr', 'sc'):
                return False
        return True

    def _ctrl_dep(self, h, ja, jb):
        for m in range(ja + 1, jb):
            if h.code[m].op == 'branch' and ja in h.all_deps(m):
                return True
        return False

    # ------------------------------------------------------------------
    def no_store_between(self, ea, eb, x):
        """No store event writing byte x strictly between ea and eb in po
        (same hart)."""
        h = self.harts[ea.tid]
        for m in range(ea.idx + 1, eb.idx):
            for i in self.ev_of.get((ea.tid, m), []):
                e = self.evs[i]
                if e.W and x in e.bytes:
                    return False
        # components of the same instruction as ea or eb are not between
        return True

    def overlap_no_w(self, a, m):
        """a <po m, both loads (R), sharing a byte x with no store to x
        between them in po."""
        ea, em = self.evs[a], self.evs[m]
        if ea.tid != em.tid or ea.idx >= em.idx:
            return False
        if not (ea.R and em.R):
            return False
        if ea.W and not self.rule2_amo:
            return False
        for x in ea.bytes & em.bytes:
            if self.no_store_between(ea, em, x):
                return True
        return False

    # ------------------------------------------------------------------
    def run(self):
        """Return the set of final states (frozenset of (key, value))."""
        outs = set()
        scs = self.sc_list
        for mask in range(1 << len(scs)):
            sc_ok = {s: bool(mask >> k & 1) for k, s in enumerate(scs)}
            # an sc can only succeed if paired with an lr
            okp = True
            for (tid, j), ok in sc_ok.items():
                if ok and not self._has_pair(tid, j):
                    okp = False
            if not okp:
                continue
            self.sc_ok = sc_ok
            self.build_events(sc_ok)
            outs |= self._search()
        return outs

    def _has_pair(self, tid, j):
        h = self.harts[tid]
        for m in range(j - 1, -1, -1):
            if h.code[m].op == 'sc':
                return False
            if h.code[m].op == 'lr':
                return True
        return False

    def _search(self):
        evs = self.evs
        n = len(evs)
        spred = self.static_ppo()
        rule = self.rule
        # precompute helper relations
        self.ovl = {(a, m) for a in range(n) for m in range(n) if self.overlap_no_w(a, m)}
        self.ovl_pred = {}
        for (a, m) in self.ovl:
            self.ovl_pred.setdefault(m, set()).add(a)
        if rule in ('L', 'Lfix'):
            extra = self._rule_L_static(spred, fix=(rule == 'Lfix'))
            for (a, b) in extra:
                spred[b].add(a)
        self.spred = spred
        # stores writing each byte
        self.writers = {}
        for e in evs:
            if e.W:
                for x in e.bytes:
                    self.writers.setdefault(x, []).append(e.id)
        allbytes = set()
        for e in evs:
            allbytes |= e.bytes
        for nme, base in self.t.addr.items():
            allbytes |= set(range(base, base + self.t.loc_size[nme]))
        self.allbytes = sorted(allbytes)
        self.byte_index = {x: i for i, x in enumerate(self.allbytes)}
        # initial memory bytes
        self.init_bytes = {}
        for nme, base in self.t.addr.items():
            v = self.t.init_mem.get(nme, 0)
            bs = to_bytes(v, self.t.loc_size[nme])
            for k, b in enumerate(bs):
                self.init_bytes[base + k] = b
        outs = set()
        self._memo = set()
        rf = {}         # event id -> {byte: source id or -1}
        co = {}         # byte -> writers in gmo order
        self._dfs(0, rf, co, [], outs)
        return outs

    def _rule_L_static(self, spred, fix):
        """Manual's proposed rule using only static (rf-independent) ppo
        into stores; rules 2, 3, 12 never target a store."""
        evs = self.evs
        extra = set()
        changed = True
        pred = [set(p) for p in spred]
        while changed:
            changed = False
            for b in range(len(evs)):
                if not evs[b].W:
                    continue
                for m in list(pred[b]):
                    if not evs[m].R:
                        continue
                    for a in range(len(evs)):
                        if (a, m) in self.ovl and a not in pred[b] and a != b:
                            extra.add((a, b))
                            pred[b].add(a)
                            changed = True
            if not fix:
                break
        return extra

    # ------------------------------------------------------------------
    def _src_events_value(self, e_id, rf):
        """Bytes written by store event e (needs its data inputs placed)."""
        e = self.evs[e_id]
        ins = e.ins
        h = self.harts[e.tid]
        if ins.op == 'amo':
            old = from_bytes(tuple(self._byte_value(rf, e_id, x) for x in sorted(e.bytes)))
            rs2 = self._reg_value(h, e.idx, ins.rs2, rf)
            new = amo_new(ins, old, rs2)
            full = to_bytes(new, ins.size)
        else:
            v = self._reg_value(h, e.idx, ins.rs2, rf)
            full = to_bytes(v, ins.size)
        base = self.addr_of[(e.tid, e.idx)]
        return {x: full[x - base] for x in e.bytes}

    def _byte_value(self, rf, load_id, x):
        src = rf[load_id][x]
        if src == -1:
            return self.init_bytes.get(x, 0)
        return self._src_events_value(src, rf)[x]

    def _reg_value(self, h, j, r, rf):
        if r == 0 or r is None:
            return 0
        d = h.defn[j].get(r)
        if d is None:
            return h.init.get(r, 0)
        return self._result(h, d, rf)

    def _result(self, h, d, rf):
        ins = h.code[d]
        if ins.op == 'alu':
            a = self._reg_value(h, d, ins.rs1, rf) if ins.rs1 else 0
            b = self._reg_value(h, d, ins.rs2, rf) if ins.rs2 else 0
            return alu(ins, a, b)
        if ins.op in ('load', 'lr', 'amo'):
            ids = self.ev_of[(h.tid, d)]
            bs = []
            for i in ids:
                if i not in rf:
                    raise Unknown()
                for x in sorted(self.evs[i].bytes):
                    bs.append(self._byte_value(rf, i, x))
            return load_value(ins, tuple(bs))
        if ins.op == 'sc':
            return 0 if self.sc_ok[(h.tid, d)] else 1
        raise ValueError(ins.op)

    # ------------------------------------------------------------------
    def _rf_dependent_pred_ok(self, e_id, rf_e, placed_mask, rf):
        """Rules 2, 3, 12 for the load being placed (its rf is rf_e)."""
        evs = self.evs
        e = evs[e_id]
        h = self.harts[e.tid]
        # rule 3 and rule 12: sources from the same hart
        for x, s in rf_e.items():
            if s == -1:
                continue
            es = evs[s]
            if es.tid != e.tid:
                continue
            if (es.amo or es.sc) and not (placed_mask >> s & 1):
                return False                     # rule 3
            # rule 12: loads a that store s depends on (addr or data)
            for a_idx in h.addr_deps(es.idx) | h.data_deps(es.idx):
                for a in self.ev_of.get((e.tid, a_idx), []):
                    if not (placed_mask >> a & 1):
                        return False
        # rule 2, with e as the later load: earlier loads a not yet placed
        # but reading a different write for a common byte -> unknown yet;
        # checked when a is placed (see _rule2_later)
        return True

    def _rule2_violated_by_later(self, a_id, rf_a, placed_mask, rf):
        """a is being placed; is there an already placed po-later load b
        with rule 2 (a <ppo b)?"""
        evs = self.evs
        ea = evs[a_id]
        if not ea.R:
            return False
        for b in range(len(evs)):
            if not (placed_mask >> b & 1):
                continue
            eb = evs[b]
            if eb.tid != ea.tid or eb.idx <= ea.idx or not eb.R:
                continue
            if ea.W and not self.rule2_amo:
                continue
            for x in ea.bytes & eb.bytes:
                if not self.no_store_between(ea, eb, x):
                    continue
                if rf_a[x] != rf[b][x]:
                    return True
        return False

    def _dyn_ppo_pred(self, b, placed_mask, rf):
        """Full ppo predecessors of b among placed events (static + 2,3,12)."""
        evs = self.evs
        eb = evs[b]
        preds = set(self.spred[b])
        if eb.R and b in rf:
            h = self.harts[eb.tid]
            for x, s in rf[b].items():
                if s != -1 and evs[s].tid == eb.tid:
                    es = evs[s]
                    if es.amo or es.sc:
                        preds.add(s)
                    for a_idx in h.addr_deps(es.idx) | h.data_deps(es.idx):
                        preds |= set(self.ev_of.get((eb.tid, a_idx), []))
            for a in range(len(evs)):
                ea = evs[a]
                if ea.tid == eb.tid and ea.idx < eb.idx and ea.R and a in rf:
                    if ea.W and not self.rule2_amo:
                        continue
                    for x in ea.bytes & eb.bytes:
                        if self.no_store_between(ea, eb, x) and rf[a][x] != rf[b][x]:
                            preds.add(a)
                            break
        return preds

    def _rule_Pstar_ok(self, b, placed_mask, rf):
        """Closure rule: every a with a (ppo|ovl)+ b precedes b."""
        evs = self.evs
        mid = {b}
        stack = [b]
        need = set()
        while stack:
            y = stack.pop()
            preds = set(self._dyn_ppo_pred(y, placed_mask, rf))
            if evs[y].R:
                o = self.ovl_pred.get(y, set())
                need |= o
                preds |= o
            for x in preds:
                if x not in mid:
                    mid.add(x)
                    stack.append(x)
        for a in need:
            if a != b and not (placed_mask >> a & 1):
                return False
        return True

    def _rule_P_ok(self, b, placed_mask, rf):
        """Candidate rule: a <ppo b whenever a ovl m and m <ppo+ b."""
        if self.rule == 'Pstar':
            return self._rule_Pstar_ok(b, placed_mask, rf)
        evs = self.evs
        # backward closure over ppo among placed events
        seen = set()
        stack = [b]
        while stack:
            y = stack.pop()
            for x in self._dyn_ppo_pred(y, placed_mask, rf):
                if x not in seen:
                    seen.add(x)
                    stack.append(x)
        need = set()
        for m in seen:
            if evs[m].R:
                for (a, mm) in self.ovl:
                    if mm == m:
                        need.add(a)
        if self.rule == 'Pfix':
            # close po-loc-no-w chains: a' ovl a with a needed
            frontier = set(need)
            while frontier:
                nxt = set()
                for m in frontier:
                    for (a, mm) in self.ovl:
                        if mm == m and a not in need:
                            need.add(a)
                            nxt.add(a)
                frontier = nxt
        for a in need:
            if a != b and not (placed_mask >> a & 1):
                return False
        return True

    # ------------------------------------------------------------------
    def _dfs(self, placed_mask, rf, co, order, outs):
        """co: byte -> tuple of placed writers of that byte, in gmo order."""
        evs = self.evs
        n = len(evs)
        key = (placed_mask, tuple(sorted(co.items())),
               tuple(sorted((i, tuple(sorted(d.items()))) for i, d in rf.items())))
        if key in self._memo:
            return
        self._memo.add(key)
        if placed_mask == (1 << n) - 1:
            outs.add(self._outcome(rf, co))
            return
        for e_id in range(n):
            if placed_mask >> e_id & 1:
                continue
            if any(not (placed_mask >> p & 1) for p in self.spred[e_id]):
                continue
            e = evs[e_id]
            rf_e = None
            if e.R:
                rf_e = {}
                for x in e.bytes:
                    # unplaced stores to x that precede e in po (same hart)
                    cands = [s for s in self.writers.get(x, [])
                             if not (placed_mask >> s & 1) and s != e_id
                             and evs[s].tid == e.tid and evs[s].idx < e.idx]
                    if cands:
                        s = max(cands, key=lambda s: (evs[s].idx, evs[s].k))
                        rf_e[x] = s
                    else:
                        c = co.get(x, ())
                        rf_e[x] = c[-1] if c else -1
                if not self._rf_dependent_pred_ok(e_id, rf_e, placed_mask, rf):
                    continue
                if self._rule2_violated_by_later(e_id, rf_e, placed_mask, rf):
                    continue
            if e.sc:
                if not self._atomic_ok(e_id, placed_mask, rf, co):
                    continue
            nrf = rf
            if rf_e is not None:
                nrf = dict(rf)
                nrf[e_id] = rf_e
            if e.W and self.rule in ('P', 'Pfix', 'Pstar'):
                if not self._rule_P_ok(e_id, placed_mask | (1 << e_id), nrf):
                    continue
            nco = co
            if e.W:
                nco = dict(co)
                for x in e.bytes:
                    nco[x] = co.get(x, ()) + (e_id,)
            self._dfs(placed_mask | (1 << e_id), nrf, nco, order, outs)

    def _atomic_ok(self, w_id, placed_mask, rf, co):
        evs = self.evs
        ew = evs[w_id]
        h = self.harts[ew.tid]
        lr_idx = None
        for m in range(ew.idx - 1, -1, -1):
            if h.code[m].op == 'lr':
                lr_idx = m
                break
            if h.code[m].op == 'sc':
                break
        if lr_idx is None:
            return False
        for r in self.ev_of[(ew.tid, lr_idx)]:
            if r not in rf:
                return False
            for x, s in rf[r].items():
                hist = co.get(x, ())
                if s == -1:
                    after = hist
                else:
                    if s not in hist:
                        return False          # s must precede w in gmo
                    after = hist[hist.index(s) + 1:]
                if any(evs[w].tid != ew.tid for w in after):
                    return False
        return True

    def _outcome(self, rf, co):
        regs = {}
        for h in self.harts:
            for r in range(1, 32):
                d = h.final_def.get(r)
                if d is None:
                    v = h.init.get(r, 0)
                else:
                    v = self._result(h, d, rf)
                regs[(h.tid, r)] = v
        mem = {}
        for nme, base in self.t.addr.items():
            bs = []
            for x in range(base, base + self.t.loc_size[nme]):
                c = co.get(x, ())
                s = c[-1] if c else -1
                if s == -1:
                    bs.append(self.init_bytes.get(x, 0))
                else:
                    bs.append(self._src_events_value(s, rf)[x])
            mem[nme] = from_bytes(bs)
        return (tuple(sorted(regs.items())), tuple(sorted(mem.items())))
