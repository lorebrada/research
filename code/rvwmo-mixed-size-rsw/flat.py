"""Executable RVWMO operational model ("Flat"), mixed-size.

A from-scratch implementation of the operational model in the RISC-V ISA
manual (appendix "Formal Memory Model Specifications", section "An
Operational Memory Model"), with every ambiguity of the prose resolved the
way the rmem tool resolves it (src_concurrency_model/
machineDefThreadSubsystem.lem, flat storage subsystem). Function names in
comments refer to rmem.

Instructions run as small pseudocode programs (register reads, memory
footprint, memory value, register write, done). Transitions marked eager in
the manual are taken eagerly; exploration branches only on the others
(satisfying a load, propagating a store, store-conditional outcomes, AMOs).
"""
from collections import namedtuple
from semantics import to_bytes, from_bytes, load_value, amo_new, alu, MASK

Write = namedtuple('Write', 'wid tid idx addr size value')
RR = namedtuple('RR', 'tid idx k addr size')


def wbytes(w):
    return frozenset(range(w.addr, w.addr + w.size))


def rrbytes(rr):
    return frozenset(range(rr.addr, rr.addr + rr.size))


# instruction instance -------------------------------------------------
Inst = namedtuple('Inst', [
    'step',        # index in the pseudocode program
    'locals',      # tuple of local values (address, data, loaded value)
    'reg_reads',   # tuple of (reg, src_idx or None, value)
    'reg_writes',  # tuple of (reg, (frozenset src idxs, mem_flag), value)
    'sr',          # subreads or None
    'sw',          # subwrites or None
    'finished',
    'fence_done',  # barrier committed
    'sc_ok',       # None / True / False
    'pending',     # None | 'read' | 'amo' | 'write'
])

# subreads: rrs is a tuple; unsat/wrf/requested are tuples aligned with rrs
SR = namedtuple('SR', 'addr size rrs unsat wrf requested value')
# subwrites
SW = namedtuple('SW', 'addr size pot_addrs pot_writes prop committed')

INIT_INST = Inst(0, (), (), (), None, None, False, False, None, None)


def program(ins, amo_order='sail'):
    """Pseudocode steps for an instruction. AMOs follow the Sail RISC-V
    model: rs1, write footprint, rs2, memory read, register write."""
    op = ins.op
    if op == 'alu':
        st = []
        if ins.rs1:
            st.append(('rd', ins.rs1, 0))
        if ins.rs2:
            st.append(('rd', ins.rs2, 1))
        return st + [('wr',), ('done',)]
    if op in ('load', 'lr'):
        return [('rd', ins.rs1, 0), ('mread',), ('wr',), ('done',)]
    if op == 'store':
        return [('rd', ins.rs1, 0), ('ea',), ('rd', ins.rs2, 1), ('memv',), ('done',)]
    if op == 'sc':
        # Sail RISC-V: an sc may fail before reading any register
        return [('excl',), ('rd', ins.rs1, 0), ('ea',), ('rd', ins.rs2, 1), ('memv',),
                ('wr',), ('done',)]
    if op == 'amo':
        if amo_order == 'rs2first':
            return [('rd', ins.rs1, 0), ('rd', ins.rs2, 1), ('ea',), ('mread',), ('wr',), ('done',)]
        return [('rd', ins.rs1, 0), ('ea',), ('rd', ins.rs2, 1), ('mread',), ('wr',), ('done',)]
    if op in ('fence', 'fencetso'):
        return [('bar',), ('done',)]
    if op == 'fencei':
        # FENCE.I orders instruction fetch only; RVWMO gives it no effect on
        # data accesses (as herd and the recorded rmem results do)
        return [('done',)]
    if op == 'branch':
        st = []
        if ins.rs1:
            st.append(('rd', ins.rs1, 0))
        if ins.rs2:
            st.append(('rd', ins.rs2, 1))
        return st + [('done',)]
    if op == 'nop':
        return [('done',)]
    raise ValueError(op)


class Model:
    """semantics='manual': the operational model as written in the ISA
    manual (and implemented by rmem until 2020): an older overlapping load
    that is not finished may always be re-satisfied, so younger loads that
    read overlapping bytes may be restarted; a load finishes only when the
    older loads overlapping the bytes it read are entirely satisfied.
    semantics='rmem2021': rmem master after commits 9ffc32f and 32ee498
    (January 2021): only unsatisfied slices are considered.
    amo_fix=True: a store may commit once every older AMO has announced its
    footprint, without waiting for the AMO's data register (condition 10 of
    'Commit store instruction' otherwise waits for the AMO's memory read,
    which the Sail pseudocode issues only after reading rs2)."""

    def __init__(self, test, max_states=2_000_000, semantics='manual',
                 amo_order='sail', amo_fix=False):
        self.sem = semantics
        self.amo_fix = amo_fix
        self.t = test
        self.max_states = max_states
        self.code = test.code
        self.progs = [[program(ins, amo_order) for ins in code] for code in test.code]
        self.init_regs = [{r: v for (th, r), v in test.init_regs.items() if th == tid}
                          for tid in range(test.nharts)]
        # static register sources
        self.src = []
        for tid, code in enumerate(test.code):
            last = {}
            s = []
            for j, ins in enumerate(code):
                s.append({r: last.get(r) for r in set(ins.srcs())})
                for r in ins.dsts():
                    last[r] = j
            self.src.append(s)
        self.has_sc = any(ins.op in ('sc',) for code in test.code for ins in code)

    # ------------------------------------------------------------------
    # instruction kind predicates (instructionKindPredicates.lem)
    def ins(self, tid, j):
        return self.code[tid][j]

    @staticmethod
    def is_load(ins):
        return ins.op in ('load', 'lr', 'amo')

    @staticmethod
    def is_store(ins):
        return ins.op in ('store', 'sc', 'amo')

    @staticmethod
    def load_acquire(ins):
        return Model.is_load(ins) and ins.aq

    @staticmethod
    def load_strong_acquire(ins):
        # RCsc acquire: lr/amo with aq, Zalasr loads with aq (RCsc), or
        # aq+rl; RCpc acquire only for historical lw.aq
        if not Model.is_load(ins) or not ins.aq:
            return False
        if ins.op == 'load' and ins.rcpc:
            return ins.rl
        return True

    @staticmethod
    def load_release(ins):
        return Model.is_load(ins) and ins.aq and ins.rl

    @staticmethod
    def store_release(ins):
        return Model.is_store(ins) and ins.rl

    @staticmethod
    def store_strong_release(ins):
        if not Model.is_store(ins) or not ins.rl:
            return False
        if ins.op == 'store' and ins.rcpc:
            return ins.aq
        return True

    @staticmethod
    def store_acquire(ins):
        return Model.is_store(ins) and ins.aq and ins.rl

    @staticmethod
    def is_sc_like(ins):
        # rmem: RISC-V store-conditional write kind (sc and AMO)
        return ins.op in ('sc', 'amo')

    @staticmethod
    def fence_pr(ins):
        return ins.op == 'fence' and ins.pr

    @staticmethod
    def fence_pw(ins):
        return ins.op == 'fence' and ins.pw

    @staticmethod
    def fence_sr(ins):
        return ins.op == 'fence' and ins.sr

    @staticmethod
    def fence_sw(ins):
        return ins.op == 'fence' and ins.sw

    @staticmethod
    def strong_barrier(ins):
        return ins.op == 'fence' and ins.pr and ins.pw and ins.sr and ins.sw

    # ------------------------------------------------------------------
    # memory-access status helpers (machineDefThreadSubsystemUtils.lem)
    def viable_store(self, tid, j, i):
        ins = self.code[tid][j]
        return self.is_store(ins) and not (i.sc_ok is False and i.finished)

    def viable_access(self, tid, j, i):
        return self.is_load(self.code[tid][j]) or self.viable_store(tid, j, i)

    @staticmethod
    def read_initiated(i):
        return i.sr is not None

    @staticmethod
    def write_initiated(i):
        return i.sw is not None

    @staticmethod
    def read_completed(i):
        return i.sr is not None and i.sr.value is not None

    def all_reads_calculated(self, tid, j, i):
        if self.amo_fix and self.code[tid][j].op == 'amo':
            return self.read_initiated(i) or self.write_initiated(i)
        return (not self.is_load(self.code[tid][j])) or self.read_initiated(i)

    def all_writes_calculated(self, tid, j, i):
        return (not self.viable_store(tid, j, i)) or self.write_initiated(i)

    def all_wr_calculated(self, tid, j, i):
        return i.finished or (self.all_reads_calculated(tid, j, i) and
                              self.all_writes_calculated(tid, j, i))

    def entirely_satisfied(self, tid, j, i):
        return self.all_reads_calculated(tid, j, i) and self.read_completed(i)

    @staticmethod
    def finished_load_part(i):
        return i.finished

    @staticmethod
    def unprop_writes(i):
        if i.sw is None:
            return ()
        return tuple(Write(w[0], w[1], w[2], w[3], w[4], None) for w in i.sw.pot_addrs) + i.sw.pot_writes

    @staticmethod
    def prop_writes(i):
        return () if i.sw is None else i.sw.prop

    @staticmethod
    def wrf_all(i):
        """writes_read_from: all (write, slice) pairs."""
        if i.sr is None:
            return ()
        out = []
        for ws in i.sr.wrf:
            out.extend(ws)
        return tuple(out)

    # ------------------------------------------------------------------
    # register dataflow
    def undetermined(self, hart, tid, reg_reads, lo):
        """undetermined_reg_writes_read_from: instructions (>= lo) whose
        register writes read by reg_reads are not fully determined."""
        out = set()
        for (r, s, _) in reg_reads:
            if s is not None and s >= lo:
                out |= self._undet_write(hart, tid, s, r, lo)
        return out

    def _undet_write(self, hart, tid, j, r, lo):
        i = hart[j]
        if i.finished:
            return set()
        for (rr, deps, v) in i.reg_writes:
            if rr == r:
                srcs, memflag = deps
                if memflag:
                    return {j}
                out = set()
                for (r2, s2, _) in i.reg_reads:
                    if s2 is not None and s2 >= lo:
                        out |= self._undet_write(hart, tid, s2, r2, lo)
                return out
        return {j}

    def dataflow_committed(self, hart, tid, j):
        return not self.undetermined(hart, tid, hart[j].reg_reads, 0)

    def fully_determined_address(self, hart, tid, j):
        i = hart[j]
        ins = self.code[tid][j]
        if i.finished or not self.viable_access(tid, j, i):
            return True
        addr_regs = set(ins.addr_srcs())
        rr = tuple(x for x in i.reg_reads if x[0] in addr_regs)
        # all address registers must have been read
        if len({x[0] for x in rr}) < len(addr_regs):
            return False
        if self.undetermined(hart, tid, rr, 0):
            return False
        if self.viable_store(tid, j, i) and not self.write_initiated(i):
            return False
        if self.is_load(ins) and not self.read_initiated(i):
            if not (self.amo_fix and ins.op == 'amo' and self.write_initiated(i)):
                return False
        return True

    def prev_addrs_determined(self, hart, tid, j):
        return all(self.fully_determined_address(hart, tid, k) for k in range(j))

    def prev_wr_calculated(self, hart, tid, j):
        return all(self.all_wr_calculated(tid, k, hart[k]) for k in range(j))

    def controlflow_committed(self, hart, tid, j):
        return all(hart[k].finished for k in range(j) if self.code[tid][k].op == 'branch')

    # ------------------------------------------------------------------
    # restarts
    def also_restart(self, hart, tid, restarts, j, lo):
        i = hart[j]
        ins = self.code[tid][j]
        if self.undetermined(hart, tid, i.reg_reads, lo) & restarts:
            return True
        for (w, _) in self.wrf_all(i):
            if w.tid == tid and w.idx in restarts:
                return True
        if self.is_load(ins):
            for k in range(lo, j):
                pk = self.code[tid][k]
                if self.load_acquire(pk) and not hart[k].finished and k in restarts:
                    return True
                if pk.op == 'fence' and pk.sr and pk.pr and not pk.pw and not hart[k].finished:
                    for q in range(lo, k):
                        if self.is_load(self.code[tid][q]) and not hart[q].finished and q in restarts:
                            return True
                if pk.op == 'fencetso' and not hart[k].finished:
                    for q in range(lo, k):
                        if self.is_load(self.code[tid][q]) and not hart[q].finished and q in restarts:
                            return True
        return False

    def dependent_suffix(self, hart, tid, roots, lo):
        """dependent_suffix_to_restart over instructions lo.. (tree rooted at lo)."""
        restarts = set()
        for j in range(lo, len(hart)):
            if hart[j].finished:
                continue
            if j in roots or self.also_restart(hart, tid, restarts, j, lo):
                restarts.add(j)
        return restarts

    @staticmethod
    def ovl_diff_writes(wss1, wss2, ifeed, tid):
        """overlapping_slices_from_different_writes_not_in_set"""
        wss2 = [(w, s) for (w, s) in wss2 if not (w.tid == tid and w.idx in ifeed)]
        for (w1, s1) in wss1:
            for (w2, s2) in wss2:
                if w1.wid != w2.wid and (s1 & s2):
                    return True
        return False

    def read_restart_roots(self, hart, tid, j, rr, wss=None, ss=None, unknown=False):
        """pop_memory_read_action_restart_roots for instructions after j."""
        roots = set()
        prefix = set()
        full = rrbytes(rr)
        for k in range(j + 1, len(hart)):
            i = hart[k]
            if unknown:
                # 2018-2020 rmem 'Nothing' case: restart every po-later load
                # that read an overlapping slice from a write that is not
                # from an instruction in between
                for (w, s) in self.wrf_all(i):
                    if (s & full) and not (w.tid == tid and w.idx in prefix):
                        roots.add(k)
                        break
            elif wss is not None:
                if i.sr is not None:
                    for ws in i.sr.wrf:
                        if self.ovl_diff_writes(wss, ws, prefix, tid):
                            roots.add(k)
                            break
            else:
                if i.sr is not None:
                    for rr2 in i.sr.rrs:
                        if ss & rrbytes(rr2):
                            roots.add(k)
                            break
            prefix.add(k)
        return roots

    def write_restart_roots(self, hart, tid, j, writes):
        """propagate_write_action_restart_roots for instructions after j."""
        wss = [(w, wbytes(w)) for w in writes]
        roots = set()
        prefix = set()
        for k in range(j + 1, len(hart)):
            i = hart[k]
            if self.ovl_diff_writes(wss, self.wrf_all(i), prefix, tid):
                roots.add(k)
            elif i.sr is not None:
                cov = frozenset().union(*[s for (_, s) in wss]) if wss else frozenset()
                for n, rr2 in enumerate(i.sr.rrs):
                    if rr2 in i.sr.requested and (i.sr.unsat[n] & cov):
                        roots.add(k)
                        break
            # remove parts overwritten by k's propagated writes
            prop = self.prop_writes(i)
            if prop:
                covered = frozenset().union(*[wbytes(w) for w in prop])
                wss = [(w, s - covered) for (w, s) in wss if s - covered]
            prefix.add(k)
        return roots

    def might_be_restarted(self, hart, tid, upto):
        """pop_might_be_restarted over the prefix 0..upto-1."""
        prev = set()
        for k in range(upto):
            i = hart[k]
            if i.finished:
                continue
            ins = self.code[tid][k]
            roots = set()
            # store roots (inst_tree is the rest of the prefix)
            if self.viable_store(tid, k, i) and i.sw is not None:
                pot = self.unprop_writes(i)
                sub = hart[:upto]
                roots |= self.write_restart_roots(sub, tid, k, pot)
            # load roots
            if self.is_load(ins) and i.sr is not None:
                sub = hart[:upto]
                if self.sem == 'manual':
                    for rr in i.sr.rrs:
                        roots |= self.read_restart_roots(sub, tid, k, rr, unknown=True)
                    if k not in prev:
                        # pop_load_sat_might_self_restart (flat part)
                        for n, rr in enumerate(i.sr.rrs):
                            un = i.sr.unsat[n]
                            if un and any(q in prev and hart[q].sr is not None and
                                          any(rrbytes(r2) & un for r2 in hart[q].sr.rrs)
                                          for q in range(k)):
                                roots.add(k)
                elif k in prev:
                    for rr in i.sr.rrs:
                        roots |= self.read_restart_roots(sub, tid, k, rr, ss=rrbytes(rr))
                    roots.add(k)
                else:
                    for n, rr in enumerate(i.sr.rrs):
                        if i.sr.unsat[n]:
                            roots |= self.read_restart_roots(sub, tid, k, rr, ss=i.sr.unsat[n])
            if roots:
                prev |= self.dependent_suffix(hart[:upto], tid, roots, k)
        return prev

    # ------------------------------------------------------------------
    # candidates (pop_* in rmem)
    def read_request_cand(self, hart, tid, j):
        ins = self.code[tid][j]
        for k in range(j):
            pk = self.code[tid][k]
            ik = hart[k]
            if self.strong_barrier(pk) and not ik.finished:
                return False
            if self.load_strong_acquire(ins) and self.store_strong_release(pk) and not ik.finished:
                return False
            if self.load_acquire(pk) and not (ik.finished or self.entirely_satisfied(tid, k, ik)):
                return False
            if self.fence_sr(pk) and not ik.finished:
                if not (pk.pr and not pk.pw and
                        all(self.entirely_satisfied(tid, q, hart[q]) for q in range(k)
                            if self.is_load(self.code[tid][q]))):
                    return False
            if pk.op == 'fencetso' and not ik.finished:
                if not all(self.entirely_satisfied(tid, q, hart[q]) for q in range(k)
                           if self.is_load(self.code[tid][q])):
                    return False
            if self.load_release(ins) and not ik.finished:
                return False
            if self.store_acquire(pk) and not ik.finished:
                return False
        return True

    def commit_store_cand(self, hart, tid, j):
        ins = self.code[tid][j]
        if not self.prev_addrs_determined(hart, tid, j):
            return False
        if not self.prev_wr_calculated(hart, tid, j):
            return False
        if not self.dataflow_committed(hart, tid, j):
            return False
        if not self.controlflow_committed(hart, tid, j):
            return False
        for k in range(j):
            pk = self.code[tid][k]
            ik = hart[k]
            if self.strong_barrier(pk) and not ik.finished:
                return False
            if self.fence_sw(pk) and not ik.finished:
                return False
            if self.store_release(ins) and self.viable_access(tid, k, ik) and not ik.finished:
                return False
            if self.load_acquire(pk) and not ik.finished:
                return False
            if pk.op == 'fencetso' and not ik.finished:
                return False
            if self.store_acquire(pk) and not ik.finished:
                return False
        if ins.op == 'sc':
            lr = self.paired_lr(hart, tid, j)
            if lr is None or not hart[lr].finished:
                return False
            for (w, _) in self.wrf_all(hart[lr]):
                if w.tid == tid:
                    sw = hart[w.idx].sw
                    if sw is None or w.wid not in {p.wid for p in sw.prop}:
                        return False
        return True

    def paired_lr(self, hart, tid, j):
        if self.code[tid][j].op == 'amo':
            return j
        for k in range(j - 1, -1, -1):
            op = self.code[tid][k].op
            if op == 'lr':
                return k
            if op == 'sc':
                return None
        return None

    def write_co_check(self, hart, tid, j, w):
        """pop_write_co_check for write w of instruction j."""
        mbr = self.might_be_restarted(hart, tid, j)
        wb = wbytes(w)
        for k in range(j):
            ik = hart[k]
            if ik.sr is not None:
                for n, rr in enumerate(ik.sr.rrs):
                    if rrbytes(rr) & wb:
                        if ik.sr.unsat[n]:
                            return False
                        if k in mbr:
                            return False
        for k in range(j):
            ik = hart[k]
            if ik.sc_ok is False:
                continue
            for w2 in self.unprop_writes(ik):
                if wbytes(w2) & wb:
                    return False
        # po-later reads partially satisfied by forwarding from w must have
        # their remaining slices requested (never in flat unless satisfied)
        for k in range(j + 1, len(hart)):
            ik = hart[k]
            if ik.sr is None:
                continue
            for n, rr in enumerate(ik.sr.rrs):
                if any(x.wid == w.wid for (x, _) in ik.sr.wrf[n]) and ik.sr.unsat[n]:
                    if rr not in ik.sr.requested:
                        return False
        return True

    def fixed_write(self, hart, tid, k):
        ins = self.code[tid][k]
        if ins.op in ('sc', 'amo'):
            return False
        return self.dataflow_committed(hart, tid, k)

    def load_finish_co_check(self, hart, tid, j):
        i = hart[j]
        if self.prev_addrs_determined(hart, tid, j) and self.prev_wr_calculated(hart, tid, j):
            mbr = self.might_be_restarted(hart, tid, j)
        else:
            mbr = {k for k in range(j) if not hart[k].finished}
        for n, rr in enumerate(i.sr.rrs):
            ws = list(i.sr.wrf[n])
            for k in range(j - 1, -1, -1):
                ik = hart[k]
                if not self.fully_determined_address(hart, tid, k):
                    return False
                if not self.all_wr_calculated(tid, k, ik):
                    return False
                # parts not overwritten by k's propagated writes
                prop = self.prop_writes(ik)
                if prop:
                    covered = frozenset().union(*[wbytes(w) for w in prop])
                    ws = [(w, s - covered) for (w, s) in ws if s - covered]
                if not ik.finished and self.fixed_write(hart, tid, k) and ik.sw is not None:
                    fw = {w.wid for w in ik.sw.pot_writes}
                    ws = [(w, s) for (w, s) in ws if w.wid not in fw]
                if not ws:
                    break
                allb = frozenset().union(*[s for (_, s) in ws])
                for w2 in self.unprop_writes(ik):
                    if wbytes(w2) & allb:
                        return False
                if not self.finished_load_part(ik) and ik.sr is not None:
                    fp = frozenset(range(ik.sr.addr, ik.sr.addr + ik.sr.size))
                    if allb & fp:
                        if k in mbr:
                            return False
                        for n2, rr2 in enumerate(ik.sr.rrs):
                            if self.sem == 'manual':
                                # the whole memory load operation must be
                                # satisfied if it overlaps the bytes read
                                if ik.sr.unsat[n2] and (rrbytes(rr2) & allb):
                                    return False
                            elif ik.sr.unsat[n2] & allb:
                                return False
        return True

    def finish_load_barrier_part(self, hart, tid, j):
        for k in range(j):
            pk = self.code[tid][k]
            ik = hart[k]
            if self.load_acquire(pk) and not ik.finished:
                return False
            if self.fence_sr(pk) and not ik.finished:
                return False
            if pk.op == 'fencetso' and not ik.finished:
                if not all(hart[q].finished for q in range(k) if self.is_load(self.code[tid][q])):
                    return False
        return True

    def finish_simple(self, hart, tid, j):
        return self.dataflow_committed(hart, tid, j) and self.controlflow_committed(hart, tid, j)

    def finish_cand(self, hart, tid, j):
        i = hart[j]
        ins = self.code[tid][j]
        if i.sw is not None and i.sw.committed:
            return True
        if i.fence_done:
            return True
        if self.is_load(ins) and i.sr is not None:
            return (self.finish_simple(hart, tid, j) and
                    self.finish_load_barrier_part(hart, tid, j) and
                    self.load_finish_co_check(hart, tid, j))
        return self.finish_simple(hart, tid, j)

    def commit_barrier_cand(self, hart, tid, j):
        ins = self.code[tid][j]
        if not self.dataflow_committed(hart, tid, j):
            return False
        for k in range(j):
            pk = self.code[tid][k]
            ik = hart[k]
            if self.strong_barrier(ins) and self.viable_access(tid, k, ik) and not ik.finished:
                return False
            if (self.fence_pr(ins)) and self.is_load(pk) and not ik.finished:
                return False
            if (self.fence_pw(ins)) and self.is_store(pk) and not ik.finished:
                return False
            if ins.op == 'fencetso' and self.viable_access(tid, k, ik) and not ik.finished:
                return False
        return True

    # ------------------------------------------------------------------
    # state helpers
    def reg_value_for(self, hart, tid, j, r):
        """Register read: (ok, src, value)."""
        if r == 0:
            return True, None, 0
        s = self.src[tid][j].get(r)
        if s is None:
            return True, None, self.init_regs[tid].get(r, 0)
        for (rr, deps, v) in hart[s].reg_writes:
            if rr == r:
                return True, s, v
        return False, s, None

    @staticmethod
    def rv(i, r):
        if not r:
            return 0
        for (rr, _, v) in reversed(i.reg_reads):
            if rr == r:
                return v
        raise KeyError(r)

    @staticmethod
    def setinst(hart, j, inst):
        return hart[:j] + (inst,) + hart[j + 1:]

    def restart(self, hart, tid, restarts):
        h = list(hart)
        for k in restarts:
            i = h[k]
            assert not i.finished, ('restart finished', tid, k)
            assert not self.prop_writes(i), ('restart propagated', tid, k)
            h[k] = INIT_INST._replace(sc_ok=i.sc_ok)
        return tuple(h)

    # ------------------------------------------------------------------
    def eager(self, hart, tid):
        """Apply eager transitions until none is enabled."""
        changed = True
        while changed:
            changed = False
            for j in range(len(hart)):
                nh = self.eager_step(hart, tid, j)
                if nh is not None:
                    hart = nh
                    changed = True
                    break
        return hart

    def eager_step(self, hart, tid, j):
        i = hart[j]
        if i.finished:
            return None
        ins = self.code[tid][j]
        prog = self.progs[tid][j]
        if i.pending == 'read':
            if i.sr is not None and all(not u for u in i.sr.unsat) and i.sr.value is None:
                # complete load operations (all writes have values)
                bs = {}
                for ws in i.sr.wrf:
                    for (w, s) in ws:
                        if w.value is None:
                            return None
                        for x in s:
                            bs[x] = w.value[x - w.addr]
                raw = tuple(bs[x] for x in range(i.sr.addr, i.sr.addr + i.sr.size))
                v = load_value(ins, raw)
                sr = i.sr._replace(value=from_bytes(raw))
                ni = i._replace(sr=sr, pending=None, step=i.step + 1,
                                locals=i.locals + (v,))
                return self.setinst(hart, j, ni)
            return None
        if i.pending == 'write':
            sw = i.sw
            if not sw.committed:
                if ins.op == 'sc':
                    return None   # commit+propagate is a non-eager transition
                if self.commit_store_cand(hart, tid, j):
                    return self.setinst(hart, j, i._replace(sw=sw._replace(committed=True)))
                return None
            if not sw.pot_writes and not sw.pot_addrs:
                # complete store operations
                ni = i._replace(pending=None)
                if ins.op == 'sc':
                    ni = ni._replace(locals=ni.locals + (0,))
                return self.setinst(hart, j, ni)
            return None
        if i.pending == 'amo':
            return None
        if i.step >= len(prog):
            return None
        stp = prog[i.step]
        kind = stp[0]
        if kind == 'rd':
            ok, s, v = self.reg_value_for(hart, tid, j, stp[1])
            if not ok:
                return None
            ni = i._replace(reg_reads=i.reg_reads + ((stp[1], s, v),),
                            locals=i.locals + (v,), step=i.step + 1)
            return self.setinst(hart, j, ni)
        if kind == 'wr':
            if ins.op == 'alu':
                v = alu(ins, self.rv(i, ins.rs1), self.rv(i, ins.rs2))
            elif ins.op in ('load', 'lr', 'amo'):
                v = i.locals[-1]
            elif ins.op == 'sc':
                v = i.locals[-1]
            else:
                raise ValueError
            if ins.rd:
                deps = (frozenset(s for (_, s, _) in i.reg_reads if s is not None),
                        self.read_completed(i))
                ni = i._replace(reg_writes=i.reg_writes + ((ins.rd, deps, v),),
                                step=i.step + 1)
            else:
                ni = i._replace(step=i.step + 1)
            return self.setinst(hart, j, ni)
        if kind == 'mread':
            addr = (self.rv(i, ins.rs1) + ins.imm) & MASK
            size = ins.size
            if addr % size == 0:
                rrs = (RR(tid, j, 0, addr, size),)
            else:
                rrs = tuple(RR(tid, j, k, addr + k, 1) for k in range(size))
            sr = SR(addr, size, rrs, tuple(rrbytes(r) for r in rrs), tuple(() for _ in rrs),
                    frozenset(), None)
            ni = i._replace(sr=sr, pending='amo' if ins.op == 'amo' else 'read')
            return self.setinst(hart, j, ni)
        if kind == 'ea':
            addr = (self.rv(i, ins.rs1) + ins.imm) & MASK
            size = ins.size
            if addr % size == 0:
                pa = (((tid, j, 0), tid, j, addr, size),)
            else:
                pa = tuple(((tid, j, k), tid, j, addr + k, 1) for k in range(size))
            sw = SW(addr, size, pa, (), (), False)
            ni = i._replace(sw=sw, step=i.step + 1)
            return self.setinst(hart, j, ni)
        if kind == 'memv':
            data = self.rv(i, ins.rs2)
            full = to_bytes(data, ins.size)
            writes = tuple(Write(w[0], w[1], w[2], w[3], w[4],
                                 tuple(full[w[3] - i.sw.addr: w[3] - i.sw.addr + w[4]]))
                           for w in i.sw.pot_addrs)
            sw = i.sw._replace(pot_addrs=(), pot_writes=writes)
            ni = i._replace(sw=sw, pending='write', step=i.step + 1)
            return self.setinst(hart, j, ni)
        if kind == 'excl':
            if i.sc_ok is not None:
                if i.sc_ok:
                    return self.setinst(hart, j, i._replace(step=i.step + 1))
                ni = i._replace(step=len(prog) - 2, locals=i.locals + (1,), reg_reads=())
                return self.setinst(hart, j, ni)
            return None
        if kind == 'bar':
            if self.commit_barrier_cand(hart, tid, j):
                ni = i._replace(fence_done=True, step=i.step + 1)
                return self.setinst(hart, j, ni)
            return None
        if kind == 'done':
            if self.finish_cand(hart, tid, j):
                return self.setinst(hart, j, i._replace(finished=True))
            return None
        raise ValueError(kind)

    # ------------------------------------------------------------------
    def memory_read(self, mem, b):
        return mem.get(b)

    def nonEager(self, state):
        harts, mem, hist = state
        out = []
        for tid, hart in enumerate(harts):
            for j, i in enumerate(hart):
                if i.finished:
                    continue
                ins = self.code[tid][j]
                if i.pending == 'read' and i.sr is not None and any(i.sr.unsat):
                    if not self.read_request_cand(hart, tid, j):
                        continue
                    for n, rr in enumerate(i.sr.rrs):
                        if not i.sr.unsat[n] or rr in i.sr.requested:
                            continue
                        # forwarding
                        fw = self.forward_slices(hart, tid, j, rr, i.sr.unsat[n])
                        if fw is not None:
                            out.append(('fwd', tid, j, n, fw))
                        out.append(('mem', tid, j, n))
                elif i.pending == 'write' and i.sw.committed and i.sw.pot_writes:
                    for w in i.sw.pot_writes:
                        if self.write_co_check(hart, tid, j, w):
                            out.append(('prop', tid, j, w))
                elif i.pending == 'write' and not i.sw.committed and ins.op == 'sc':
                    w = i.sw.pot_writes[0]
                    if self.commit_store_cand(hart, tid, j) and self.write_co_check(hart, tid, j, w):
                        out.append(('scprop', tid, j))
                elif i.pending == 'amo':
                    if self.amo_cand(hart, tid, j):
                        out.append(('amo', tid, j))
                elif (i.pending is None and i.step < len(self.progs[tid][j]) and
                      self.progs[tid][j][i.step][0] == 'excl' and i.sc_ok is None):
                    out.append(('scfail', tid, j))
                    if self.paired_lr(hart, tid, j) is not None:
                        out.append(('scpot', tid, j))
        return out

    def forward_slices(self, hart, tid, j, rr, unsat):
        """pop_possible_write_forward_slices: returns (unsat', [(w, s)])"""
        # relevant writes, most recent first
        relevant = []
        for k in range(j - 1, -1, -1):
            ik = hart[k]
            for w in self.unprop_writes(ik) + self.prop_writes(ik):
                relevant.append((w, wbytes(w), k))
            for (w, s) in self.wrf_all(ik):
                if w.tid != tid:
                    relevant.append((w, s, k))
        need = set(unsat)
        provided = []
        for (w, s, k) in relevant:
            got = need & s
            if got:
                provided.append((w, frozenset(got), k))
                need -= got
            if not need:
                break
        clean = []
        for (w, s, k) in provided:
            ik = hart[k]
            pk = self.code[tid][k]
            if w.tid != tid:
                continue
            if self.is_sc_like(pk):
                continue
            if w.value is None:
                continue
            if any(x.wid == w.wid for x in self.prop_writes(ik)):
                continue
            clean.append((w, s))
        if not clean:
            return None
        rem = frozenset(unsat) - frozenset().union(*[s for (_, s) in clean])
        return (rem, tuple(clean))

    def amo_cand(self, hart, tid, j):
        i = hart[j]
        w = Write(*i.sw.pot_addrs[0], None)
        return (self.read_request_cand(hart, tid, j) and
                self.finish_simple(hart, tid, j) and
                self.finish_load_barrier_part(hart, tid, j) and
                self.commit_store_cand(hart, tid, j) and
                self.write_co_check(hart, tid, j, w))

    # ------------------------------------------------------------------
    def apply(self, state, tr):
        harts, mem, hist = state
        kind, tid = tr[0], tr[1]
        hart = harts[tid]
        if kind == 'fwd':
            _, _, j, n, (rem, ws) = tr
            i = hart[j]
            sr = i.sr
            unsat = sr.unsat[:n] + (rem,) + sr.unsat[n + 1:]
            wrf = sr.wrf[:n] + (tuple(ws) + sr.wrf[n],) + sr.wrf[n + 1:]
            ni = i._replace(sr=sr._replace(unsat=unsat, wrf=wrf))
            hart = self.setinst(hart, j, ni)
            roots = self.read_restart_roots(hart, tid, j, sr.rrs[n], wss=list(ws))
            rs = self.dependent_suffix(hart, tid, roots, j + 1)
            hart = self.restart(hart, tid, rs)
        elif kind == 'mem':
            _, _, j, n = tr
            i = hart[j]
            sr = i.sr
            new = {}
            for x in sr.unsat[n]:
                w = mem[x]
                new.setdefault(w, set()).add(x)
            new_ws = tuple((w, frozenset(s)) for w, s in sorted(new.items(), key=lambda p: str(p[0].wid)))
            allws = new_ws + sr.wrf[n]
            unsat = sr.unsat[:n] + (frozenset(),) + sr.unsat[n + 1:]
            wrf = sr.wrf[:n] + (allws,) + sr.wrf[n + 1:]
            ni = i._replace(sr=sr._replace(unsat=unsat, wrf=wrf,
                                            requested=sr.requested | {sr.rrs[n]}))
            hart = self.setinst(hart, j, ni)
            roots = self.read_restart_roots(hart, tid, j, sr.rrs[n], wss=list(allws))
            rs = self.dependent_suffix(hart, tid, roots, j + 1)
            hart = self.restart(hart, tid, rs)
        elif kind == 'prop':
            _, _, j, w = tr
            hart, mem, hist = self.propagate(hart, tid, j, w, mem, hist)
        elif kind == 'scprop':
            _, _, j = tr
            i = hart[j]
            w = i.sw.pot_writes[0]
            lr = self.paired_lr(hart, tid, j)
            if self.atomicity_ok(hart[lr], tid, hist):
                i = i._replace(sw=i.sw._replace(committed=True), sc_ok=True)
                hart = self.setinst(hart, j, i)
                hart, mem, hist = self.propagate(hart, tid, j, w, mem, hist)
            else:
                # failed_write_action: restart readers of the write (none:
                # sc writes are never forwarded) and continue with false
                prog = self.progs[tid][j]
                ni = i._replace(sw=None, sc_ok=False, pending=None,
                                step=len(prog) - 2, locals=i.locals + (1,))
                hart = self.setinst(hart, j, ni)
        elif kind == 'scfail':
            _, _, j = tr
            i = hart[j]
            prog = self.progs[tid][j]
            ni = i._replace(sc_ok=False, reg_reads=(), step=len(prog) - 2,
                            locals=i.locals + (1,))
            hart = self.setinst(hart, j, ni)
        elif kind == 'scpot':
            _, _, j = tr
            i = hart[j]
            hart = self.setinst(hart, j, i._replace(step=i.step + 1))
        elif kind == 'amo':
            _, _, j = tr
            hart, mem, hist = self.do_amo(hart, tid, j, mem, hist)
        harts = harts[:tid] + (hart,) + harts[tid + 1:]
        return (harts, mem, hist)

    def propagate(self, hart, tid, j, w, mem, hist):
        i = hart[j]
        sw = i.sw
        pot = tuple(x for x in sw.pot_writes if x.wid != w.wid)
        ni = i._replace(sw=sw._replace(pot_writes=pot, prop=(w,) + sw.prop))
        hart = self.setinst(hart, j, ni)
        mem = dict(mem)
        for x in wbytes(w):
            mem[x] = w
        hist = hist + (w,) if self.has_sc else hist
        roots = self.write_restart_roots(hart, tid, j, [w])
        rs = self.dependent_suffix(hart, tid, roots, j + 1)
        hart = self.restart(hart, tid, rs)
        return hart, mem, hist

    def atomicity_ok(self, lr_inst, tid, hist):
        """check_potential_atomicity: no write from another hart overlapping
        the bytes the lr read, coherence-after the write it read."""
        for (w, s) in self.wrf_all(lr_inst):
            seen = False
            for h in hist:
                if h.wid == w.wid:
                    seen = True
                    continue
                if seen and h.tid != tid and (wbytes(h) & s):
                    return False
            if not seen:
                # the write must have been propagated before the sc
                return False
        return True

    def do_amo(self, hart, tid, j, mem, hist):
        i = hart[j]
        ins = self.code[tid][j]
        sr = i.sr
        # satisfy from memory
        new = {}
        for x in sr.unsat[0]:
            new.setdefault(mem[x], set()).add(x)
        ws = tuple((w, frozenset(s)) for w, s in sorted(new.items(), key=lambda p: str(p[0].wid)))
        raw = []
        for x in range(sr.addr, sr.addr + sr.size):
            w = mem[x]
            raw.append(w.value[x - w.addr])
        raw = tuple(raw)
        old = from_bytes(raw)
        sr2 = sr._replace(unsat=(frozenset(),), wrf=(ws,), requested=frozenset(sr.rrs),
                          value=old)
        rs2 = self.rv(i, ins.rs2)
        newv = amo_new(ins, old, rs2)
        pa = i.sw.pot_addrs[0]
        w = Write(pa[0], pa[1], pa[2], pa[3], pa[4], to_bytes(newv, ins.size))
        ni = i._replace(sr=sr2, sw=i.sw._replace(pot_addrs=(), pot_writes=(w,), committed=True),
                        pending=None, locals=i.locals + (load_value(ins, raw),),
                        step=i.step + 1, sc_ok=True)
        hart = self.setinst(hart, j, ni)
        roots = self.read_restart_roots(hart, tid, j, sr.rrs[0], wss=list(ws))
        rs = self.dependent_suffix(hart, tid, roots, j + 1)
        hart = self.restart(hart, tid, rs)
        hart, mem, hist = self.propagate(hart, tid, j, w, mem, hist)
        return hart, mem, hist

    # ------------------------------------------------------------------
    def initial(self):
        mem = {}
        hist = []
        for nme, base in self.t.addr.items():
            v = self.t.init_mem.get(nme, 0)
            sz = self.t.loc_size[nme]
            w = Write(('init', nme), -1, -1, base, sz, to_bytes(v, sz))
            for x in range(base, base + sz):
                mem[x] = w
            hist.append(w)
        harts = tuple(tuple(INIT_INST for _ in code) for code in self.code)
        return (harts, mem, tuple(hist) if self.has_sc else ())

    def key(self, state):
        harts, mem, hist = state
        return (harts, tuple(sorted(mem.items())), hist)

    def close(self, state):
        harts, mem, hist = state
        harts = tuple(self.eager(h, tid) for tid, h in enumerate(harts))
        return (harts, mem, hist)

    def run(self):
        start = self.close(self.initial())
        seen = set()
        stack = [start]
        finals = set()
        self.deadlocks = 0
        nstates = 0
        while stack:
            st = stack.pop()
            k = self.key(st)
            if k in seen:
                continue
            seen.add(k)
            nstates += 1
            if nstates > self.max_states:
                raise RuntimeError('state limit')
            trs = self.nonEager(st)
            if not trs:
                if all(i.finished for h in st[0] for i in h):
                    finals.add(self.outcome(st))
                else:
                    self.deadlocks += 1
                continue
            for tr in trs:
                stack.append(self.close(self.apply(st, tr)))
        self.nstates = nstates
        return finals

    def outcome(self, st):
        harts, mem, hist = st
        regs = {}
        for tid, h in enumerate(harts):
            vals = dict(self.init_regs[tid])
            for j, i in enumerate(h):
                for (r, d, v) in i.reg_writes:
                    vals[r] = v
            for r in range(1, 32):
                regs[(tid, r)] = vals.get(r, 0)
        m = {}
        for nme, base in self.t.addr.items():
            bs = []
            for x in range(base, base + self.t.loc_size[nme]):
                w = mem[x]
                bs.append(w.value[x - w.addr])
            m[nme] = from_bytes(bs)
        return (tuple(sorted(regs.items())), tuple(sorted(m.items())))
