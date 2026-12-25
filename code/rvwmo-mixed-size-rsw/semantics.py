"""Value semantics shared by the axiomatic and operational models."""
MASK = (1 << 64) - 1


def sext(v, size):
    bits = 8 * size
    v &= (1 << bits) - 1
    if v >> (bits - 1):
        v -= 1 << bits
    return v & MASK


def alu(ins, a, b):
    op = ins.alu
    imm = ins.imm & MASK
    if op == 'addi':
        return (a + imm) & MASK
    if op == 'ori':
        return (a | imm) & MASK
    if op == 'xori':
        return (a ^ imm) & MASK
    if op == 'andi':
        return (a & imm) & MASK
    if op == 'slli':
        return (a << (ins.imm & 63)) & MASK
    if op == 'srli':
        return (a >> (ins.imm & 63)) & MASK
    if op == 'add':
        return (a + b) & MASK
    if op == 'sub':
        return (a - b) & MASK
    if op == 'xor':
        return a ^ b
    if op == 'or':
        return a | b
    if op == 'and':
        return a & b
    if op == 'sll':
        return (a << (b & 63)) & MASK
    if op == 'srl':
        return a >> (b & 63)
    raise ValueError(op)


def to_bytes(v, size):
    return tuple((v >> (8 * k)) & 0xff for k in range(size))


def from_bytes(bs):
    v = 0
    for k, b in enumerate(bs):
        v |= b << (8 * k)
    return v


def load_value(ins, bs):
    v = from_bytes(bs)
    if ins.op == 'load' and not ins.signed:
        return v
    if ins.size == 8:
        return v
    return sext(v, ins.size)


def amo_new(ins, old_raw, rs2):
    size = ins.size
    o = sext(old_raw, size) if size < 8 else old_raw
    r = sext(rs2, size) if size < 8 else rs2 & MASK
    op = ins.amo

    def signed(x):
        return x - (1 << 64) if x >> 63 else x
    if op == 'swap':
        n = r
    elif op == 'add':
        n = o + r
    elif op == 'or':
        n = o | r
    elif op == 'and':
        n = o & r
    elif op == 'xor':
        n = o ^ r
    elif op == 'max':
        n = o if signed(o) >= signed(r) else r
    elif op == 'min':
        n = o if signed(o) <= signed(r) else r
    elif op == 'maxu':
        n = max(o, r)
    elif op == 'minu':
        n = min(o, r)
    else:
        raise ValueError(op)
    return n & ((1 << (8 * size)) - 1)
