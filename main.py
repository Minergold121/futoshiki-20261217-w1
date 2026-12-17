import os
import sys

# Futoshiki solver.
#
# Each cell carries a bitmask of the values it can still take.
# Propagation is queue-driven: a singleton's value leaves its row and
# column, inequality bounds are carried through empty cells (a cell
# above a neighbour must exceed that neighbour's smallest possible
# value, and vice versa), and hidden singles are forced in rows and
# columns whose cells changed. Search branches on the open cell with
# the fewest candidates (ties toward the most inequalities), trying
# values in least-constraining order first.
#
# Most puzzles fall to that search in a few dozen nodes. One that does
# not is restarted after a probing pass: every candidate value of every
# open cell is tried under propagation, and a value whose trial leads
# to a contradiction is removed for good. That singleton-consistency
# pass is far too expensive to run on easy puzzles, hence the budget.

_LO = [(d & -d).bit_length() if d else 0 for d in range(256)]
_PC = [d.bit_count() for d in range(256)]
_TABLES = {}


def _tables(n):
    t = _TABLES.get(n)
    if t is None:
        peers = []
        unit_mask = []
        for r in range(n):
            for c in range(n):
                cells = [r * n + j for j in range(n) if j != c]
                cells += [i * n + c for i in range(n) if i != r]
                peers.append(tuple(cells))
                unit_mask.append((1 << r) | (1 << (n + c)))
        units = [tuple(range(r * n, r * n + n)) for r in range(n)]
        units += [tuple(range(c, n * n, n)) for c in range(n)]
        t = (peers, units, unit_mask)
        _TABLES[n] = t
    return t


class _Budget(Exception):
    pass


def solve(n, givens, edges):
    """givens: list of n*n ints (0 = empty). edges: list of (a, b), a < b.
    Returns list of n*n domain masks, each a single bit."""
    m = n * n
    full = (1 << n) - 1
    peers, units, unit_mask = _tables(n)
    greater = [[] for _ in range(m)]  # greater[a] = cells that must exceed a
    smaller = [[] for _ in range(m)]  # smaller[b] = cells that must be below b
    for a, b in edges:
        greater[a].append(b)
        smaller[b].append(a)
    # Branching scans cells in this order, so the first 2-candidate cell
    # found is also the one tied into the most inequalities.
    order = sorted(range(m), key=lambda i: -(len(greater[i]) + len(smaller[i])))
    nodes = [0]

    def propagate(dom, stack, hidden=True):
        # Queue-driven arc consistency; False on contradiction. Hidden
        # singles are checked in changed rows/columns whenever the
        # queue drains (skipped in probing trials, where the cheaper
        # propagation is enough to expose most contradictions).
        inq = bytearray(m)
        dirty = 0
        for i in stack:
            inq[i] = 1
            dirty |= unit_mask[i]
        while True:
            while stack:
                i = stack.pop()
                inq[i] = 0
                d = dom[i]
                if d == 0:
                    return False
                if d & (d - 1) == 0:
                    # Singleton: its value leaves the row and column.
                    nd = ~d
                    for p in peers[i]:
                        pd = dom[p]
                        if pd & d:
                            pd &= nd
                            if pd == 0:
                                return False
                            dom[p] = pd
                            dirty |= unit_mask[p]
                            if not inq[p]:
                                inq[p] = 1
                                stack.append(p)
                # Inequality bounds through this cell, filled or not.
                if greater[i]:
                    lo = _LO[d]  # smallest value still possible
                    if lo > 1:
                        keep = -1 << lo  # values above lo
                        for b in greater[i]:
                            bd = dom[b]
                            nb = bd & keep
                            if nb != bd:
                                if nb == 0:
                                    return False
                                dom[b] = nb
                                dirty |= unit_mask[b]
                                if not inq[b]:
                                    inq[b] = 1
                                    stack.append(b)
                if smaller[i]:
                    hi = d.bit_length()  # largest value still possible
                    if hi < n:
                        keep = (1 << (hi - 1)) - 1  # values below hi
                        for a in smaller[i]:
                            ad = dom[a]
                            na = ad & keep
                            if na != ad:
                                if na == 0:
                                    return False
                                dom[a] = na
                                dirty |= unit_mask[a]
                                if not inq[a]:
                                    inq[a] = 1
                                    stack.append(a)
            if not hidden or not dirty:
                return True
            # Hidden singles: a value fitting in exactly one cell of a
            # changed row/column must go there; a value fitting nowhere
            # in it is a contradiction.
            scan = dirty
            dirty = 0
            forced = False
            while scan:
                bit = scan & -scan
                scan ^= bit
                unit = units[bit.bit_length() - 1]
                once = 0
                twice = 0
                for i in unit:
                    d = dom[i]
                    twice |= once & d
                    once |= d
                if once != full:
                    return False
                singles = once & ~twice
                if singles:
                    for i in unit:
                        d = dom[i]
                        hit = d & singles
                        if hit and hit != d:
                            if hit & (hit - 1):
                                return False  # two forced values, one cell
                            dom[i] = hit
                            dirty |= unit_mask[i]
                            forced = True
                            if not inq[i]:
                                inq[i] = 1
                                stack.append(i)
            if not forced:
                return True

    def probe(dom, passes, hidden):
        # Remove every candidate whose trial propagation contradicts
        # itself. One cheap pass usually breaks a hard puzzle open;
        # the fixed-point form is the last resort.
        for _ in range(passes):
            changed = False
            for i in order:
                d = dom[i]
                if d & (d - 1):
                    vals = d
                    while vals:
                        bit = vals & -vals
                        vals ^= bit
                        if not dom[i] & bit:
                            continue
                        nd = dom.copy()
                        nd[i] = bit
                        if not propagate(nd, [i], hidden):
                            dom[i] &= ~bit
                            changed = True
                            if dom[i] == 0 or not propagate(dom, [i]):
                                return False
                            if not dom[i] & (dom[i] - 1):
                                break
            if not changed:
                break
        return True

    def search(dom, limit):
        nodes[0] += 1
        if limit and nodes[0] > limit:
            raise _Budget
        best = -1
        best_pc = 99
        for i in order:
            d = dom[i]
            if d & (d - 1):
                pc = _PC[d]
                if pc < best_pc:
                    best = i
                    best_pc = pc
                    if pc == 2:
                        break
        if best < 0:
            return dom
        vals = []
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            vals.append(bit)
        if len(vals) > 1:
            # Least-constraining value first: the value fewest peers
            # still hold disturbs the rest of the grid least.
            scored = []
            for bit in vals:
                s = 0
                for p in peers[best]:
                    if dom[p] & bit:
                        s += 1
                scored.append((s, bit))
            scored.sort()
            vals = [bit for _, bit in scored]
        for bit in vals:
            nd = dom.copy()
            nd[best] = bit
            if propagate(nd, [best]):
                r = search(nd, limit)
                if r is not None:
                    return r
        return None

    dom = [full] * m
    stack = []
    for i, g in enumerate(givens):
        if g:
            dom[i] = 1 << (g - 1)
            stack.append(i)
    for a, b in edges:
        stack.append(a)
        stack.append(b)
    if not propagate(dom, stack):
        return None
    try:
        return search(dom.copy(), 40)
    except _Budget:
        pass
    if not probe(dom, 1, False):
        return None
    nodes[0] = 0
    try:
        return search(dom.copy(), 600)
    except _Budget:
        pass
    if not probe(dom, m * n, True):
        return None
    nodes[0] = 0
    return search(dom, 0)


def run(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    t = nums[0]
    pos = 1
    out = bytearray()
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        m = n * n
        givens = nums[pos:pos + m]
        pos += m
        edges = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            edges.append((r1 * n + c1, r2 * n + c2))
        dom = solve(n, givens, edges)
        for r in range(n):
            base = r * n
            for c in range(n):
                if c:
                    out.append(32)
                out.append(48 + dom[base + c].bit_length())
            out.append(10)
    return bytes(out)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = [x for x in os.listdir(in_dir) if x.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open(os.path.join(in_dir, name), "rb") as f:
            data = f.read()
        result = run(data)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "wb") as f:
            f.write(result)
    else:
        sys.stdout.buffer.write(run(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
