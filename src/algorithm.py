import itertools
import math
import heapq
import numpy as np
import re

_LAST_STEPS: list[dict] = []

'''Error Model'''
def compute_error_model(file_dem):

    if isinstance(file_dem, str):
        lines = file_dem.splitlines()
    else:
        lines = list(file_dem)

    error_re = re.compile(r'^\s*error\(([^)]+)\)\s*(.*)$')
    token_re = re.compile(r'([DL])(\d+)')

    error_records = []   # list of (prob, [D 索引列表], [L 索引列表])
    max_d = -1
    max_l = -1

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        m = error_re.match(line)
        if not m:
            # 跳过 detector(...) / shift_detectors / logical_observable / repeat 等
            continue
        prob = float(m.group(1))
        d_list, l_list = [], []
        for kind, idx in token_re.findall(m.group(2)):
            idx = int(idx)
            if kind == 'D':
                d_list.append(idx)
                if idx > max_d:
                    max_d = idx
            else:  # 'L'
                l_list.append(idx)
                if idx > max_l:
                    max_l = idx
        error_records.append((prob, d_list, l_list))

    num_errors = len(error_records)
    num_detectors = max_d + 1 if max_d >= 0 else 0
    num_logicals  = max_l + 1 if max_l >= 0 else 0

    parity_matrix    = np.zeros((num_detectors, num_errors), dtype=np.uint8)
    logical_variable = np.zeros((num_logicals,  num_errors), dtype=np.uint8)
    error_probability = np.zeros(num_errors, dtype=np.float64)

    for j, (prob, d_list, l_list) in enumerate(error_records):
        error_probability[j] = prob
        for d in d_list:
            parity_matrix[d, j] = 1
        for l in l_list:
            logical_variable[l, j] = 1                    

    return parity_matrix, error_probability, logical_variable


'''Adjacency precomputation (reusable across syndromes for the same H)'''
def build_adjacency(parity_matrix):
    """
    Build (D, E) adjacency tuples once, so that running Tesseract on many
    syndromes that share the same H doesn't pay the O(M·N) construction
    cost on every call. Pass the returned tuple as ``_adjacency`` to
    ``tesseract`` to bypass the in-function build.

    Returns
    -------
    D : list[tuple[int, ...]]  — D[e] = detectors flipped by error e
    E : list[tuple[int, ...]]  — E[d] = errors that flip detector d
    """
    H = np.asarray(parity_matrix, dtype=np.uint8)
    M, N = H.shape
    # np.where runs in C and is ~10× faster than the original Python loop
    D = [tuple(int(d) for d in np.where(H[:, e])[0]) for e in range(N)]
    E = [tuple(int(e) for e in np.where(H[d, :])[0]) for d in range(M)]
    return D, E


'''A* search algorithm for quantum error correction decoding'''
def tesseract(parity_matrix, error_probability, syndrome, _adjacency=None):
    """
    Algorithm 1 of the Tesseract paper — A* search over error subsets to
    find a minimum-weight F whose syndrome equals the observed one.

    Parameters
    ----------
    parity_matrix     : (M, N) array_like of 0/1, M = num_detectors + num_logicals
    error_probability : (N,)  array_like of float in (0, 1)
    syndrome          : (M,)  array_like of 0/1   ← the FULL stacked syndrome
    _adjacency        : (D, E) tuple from ``build_adjacency(H)``.  If given,
                        skips the per-call O(M·N) adjacency rebuild — huge
                        speedup when decoding many syndromes against the
                        same H.

    Returns
    -------
    frozenset[int] | None
        Indices of decoded errors, or None if search fails / budget exhausted.

    Side effect
    -----------
    Fills module-level `_LAST_STEPS` with a per-pop trace; inspect via
    `visualize_steps()`.
    """
    print("[Tesseract] Running Tesseract decoder...")
    H = np.asarray(parity_matrix, dtype=np.uint8)
    p = np.asarray(error_probability, dtype=np.float64)
    s = np.asarray(syndrome, dtype=np.uint8)
    M, N = H.shape
    error_weights = -np.log(p / (1.0 - p))   # w_e = log((1-p_e)/p_e), > 0 for p<0.5

    # ---------- adjacency tables (reused across shots for the same H) ----------
    # D[e] = detectors flipped by error e
    # E[d] = errors that flip detector d
    if _adjacency is not None:
        D, E = _adjacency
    else:
        D, E = build_adjacency(H)

    # initial residual = observed syndrome itself (no errors chosen yet)
    x0 = frozenset(int(d) for d in range(M) if s[d])

    # ---------- helpers ----------
    def syndrome_of(F):
        """XOR-fold of D[e] over e in F (mod-2 column sum of selected H columns)"""
        active = set()
        for e in F:
            for d in D[e]:
                if d in active: active.discard(d)
                else:           active.add(d)
        return frozenset(active)

    def residual(F):
        """x = s XOR syndrome_of(F) — the still-unmatched detectors"""
        return x0.symmetric_difference(syndrome_of(F))

    def get_det_cost(x, d, F, cover, last_added):
        """
        Algorithm 3 — best per-detector cost contribution.

        Forbidden rules are checked *inline* per candidate (cheap),
        replacing the per-node O(N) ``forbidden_*`` set construction
        in the original code.
        """
        best = math.inf
        for e in E[d]:
            # Inline forbidden-set check — matches the union of
            # (precedence, at-most-two) but only for e not already in F.
            if e not in F:
                if e < last_added:                 # Rule 1 (precedence)
                    continue
                blocked = False
                for dd in D[e]:                    # Rule 2 (at-most-two)
                    if cover[dd] >= 2:
                        blocked = True
                        break
                if blocked:
                    continue
            overlap = 0
            for dd in D[e]:
                if dd in x: overlap += 1
            if overlap > 0:
                c = error_weights[e] / overlap
                if c < best: best = c
        return best

    def compute_h(x, F, cover, last_added):
        """Algorithm 2 — admissible heuristic: sum of per-detector min-costs"""
        if not x:
            return 0.0
        total = 0.0
        for d in x:
            c = get_det_cost(x, d, F, cover, last_added)
            if c == math.inf:
                return math.inf      # residual is unreachable from this node
            total += c
        return total

    # ---------- tunables (constants — tweak in source if needed) ----------
    BEAM_WIDTH = 5            # max |x| above min_dets seen so far
    PQ_LIMIT   = 200_000      # safety cap on heap pushes

    # ---------- initialise step trace ----------
    _LAST_STEPS.clear()       # publish empty trace for this run

    # Root node: empty F, zero cover, no precedence constraint
    root_cover = np.zeros(M, dtype=np.int32)
    h0 = compute_h(x0, frozenset(), root_cover, -1)
    if h0 == math.inf and len(x0) > 0:
        print("  [Tesseract] syndrome is unreachable — no decoding possible.")
        return None

    min_dets = len(x0)
    tiebreak = itertools.count()                                # heapq tiebreaker

    # heap item: (f, -|x|, tie, g, F, path)
    pq = []
    heapq.heappush(pq, (h0, -len(x0), next(tiebreak), 0.0, frozenset(), []))

    visited: set[frozenset] = set()
    num_pushed = 1

    # ---------- main A* loop ----------
    while pq:
        f, _xneg, _tie, g, F, path = heapq.heappop(pq)
        x = residual(F)

        _LAST_STEPS.append({
            'F':    F,
            'g':    g,
            'h':    f - g,
            'f':    f,
            'x':    x,
            'path': list(path),
        })

        # goal check
        if not x:
            print(f"  [Tesseract] solved: weight={len(F)}, cost={g:.4f}, steps={len(_LAST_STEPS)}")
            return F

        # beam pruning
        if len(x) > min_dets + BEAM_WIDTH:
            continue
        if len(x) < min_dets:
            min_dets = len(x)

        # no-revisit pruning (same residual = same sub-problem)
        if x in visited:
            continue
        visited.add(x)

        # Build cover / last_added for THIS node — replaces the O(N) frozenset
        # constructions from forbidden_precedence / forbidden_at_most_two.
        # Cost here is O(|F| · avg|D|) which is tiny.
        cover = np.zeros(M, dtype=np.int32)
        for e_f in F:
            for d in D[e_f]:
                cover[d] += 1
        last_added = path[-1] if path else -1

        # detector to resolve next (paper default: lowest index)
        d_min = min(x)

        # expand children
        for e in E[d_min]:
            if e in F:
                continue
            if e < last_added:                     # Rule 1 (precedence), inline
                continue
            blocked = False
            for d in D[e]:                         # Rule 2 (at-most-two), inline
                if cover[d] >= 2:
                    blocked = True
                    break
            if blocked:
                continue

            F_new = F | {e}
            g_new = g + float(error_weights[e])
            x_new = residual(F_new)

            # cheap pre-push checks
            if len(x_new) > min_dets + BEAM_WIDTH:
                continue
            if x_new in visited:
                continue

            # child's cover = cover + Δ_e   (incremental, O(|D[e]|))
            cover_new = cover.copy()
            for d in D[e]:
                cover_new[d] += 1

            h_new = compute_h(x_new, F_new, cover_new, e)
            if h_new == math.inf:
                continue                            # provably unreachable

            heapq.heappush(pq, (g_new + h_new, -len(x_new), next(tiebreak),
                                g_new, F_new, path + [e]))
            num_pushed += 1
            if num_pushed > PQ_LIMIT:
                print(f"  [Tesseract] PQ budget {PQ_LIMIT} exhausted — returning None.")
                return None

    print("  heap drained without reaching x == ∅ — no solution.")
    return None


'''Brute-force oracle decoder for testing'''
def brute_force_decode(parity_matrix, error_probability, syndrome):
    print("Running brute-force decoder (only for small N ≤ 25)...")
    H = np.asarray(parity_matrix, dtype=np.uint8)
    p = np.asarray(error_probability, dtype=np.float64)
    s = np.asarray(syndrome, dtype=np.uint8)
    M, N = H.shape

    if N > 25:
        raise ValueError(
            f"brute_force_decode is O(2^N); refusing N={N} > 25. "
            "Use this only on simple_sample-sized inputs."
        )
    
    weights = -np.log(p / (1.0 - p))

    best_F: frozenset | None = None
    best_w = math.inf

    # Enumerate every 0/1 vector e of length N via integer bitmasks
    for mask in range(1 << N):
        e = np.fromiter(
            (((mask >> j) & 1) for j in range(N)),
            dtype=np.uint8, count=N,
        )
        # parity check (mod 2)
        if np.array_equal((H @ e) % 2, s):
            w = float(weights @ e)
            if w < best_w:
                best_w = w
                best_F = frozenset(j for j in range(N) if (mask >> j) & 1)
    print(f"Brute-force: best weight = {best_w:.5f} for error set {best_F}")
    return best_F


'''Track each step of the decoding process for visualization'''
def visualize_steps():
    """
    Pretty-print the per-pop trace recorded by the last call to tesseract().

    Each entry shows the node that was just popped from the priority queue:
        F     : current chosen-error set
        g(F)  : actual accumulated weight
        h(F)  : admissible heuristic estimate of remaining weight
        f(F)  : g + h  (priority used by the heap)
        x     : residual syndrome (detectors still active after applying F)
        path  : the order in which errors were added (rule-1 uses this)
    """
    if not _LAST_STEPS:
        print("(no steps recorded — run tesseract(...) first)")
        return

    n = len(_LAST_STEPS)
    print(f"Tesseract step trace — {n} pops")
    print("=" * 60)
    for i, step in enumerate(_LAST_STEPS):
        print(f"Step {i + 1} / {n}")
        print(f"  F (chosen errors) = {sorted(step['F'])}")
        print(f"  g(F)              = {step['g']:.4f}   actual accumulated cost")
        print(f"  h(F)              = {step['h']:.4f}   heuristic remaining")
        print(f"  f(F) = g + h      = {step['f']:.4f}   heap priority")
        print(f"  residual x        = {sorted(step['x'])}")
        if step['path']:
            print(f"  path (order)      = {step['path']}")
        print()

'''Simple sample for testing'''
def simple_sample():
    print('[Simple sample] Testing with a small parity matrix and error model...')
    H = np.array([[1, 0, 1, 0, 0],
                  [0, 1, 1, 0, 1],    
                  [1, 1, 0, 1, 0]], dtype=np.uint8)
    p_vec = np.array([0.1, 0.2, 0.3, 0.2, 0.15], dtype=np.float64)
    logical_variable = np.array([[1, 0, 1, 0, 1]], dtype=np.uint8)  # Logical variable
    error_weights = -np.log(p_vec/(1.0 - p_vec))
    N = H.shape[1]
    #generate a random error and its syndrome
    #error = np.random.rand(N) < p_vec
    error = np.array([1, 1, 1, 1, 1], dtype=np.uint8)  
    syndrome   = (H @ error) % 2          
    l_true     = (logical_variable @ error) % 2

    print("[Simple sample] parity matrix H:\n", H)
    print("[Simple sample] error probability vector p_vec:\n", p_vec)
    print("[Simple sample] randomly generated error:\n", error)
    print("[Simple sample] syndrome for the error:\n", syndrome)
    print("[Simple sample] error weights:\n", error_weights)
    print("[Simple sample] ground-truth logical flip ℓ_true =", l_true.tolist())

    print("\n[Brute-force]")
    e_bf_set = brute_force_decode(H, p_vec, syndrome)
    print("\n[Tesseract]")
    e_t_set  = tesseract(H, p_vec, syndrome)

    if e_bf_set is None or e_t_set is None:
        print("  one of the decoders failed — abort.")
        return

    # 4) ★ CHANGED — 把 frozenset 还原成 0/1 向量
    def set_to_vec(F):
        v = np.zeros(N, dtype=np.uint8)
        for j in F:
            v[j] = 1
        return v

    e_bf = set_to_vec(e_bf_set)
    e_t  = set_to_vec(e_t_set)

    # 5) ★ CHANGED — 用 L 推断每个 decoder 的逻辑翻转预测
    l_pred_bf = (logical_variable @ e_bf) % 2
    l_pred_t  = (logical_variable @ e_t)  % 2

    # 6) ★ CHANGED — 一并打印三方对比
    print("\n--- summary ---")
    print(f"  e_true          : {error.tolist()}")
    print(f"  e_bf            : {e_bf.tolist()}   (set = {sorted(e_bf_set)})")
    print(f"  e_t  (tesseract): {e_t.tolist()}   (set = {sorted(e_t_set)})")
    print()
    print(f"  H_det · e_bf = s_det ?  {np.array_equal((H @ e_bf) % 2, syndrome)}")
    print(f"  H_det · e_t  = s_det ?  {np.array_equal((H @ e_t)  % 2, syndrome)}")
    print()
    print(f"  ℓ_true              = {l_true.tolist()}")
    print(f"  ℓ̂  (brute-force)    = {l_pred_bf.tolist()}   match?  {np.array_equal(l_pred_bf, l_true)}")
    print(f"  ℓ̂  (tesseract)      = {l_pred_t.tolist()}    match?  {np.array_equal(l_pred_t,  l_true)}")
    print()

    # 7) ★ CHANGED — 三层判定（严格 / syndrome / logical-coset）
    print("--- three-level agreement ---")
    print(f"  A. strict e_bf == e_true ?  {np.array_equal(e_bf, error)}")
    print(f"     strict e_t  == e_true ?  {np.array_equal(e_t,  error)}")
    print(f"  B. syndrome matches (decoder must be 100%)  ── H@e==s")
    print(f"  C. logical coset matches  ── ℓ̂==ℓ_true")

    # 看 trace
    visualize_steps()


if __name__ == "__main__":
    path1 = "./testset/r=3,d=3,p=0.001,noise=si1000,c=surface_code_X,q=17,gates=cz.dem"
    path2 = "./testset/r=3,d=3,p=0.001,noise=si1000,c=surface_code_X,q=17,gates=cz.npz"

    with open(path1, "r") as f:
        file_dem = f.read()
    with np.load(path2, allow_pickle=True) as data:
        print("keys:", data.files)
        syndromes = data["syndromes"]
        obs_true  = data["obs_true"]
        e_true    = data["e_true"]
        p_vec     = data["p_vec"]

    H, p, L = compute_error_model(file_dem)
    print("parity_matrix shape =", H.shape)
    print("logical_variable shape =", L.shape)
    print("error_probability shape =", p.shape)
    np.testing.assert_allclose(p, p_vec, atol=1e-8)

    simple_sample()

    #tesseract(H, p_vec, syndromes)
