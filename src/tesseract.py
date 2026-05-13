"""
Python implementation of the Tesseract A* decoder.
Reference: "Tesseract: A Search-Based Decoder for Quantum Error Correction"
           https://arxiv.org/pdf/2503.10988
"""

import heapq
import math
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

INF = math.inf


# ---------------------------------------------------------------------------
# Data structures (mirror of common.h)
# ---------------------------------------------------------------------------

@dataclass
class Error:
    """A weighted hyperedge: one error mechanism in the DEM."""
    likelihood_cost: float   # log((1-p)/p)
    detectors: list[int]     # detectors this error activates
    observables: list[int]   # logical observables this error flips

    @staticmethod
    def from_probability(p: float, detectors: list[int], observables: list[int]) -> "Error":
        cost = math.log((1 - p) / p) if 0 < p < 1 else (0.0 if p == 0 else INF)
        return Error(cost, detectors, observables)

    def probability(self) -> float:
        return 1.0 / (1.0 + math.exp(self.likelihood_cost))


@dataclass
class TesseractConfig:
    errors: list[Error]
    det_beam: int = 5
    beam_climbing: bool = False
    no_revisit_dets: bool = True
    verbose: bool = False
    pqlimit: int = 200_000
    det_orders: list[list[int]] = field(default_factory=list)  # [] → default index order
    det_penalty: float = 0.0


@dataclass(order=True)
class Node:
    """Priority queue node. Sorted by (cost ASC, num_dets DESC)."""
    cost: float
    neg_num_dets: int        # negated so that more dets = lower priority (max-heap trick)
    depth: int = field(compare=False)
    # Index into error_chain_arena; -1 means root (no errors chosen yet)
    error_chain_idx: int = field(compare=False, default=-1)


# ---------------------------------------------------------------------------
# Algorithm 1 – precompute lookup tables
# ---------------------------------------------------------------------------

class TesseractDecoder:
    def __init__(self, config: TesseractConfig):
        self.config = config
        errors = config.errors
        num_errors = len(errors)
        num_detectors = (max(d for e in errors for d in e.detectors) + 1
                         if any(e.detectors for e in errors) else 0)

        self.num_errors = num_errors
        self.num_detectors = num_detectors

        # d2e[d] = sorted list of error indices that activate detector d
        # sorted by likelihood_cost / |detectors| ASC  (cheapest first)
        self.d2e: list[list[int]] = [[] for _ in range(num_detectors)]
        self.edets: list[list[int]] = [e.detectors for e in errors]

        for ei, error in enumerate(errors):
            for d in error.detectors:
                self.d2e[d].append(ei)

        # error_costs[ei] = (likelihood_cost, min_cost = likelihood_cost / |detectors|)
        self.error_costs: list[tuple[float, float]] = [
            (e.likelihood_cost, e.likelihood_cost / len(e.detectors) if e.detectors else INF)
            for e in errors
        ]

        # sort d2e by min_cost ascending (enables early-exit in get_detcost)
        for d in range(num_detectors):
            self.d2e[d].sort(key=lambda ei: self.error_costs[ei][1])

        # eneighbors[ei] = detectors that are neighbours of ei but not in edets[ei]
        # Used for O(1) heuristic update when ei is added to the error set
        edets_sets = [set(e.detectors) for e in errors]
        self.eneighbors: list[list[int]] = []
        for ei in range(num_errors):
            neighbor_dets: set[int] = set()
            for d in errors[ei].detectors:
                for oei in self.d2e[d]:
                    neighbor_dets |= edets_sets[oei]
            neighbor_dets -= edets_sets[ei]
            self.eneighbors.append(sorted(neighbor_dets))

        # default detector order: 0, 1, 2, ...
        if not config.det_orders:
            config.det_orders = [list(range(num_detectors))]

        # state set after each decode call
        self.predicted_errors: list[int] = []
        self.low_confidence: bool = False

    # -----------------------------------------------------------------------
    # Algorithm 3 – GetDetCost(d, blocked, det_counts)
    # -----------------------------------------------------------------------

    def _get_detcost(self, d: int,
                     blocked: list[bool],
                     det_counts: list[int]) -> float:
        """
        Returns min over unblocked errors e incident to d of:
            likelihood_cost(e) / |active detectors of e|

        plus det_penalty.
        Early-exit: d2e[d] is sorted by min_cost, so once the lower bound
        exceeds current best we can stop.
        """
        min_cost = INF
        min_dct_count = 2**32 - 1

        for ei in self.d2e[d]:
            lc, mc = self.error_costs[ei]
            # early exit: remaining errors can only be worse
            if lc * min_dct_count >= min_cost * len(self.edets[ei]):
                break
            if blocked[ei]:
                continue
            cnt = det_counts[ei]
            if cnt > 0 and lc * min_dct_count < min_cost * cnt:
                min_cost = lc
                min_dct_count = cnt

        return (min_cost / min_dct_count if min_dct_count > 0 else INF) + self.config.det_penalty

    # -----------------------------------------------------------------------
    # Algorithm 1 – core A* search (single detector order + beam)
    # -----------------------------------------------------------------------

    def _decode_single(self, detections: list[int],
                       det_order_idx: int,
                       det_beam: int) -> tuple[list[int], bool]:
        """
        Single A* run with a fixed detector ordering and beam width.

        Returns (predicted_error_indices, low_confidence).
        """
        cfg = self.config
        det_order = cfg.det_orders[det_order_idx]

        # --- initialise detector bitset and per-error active-detector counts ---
        active = np.zeros(self.num_detectors, dtype=np.bool_)
        for d in detections:
            active[d] = True

        # det_counts[ei] = number of currently active detectors in error ei
        det_counts = np.zeros(self.num_errors, dtype=np.int32)
        for d in detections:
            for ei in self.d2e[d]:
                det_counts[ei] += 1

        # blocked[ei]: error ei is forbidden (precedence pruning)
        blocked = np.zeros(self.num_errors, dtype=np.bool_)

        # --- initial A* heuristic cost h(∅) = Σ_d GetDetCost(d) ---
        det_counts_list = det_counts.tolist()
        blocked_list = blocked.tolist()
        initial_cost = sum(
            self._get_detcost(d, blocked_list, det_counts_list)
            for d in detections
        )

        if initial_cost == INF:
            return [], True

        num_dets_initial = len(detections)
        min_num_dets = num_dets_initial
        max_num_dets = num_dets_initial + det_beam

        # --- error_chain_arena: list of (error_index, min_detector, parent_idx) ---
        arena: list[tuple[int, int, int]] = []

        # visited[num_dets] = set of active-detector bitsets seen at that depth
        visited: dict[int, set[bytes]] = {}

        pq: list[Node] = []
        heapq.heappush(pq, Node(initial_cost, -num_dets_initial, 0, -1))
        num_pushed = 1

        while pq:
            node = heapq.heappop(pq)
            num_dets = -node.neg_num_dets

            if num_dets > max_num_dets:
                continue

            # --- reconstruct active detector set for this node ---
            node_active = active.copy()
            node_det_counts = det_counts.copy()
            node_blocked = blocked.copy()
            self._apply_chain(node.error_chain_idx, arena,
                              node_active, node_det_counts, node_blocked)

            # --- goal check: all detectors resolved ---
            if num_dets == 0:
                return self._trace_errors(node.error_chain_idx, arena), False

            # --- no-revisit pruning ---
            key = node_active.tobytes()
            if cfg.no_revisit_dets:
                if key in visited.get(num_dets, set()):
                    continue
                visited.setdefault(num_dets, set()).add(key)

            # --- update beam window if we reached a new minimum ---
            if num_dets < min_num_dets:
                min_num_dets = num_dets
                if cfg.no_revisit_dets:
                    for k in range(min_num_dets + det_beam + 1, max_num_dets + 1):
                        visited.pop(k, None)
                max_num_dets = min(max_num_dets, min_num_dets + det_beam)

            # --- find the minimum active detector (by det_order) ---
            min_detector = next(
                (det_order[i] for i in range(self.num_detectors)
                 if node_active[det_order[i]]),
                None
            )
            if min_detector is None:
                continue

            na_list = node_active.tolist()
            ndc_list = node_det_counts.tolist()
            nb_list = node_blocked.tolist()

            # cache of already-computed detcosts for this node
            detcost_cache: dict[int, float] = {}

            def cached_detcost(d: int) -> float:
                if d not in detcost_cache:
                    detcost_cache[d] = self._get_detcost(d, nb_list, ndc_list)
                return detcost_cache[d]

            # --- expand: try each unblocked error incident to min_detector ---
            for ei in self.d2e[min_detector]:
                if node_blocked[ei]:
                    continue

                # --- compute next state incrementally ---
                next_active = node_active.copy()
                next_det_counts = node_det_counts.copy()
                next_blocked = node_blocked.copy()
                next_blocked[ei] = True

                next_cost = node.cost + self.config.errors[ei].likelihood_cost
                next_num_dets = num_dets

                for d in self.edets[ei]:
                    was_active = next_active[d]
                    next_active[d] ^= True
                    delta = 1 if next_active[d] else -1
                    next_num_dets += delta
                    for oei in self.d2e[d]:
                        next_det_counts[oei] += delta

                if next_num_dets > max_num_dets:
                    continue

                if cfg.no_revisit_dets:
                    nkey = next_active.tobytes()
                    if nkey in visited.get(next_num_dets, set()):
                        continue

                # --- update heuristic: subtract old contributions, add new ---
                ndc2 = next_det_counts.tolist()
                nb2 = next_blocked.tolist()

                for d in self.edets[ei]:
                    if node_active[d]:        # detector was active: remove old cost
                        next_cost -= cached_detcost(d)
                    else:                     # detector newly active: add new cost
                        next_cost += self._get_detcost(d, nb2, ndc2)

                # update costs for neighbouring detectors still active in both states
                for d in self.eneighbors[ei]:
                    if node_active[d] and next_active[d]:
                        next_cost -= cached_detcost(d)
                        next_cost += self._get_detcost(d, nb2, ndc2)

                if next_cost == INF:
                    continue

                arena.append((ei, min_detector, node.error_chain_idx))
                heapq.heappush(pq, Node(next_cost, -next_num_dets,
                                        node.depth + 1, len(arena) - 1))
                num_pushed += 1

                if num_pushed > cfg.pqlimit:
                    if cfg.verbose:
                        print("pqlimit reached – low confidence")
                    return [], True

        # search exhausted without finding solution
        return [], True

    def _apply_chain(self, chain_idx: int,
                     arena: list[tuple[int, int, int]],
                     active: np.ndarray,
                     det_counts: np.ndarray,
                     blocked: np.ndarray) -> None:
        """Replay the error chain from root to node to reconstruct state."""
        idx = chain_idx
        path = []
        while idx != -1:
            path.append(idx)
            idx = arena[idx][2]
        for idx in reversed(path):
            ei, min_det, _ = arena[idx]
            # block errors up to and including ei at min_det
            for oei in self.d2e[min_det]:
                blocked[oei] = True
                if oei == ei:
                    break
            for d in self.edets[ei]:
                delta = 1 if not active[d] else -1
                active[d] ^= True
                for oei2 in self.d2e[d]:
                    det_counts[oei2] += delta

    def _trace_errors(self, chain_idx: int,
                      arena: list[tuple[int, int, int]]) -> list[int]:
        """Walk the arena chain and collect error indices."""
        result = []
        idx = chain_idx
        while idx != -1:
            ei, _, parent = arena[idx]
            result.append(ei)
            idx = parent
        return result[::-1]

    # -----------------------------------------------------------------------
    # Public API – mirrors TesseractDecoder in C++
    # -----------------------------------------------------------------------

    def decode_to_errors(self, detections: list[int]) -> None:
        """
        Fill self.predicted_errors with the decoded error indices.
        Runs beam-climbing or ensemble reordering as configured.
        """
        cfg = self.config
        best_errors: list[int] = []
        best_cost = INF

        if cfg.beam_climbing:
            num_trials = max(cfg.det_beam + 1, len(cfg.det_orders))
            beam = 0
            order_idx = 0
            for _ in range(num_trials):
                errors, lc = self._decode_single(detections, order_idx, beam)
                cost = self._cost_from_errors(errors)
                if not lc and cost < best_cost:
                    best_errors, best_cost = errors, cost
                beam = (beam + 1) % (cfg.det_beam + 1)
                order_idx = (order_idx + 1) % len(cfg.det_orders)
        else:
            for order_idx in range(len(cfg.det_orders)):
                errors, lc = self._decode_single(detections, order_idx, cfg.det_beam)
                cost = self._cost_from_errors(errors)
                if not lc and cost < best_cost:
                    best_errors, best_cost = errors, cost

        self.predicted_errors = best_errors
        self.low_confidence = (best_cost == INF)

    def decode(self, detections: list[int]) -> list[int]:
        """Decode and return the list of flipped observable indices."""
        self.decode_to_errors(detections)
        return self._get_flipped_observables(self.predicted_errors)

    def _cost_from_errors(self, error_indices: list[int]) -> float:
        return sum(self.config.errors[ei].likelihood_cost for ei in error_indices)

    def _get_flipped_observables(self, error_indices: list[int]) -> list[int]:
        flipped: set[int] = set()
        for ei in error_indices:
            for obs in self.config.errors[ei].observables:
                flipped ^= {obs}
        return sorted(flipped)
