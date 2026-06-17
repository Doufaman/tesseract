
from pathlib import Path
import math
import heapq
import numpy as np
import stim
import os
from algorithm import compute_error_model, tesseract, visualize_steps
import io
import contextlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from visualization import save_trace

import algorithm

_LAST_STEPS: list[dict] = []


def read_npz_from_testset(filename, testset_dir=None):
    if not filename.endswith(".npz"):
        filename += ".npz"

    if testset_dir is None:
        testset_dir = Path(__file__).resolve().parent.parent / "testset"
    else:
        testset_dir = Path(testset_dir)

    filepath = testset_dir / filename

    if not filepath.exists():
        print(f"[ERROR] file not found: {filepath}")
        return None

    data = np.load(filepath, allow_pickle=True)

    print(f"=== Reading file: {filepath} ===")
    print(f"Keys in the file: {list(data.files)}")
    '''
    for key in data.files:
        arr = data[key]
        print(f"\n--- key: {key} ---")
        print(f"  Type : {type(arr)}")
        #print(f"  shape: {getattr(arr, 'shape', 'N/A')}")
        #print(f"  dtype: {getattr(arr, 'dtype', 'N/A')}")
        print(f"  Content :\n{arr}")
    '''
    
    print(f"\nsyndromes:\n{data['syndromes']}")
    #print(f"\nobs_true:\n{data['obs_true']}")

    '''
    print(f"\ne_true:\n{data['e_true']}")
    np.savetxt(
    "e_true_dump.txt",
    data['e_true'].astype(np.uint8),
    fmt="%d",         
    delimiter=" ",
    )
    print(f"e_true have been written to e_true_dump.txt （shape={data['e_true'].shape}）")
    '''

    return data

def test_tesseract_on_testset(
    H, p, L, syndromes, obs_true, e_true,
    *,
    max_shots: int = 50,
    verbose_first: bool = True,
):
    """
    Run tesseract over a batch of pre-sampled shots and report:
      - decode failures   : tesseract returned None
      - syndrome match    : H · ê == s   (should always be True for any legal output)
      - strict match      : ê == e_true  (rarely True — different valid solutions exist)
      - logical match (★) : L · ê == ℓ_true   ← this is the real success criterion
                            its complement is the Logical Error Rate (LER).

    Parameters
    H, p, L        : from compute_error_model(file_dem)
    syndromes      : (S, num_det)   uint8/bool — from the .npz
    obs_true       : (S, num_log)   uint8/bool — ground-truth logical flips
    e_true         : (S, num_err)   uint8/bool — ground-truth error patterns
    max_shots      : cap the loop at this many shots
    verbose_first  : if True, show full tesseract output for the first shot only
    """
    H = np.asarray(H, dtype=np.uint8)
    L = np.asarray(L, dtype=np.uint8)

    n_total = syndromes.shape[0]
    n = min(max_shots, n_total)
    n_err = H.shape[1]

    decode_fail   = 0   # tesseract returned None
    syndrome_fail = 0   # H @ ê != s   (a real bug if this is non-zero)
    strict_match  = 0   # ê == e_true
    logical_fail  = 0   # L @ ê != L @ e_true   ← LER numerator

    print(f"\n=== Testing tesseract on {n} / {n_total} shots ===\n")

    for i in range(n):
        s_det = syndromes[i].astype(np.uint8)
        l_true = obs_true[i].astype(np.uint8)
        e_t_true = e_true[i].astype(np.uint8)

        # Run tesseract — silence its prints except on the very first shot
        if verbose_first and i == 0:
            e_set = tesseract(H, p, s_det)
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                e_set = tesseract(H, p, s_det)

        # Tesseract failed to find any solution
        if e_set is None:
            decode_fail  += 1
            logical_fail += 1
            print(f"  shot {i:>4}: DECODE FAIL")
            continue

        # frozenset → 0/1 vector
        e_hat = np.zeros(n_err, dtype=np.uint8)
        for j in e_set:
            e_hat[j] = 1

        # Level B — syndrome consistency (must always be True)
        if not np.array_equal((H @ e_hat) % 2, s_det):
            syndrome_fail += 1

        # Level A — strict match with true error
        if np.array_equal(e_hat, e_t_true):
            strict_match += 1

        # Level C — logical-coset match  (the QEC success criterion)
        l_hat = (L @ e_hat) % 2
        if not np.array_equal(l_hat, l_true):
            logical_fail += 1
            print(f"  shot {i:>4}:  ℓ̂ = {l_hat.tolist()},  ℓ_true = {l_true.tolist()}  ← LOGICAL ERROR")

    RPS = logical_fail / n # error per shot
    RPR = (1/2)*(1-((1-2*RPS)**(1/3))) #error per round

    print()
    print(f"=== Tesseract results over {n} shots ===")
    print(f"  decode failures      : {decode_fail   } / {n}")
    print(f"  syndrome mismatches  : {syndrome_fail } / {n}    (must be 0)")
    print(f"  strict e == e_true   : {strict_match  } / {n}    (typically low — different valid solutions)")
    print(f"  logical errors       : {logical_fail  } / {n}")
    print(f"  RPR (round error rate) : {RPR:.4%}")
    return RPR

if __name__ == "__main__":
    #path = get_testdata_path("bb")
    #print(path)

    print(stim.__version__)

    #read_npz_from_testset("r=3,d=3,p=0.001,noise=si1000,c=surface_code_X,q=17,gates=cz.npz")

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

    # ------------------------------------------------------------------
    # Save a separate trace JSON for EVERY shot with a non-empty syndrome.
    # File naming:  trace/<status>_<n_steps>_<serial>.json
    #   - status  : 0 = decode succeeded (logical prediction matched truth)
    #               1 = decode failed    (logical mismatch OR tesseract gave up)
    #   - n_steps : number of tesseract pops recorded in _LAST_STEPS
    #   - serial  : 1, 2, 3, ... within the same (status, n_steps) bucket
    #
    # Must run BEFORE test_tesseract_on_testset because each tesseract call
    # clears _LAST_STEPS.
    # ------------------------------------------------------------------
    syndrome_weights = syndromes.sum(axis=1)
    nonzero_idx = np.where(syndrome_weights > 0)[0]

    if len(nonzero_idx) > 0:
        trace_dir = Path(__file__).resolve().parent.parent / "trace"
        trace_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n--- Saving traces for {len(nonzero_idx)} non-empty shots "
              f"→ {trace_dir} ---")

        H_dense = np.asarray(H, dtype=np.uint8)
        L_dense = np.asarray(L, dtype=np.uint8)
        n_err   = H_dense.shape[1]

        # serial counter is per-(status, n_steps) bucket
        serial_by_bucket: dict[tuple[int, int], int] = {}
        saved   = 0
        n_succ  = 0
        n_fail  = 0
        for k, idx in enumerate(nonzero_idx):
            idx_i  = int(idx)
            s_det  = syndromes[idx_i].astype(np.uint8)
            l_true = obs_true[idx_i].astype(np.uint8)

            with contextlib.redirect_stdout(io.StringIO()):
                e_set = tesseract(H, p, s_det)
            n_steps = len(algorithm._LAST_STEPS)

            # Determine status: 0 = success, 1 = failure
            if e_set is None:
                status = 1   # tesseract gave up
            else:
                e_hat = np.zeros(n_err, dtype=np.uint8)
                for j in e_set:
                    e_hat[j] = 1
                l_hat = (L_dense @ e_hat) % 2
                status = 0 if np.array_equal(l_hat, l_true) else 1

            if status == 0:
                n_succ += 1
            else:
                n_fail += 1

            bucket = (status, n_steps)
            serial = serial_by_bucket.get(bucket, 0) + 1
            serial_by_bucket[bucket] = serial

            filename = f"{status}_{n_steps}_{serial}.json"
            save_trace(algorithm._LAST_STEPS, trace_dir / filename)
            saved += 1

            # progress report every 50 shots so the log isn't silent
            if (k + 1) % 50 == 0 or (k + 1) == len(nonzero_idx):
                print(f"    progress: {k + 1}/{len(nonzero_idx)} shots saved  "
                      f"(success={n_succ}, failure={n_fail})")

        print(f"--- Done: {saved} trace files written to {trace_dir} "
              f"(success={n_succ}, failure={n_fail}) ---")
    else:
        print("\nNo shot has a non-zero syndrome — skipping trace save.")

    # ------------------------------------------------------------------
    # Now run the full batch test (this will overwrite _LAST_STEPS many
    # times, but trace.json is already on disk from above).
    # ------------------------------------------------------------------
    test_tesseract_on_testset(
        H, p, L,
        syndromes, obs_true, e_true,
        max_shots=1000,
        verbose_first=True,
    )