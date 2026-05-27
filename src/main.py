
from pathlib import Path
import math
import heapq
import numpy as np
import stim
import os
from algorithm import compute_error_model, tesseract, visualize_steps
import io
import contextlib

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
    ----------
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

    LER = logical_fail / n

    print()
    print(f"=== Tesseract results over {n} shots ===")
    print(f"  decode failures      : {decode_fail   } / {n}")
    print(f"  syndrome mismatches  : {syndrome_fail } / {n}    (must be 0)")
    print(f"  strict e == e_true   : {strict_match  } / {n}    (typically low — different valid solutions)")
    print(f"  logical errors       : {logical_fail  } / {n}")
    print(f"  LER (logical error rate) : {LER:.4%}")
    return LER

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

    test_tesseract_on_testset(
        H, p, L,
        syndromes, obs_true, e_true,
        max_shots=1000,        
        verbose_first=True,  
    )