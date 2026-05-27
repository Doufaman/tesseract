"""Generate test sets for the algorithm.

Driver script that
  1. Builds a TestCase from a .stim circuit (via gen_testcase.generate_testcase)
  2. Prints summary stats and the parity check matrix H
  3. Saves the test case to testset/<name>.npz + testset/<name>.dem
     so that downstream decoder tests can just TestCase.load(...) it.
"""

from gen_testcase import (
    generate_testcase,
    save_testcase, # useless
    print_parity_matrix, #useless
)



if __name__ == "__main__":
    # ------------------------------------------------------------------
    # 1. generate one test case from a chosen .stim file
    # ------------------------------------------------------------------
    tc = generate_testcase(
        "surface",
        "r=3,d=3,p=0.001,noise=si1000,c=surface_code_X,q=17,gates=cz.stim",
        shots=1000,
        seed=42,
        decompose_errors=False,   # Tesseract handles hyperedges directly
    )

    # ------------------------------------------------------------------
    # 2. summary stats
    # ------------------------------------------------------------------
    per_shot      = tc.syndromes.sum(axis=1)
    nonzero_synd  = int((per_shot > 0).sum())
    mean_weight   = float(per_shot.mean())
    flip_rate     = tc.obs_true.mean(axis=0).tolist()

    print(f"# detectors        : {tc.num_detectors}")
    print(f"# observables      : {tc.num_observables}")
    print(f"# error mechanisms : {tc.num_errors}")
    print(f"# shots            : {tc.num_shots}")
    print(f"non-zero syndromes : {nonzero_synd} / {tc.num_shots}")
    print(f"mean syndrome wt   : {mean_weight:.2f}")
    print(f"logical flip rate  : {flip_rate}")

    #print(tc.syndromes)
    #print(tc.obs_true)

    # ------------------------------------------------------------------
    # 3. parity check matrix H (full grid if small, slice + summary if large)
    # ------------------------------------------------------------------
    print()
    print_parity_matrix(tc.H)

    # ------------------------------------------------------------------
    # 4. persist to disk for later decoder tests
    # ------------------------------------------------------------------
    out_path = save_testcase(tc)        # -> <project_root>/testset/<name>.npz
    print(f"\nSaved:")
    print(f"  {out_path}")
    print(f"  {out_path.with_suffix('.dem')}")