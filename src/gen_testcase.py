"""
Generate decoder test cases from .stim files.

A "test case" is one (syndromes, obs_true) batch derived from a single .stim
circuit, plus the full decoding problem definition:

    - dem        : the stim DetectorErrorModel
    - H          : parity check matrix, scipy.sparse (num_detectors, num_errors)
    - L          : logical observable matrix, scipy.sparse (num_observables, num_errors)
    - p_vec      : per-error prior probability, numpy float (num_errors,)
    - syndromes  : sampled syndromes, numpy bool (shots, num_detectors)
    - obs_true   : sampled logical flips, numpy bool (shots, num_observables)

This is everything a downstream decoder needs.

Saved layout (in <project_root>/testset/):
    <name>.npz    — compressed numpy archive holding all arrays
    <name>.dem    — the original DEM in stim's text format (human-readable)

Usage as a library:
    from gen_testcase import generate_testcase, save_testcase, TestCase

    tc = generate_testcase("surface",
                           "r=3,d=3,p=0.001,noise=si1000,c=surface_code_X,q=17,gates=cz.stim",
                           shots=10_000, seed=42)
    print_parity_matrix(tc.H)
    save_testcase(tc)            # → testset/<name>.npz + .dem
    tc2 = TestCase.load("testset/<name>.npz")

Usage as a CLI (from project root):
    python src/gen_testcase.py --list
    python src/gen_testcase.py --file <name> --shots 10000 --save
    python src/gen_testcase.py --type bb --shots 1000 --save --print-h
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import stim

sys.path.insert(0, str(Path(__file__).resolve().parent))
#from algorithm import SUBDIR_MAP, get_testdata_path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TESTSET_DIR = PROJECT_ROOT / "testset"

'''Load google testdata'''
#region: testdata loading

TESTDATA_DIR = Path(__file__).resolve().parent.parent / "testdata"

SUBDIR_MAP = {
    "bb":         "bivariatebicyclecodes",
    "bb_nlr5":    "bivariatebicyclecodes_nlr5wb",
    "bb_nlr10":   "bivariatebicyclecodes_nlr10wb",
    "color":      "colorcodes",
    "surface_cx": "surface_code_trans_cx_circuits",
    "surface":    "surfacecodes",
}

# return the path of the specified folder and file, or the folder if filename is None
def get_testdata_path(file_type: str, filename: str | None = None) -> Path:
    if file_type not in SUBDIR_MAP:
        raise ValueError(
            f"Unknown file type: {file_type!r}，Available types: {list(SUBDIR_MAP)}"
        )

    subdir = TESTDATA_DIR / SUBDIR_MAP[file_type]
    if not subdir.is_dir():
        raise FileNotFoundError(f"Subdirectory does not exist: {subdir}")

    return subdir / filename if filename else subdir

def read_testdata(file_type: str, filename: str) -> str:
    """Read the specified file from the testdata subdirectory."""
    path = get_testdata_path(file_type, filename)
    if not path.is_file():
        raise FileNotFoundError(f"File does not exist: {path}")
    return path.read_text(encoding="utf-8")

#endregion


# ---------------------------------------------------------------------------
# TestCase
# ---------------------------------------------------------------------------

@dataclass
class TestCase:
    """All inputs and ground truth for one .stim file's decoding problem."""
    name: str
    dem: stim.DetectorErrorModel
    syndromes: np.ndarray          # (shots, num_detectors)        bool
    obs_true:  np.ndarray          # (shots, num_observables)      bool
    e_true:    np.ndarray          # (shots, num_errors)           bool
    H:         sp.csr_matrix       # (num_detectors, num_errors)   uint8
    L:         sp.csr_matrix       # (num_observables, num_errors) uint8
    p_vec:     np.ndarray          # (num_errors,)                 float64

    @property
    def num_shots(self) -> int:       return int(self.syndromes.shape[0])
    @property
    def num_detectors(self) -> int:   return int(self.H.shape[0])
    @property
    def num_observables(self) -> int: return int(self.L.shape[0])
    @property
    def num_errors(self) -> int:      return int(self.H.shape[1])

    # ----- persistence ------------------------------------------------------

    def save(self, output_dir: Path | str | None = None) -> Path:
        """Write this test case to disk. Returns the .npz path."""
        output_dir = Path(output_dir) if output_dir else DEFAULT_TESTSET_DIR
        output_dir.mkdir(parents=True, exist_ok=True)

        npz_path = output_dir / f"{self.name}.npz"
        dem_path = output_dir / f"{self.name}.dem"

        # DEM as plain text (canonical stim format, also human-readable)
        dem_path.write_text(str(self.dem), encoding="utf-8")

        # Everything numeric in one compressed npz
        np.savez_compressed(
            npz_path,
            name=np.array(self.name),
            #syndromes=self.syndromes.,
            #obs_true=self.obs_true,
            syndromes=self.syndromes.astype(np.uint8),                 # bool → 0/1
            obs_true=self.obs_true.astype(np.uint8),                   # bool → 0/1
            e_true=self.e_true.astype(np.uint8), 
            p_vec=self.p_vec,
            # H as CSR triple
            H_data=self.H.data, H_indices=self.H.indices, H_indptr=self.H.indptr,
            H_shape=np.array(self.H.shape, dtype=np.int64),
            # L as CSR triple
            L_data=self.L.data, L_indices=self.L.indices, L_indptr=self.L.indptr,
            L_shape=np.array(self.L.shape, dtype=np.int64),
        )
        return npz_path

    @classmethod
    def load(cls, npz_path: Path | str) -> "TestCase":
        """Load a test case previously written by .save()."""
        npz_path = Path(npz_path)
        data = np.load(npz_path, allow_pickle=False)

        dem_path = npz_path.with_suffix(".dem")
        dem = (stim.DetectorErrorModel(dem_path.read_text(encoding="utf-8"))
               if dem_path.exists() else stim.DetectorErrorModel())

        H = sp.csr_matrix(
            (data["H_data"], data["H_indices"], data["H_indptr"]),
            shape=tuple(int(x) for x in data["H_shape"]),
        )
        Lm = sp.csr_matrix(
            (data["L_data"], data["L_indices"], data["L_indptr"]),
            shape=tuple(int(x) for x in data["L_shape"]),
        )
        return cls(
            name=str(data["name"]),
            dem=dem,
            syndromes=data["syndromes"],
            obs_true=data["obs_true"],
            e_true=data["e_true"],
            H=H, L=Lm,
            p_vec=data["p_vec"],
        )


# ---------------------------------------------------------------------------
# DEM → (H, L, p_vec)
# ---------------------------------------------------------------------------

def compute_parity_matrices(
    dem: stim.DetectorErrorModel,
) -> tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray]:
    """
    Extract sparse parity-check matrix H, logical matrix L, and prior
    probability vector p from a DEM.

    H[d, j] = 1  ⇔  error mechanism j flips detector d
    L[l, j] = 1  ⇔  error mechanism j flips logical observable l
    p[j]         =  prior probability of error mechanism j

    Decomposed errors (separated by '^' in the DEM) are folded: detector and
    observable bits across all components of one error mechanism are XORed,
    so 'D0 L0 ^ D7 L0' contributes (D0, D7) and no L0 (cancellation).
    """
    n_det = dem.num_detectors
    n_obs = dem.num_observables

    H_rows: list[int] = []
    H_cols: list[int] = []
    L_rows: list[int] = []
    L_cols: list[int] = []
    p_list: list[float] = []

    j = 0
    for instr in dem.flattened():
        if instr.type != "error":
            continue
        p_list.append(float(instr.args_copy()[0]))

        det_xor: dict[int, int] = {}
        obs_xor: dict[int, int] = {}
        for t in instr.targets_copy():
            if t.is_relative_detector_id():
                det_xor[t.val] = det_xor.get(t.val, 0) ^ 1
            elif t.is_logical_observable_id():
                obs_xor[t.val] = obs_xor.get(t.val, 0) ^ 1
            # separator targets (^) are no-ops here — XOR handles components

        for d, v in det_xor.items():
            if v:
                H_rows.append(d); H_cols.append(j)
        for ell, v in obs_xor.items():
            if v:
                L_rows.append(ell); L_cols.append(j)
        j += 1

    n_err = j
    H = sp.csr_matrix(
        (np.ones(len(H_rows), dtype=np.uint8), (H_rows, H_cols)),
        shape=(n_det, n_err),
    )
    L = sp.csr_matrix(
        (np.ones(len(L_rows), dtype=np.uint8), (L_rows, L_cols)),
        shape=(n_obs, n_err),
    )
    return H, L, np.asarray(p_list, dtype=np.float64)


def print_parity_matrix(
    H: sp.csr_matrix,
    *,
    max_rows: int = 30,
    max_cols: int = 60,
) -> None:
    """Pretty-print H. Full grid if small enough, else summary + top-left slice."""
    n_det, n_err = H.shape
    nnz = int(H.nnz)
    density = nnz / (n_det * n_err) if n_det * n_err else 0.0

    print(f"Parity check matrix H  shape=({n_det}, {n_err})")
    print(f"Number of non-zeros  : {nnz}")
    print(f"  density            : {density:.4%}")
    print(f"  avg dets per error : {nnz / n_err:.2f}" if n_err else "")#On average, how many detectors does each error activate
    print(f"  avg errs per det   : {nnz / n_det:.2f}" if n_det else "")#On average, how many errors affect each detector

    show_rows = min(n_det, max_rows)
    show_cols = min(n_err, max_cols)
    truncated = (show_rows < n_det) or (show_cols < n_err)

    label = "Full matrix:" if not truncated else f"Top-left {show_rows}×{show_cols} slice:"
    print(f"  {label}")

    sub = H[:show_rows, :show_cols].toarray()
    # column header (every 10th col labelled)
    header = "       " + "".join(
        (str((c // 10) % 10) if c % 10 == 0 else " ") for c in range(show_cols)
    )
    print(header)
    for d in range(show_rows):
        row_str = "".join("1" if x else "0" for x in sub[d])
        print(f"  D{d:>3}: {row_str}")
    if truncated:
        print(f"  ... ({n_det - show_rows} more rows, {n_err - show_cols} more cols)")


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate_testcase(
    file_type: str,
    filename: str,
    *,
    shots: int = 1000,
    seed: int | None = None,
    decompose_errors: bool = True,
) -> TestCase:
    """Load a .stim circuit, sample shots, and build the full TestCase."""
    stim_path = get_testdata_path(file_type, filename)
    circuit = stim.Circuit.from_file(stim_path)
    dem = circuit.detector_error_model(
        decompose_errors=decompose_errors,
        approximate_disjoint_errors=True,
    )

    dem_sampler = dem.compile_sampler(seed=seed)
    syndromes, obs_true, e_true = dem_sampler.sample(shots=shots,return_errors=True)

    H, L, p_vec = compute_parity_matrices(dem)

    return TestCase(
        name=stim_path.stem,
        dem=dem,
        syndromes=syndromes,
        obs_true=obs_true,
        e_true=e_true,             # ★ 新加
        H=H, L=L, p_vec=p_vec,
    )


def save_testcase(
    tc: TestCase,
    output_dir: Path | str | None = None,
) -> Path:
    """Free function wrapping TestCase.save() for ergonomics."""
    return tc.save(output_dir)


def list_files(file_type: str) -> list[Path]:
    """All .stim files under the given code-family subdir."""
    return sorted(get_testdata_path(file_type).glob("*.stim"))


# ---------------------------------------------------------------------------
# Reading back saved test cases
# ---------------------------------------------------------------------------

def list_testset(folder: Path | str | None = None) -> list[Path]:
    """All .npz test-case files in `folder` (default: <project_root>/testset/)."""
    folder = Path(folder) if folder else DEFAULT_TESTSET_DIR
    if not folder.is_dir():
        return []
    return sorted(folder.glob("*.npz"))


def print_testset(
    folder: Path | str | None = None,
    *,
    print_h: bool = False,
    show_samples: int = 3,
) -> None:
    """
    Load every .npz test case in `folder` and pretty-print it.

    Parameters
    ----------
    folder
        Directory to scan. Defaults to <project_root>/testset/.
    print_h
        If True, also print the parity-check matrix for each test case.
        Off by default — for large codes the matrix floods the terminal.
    show_samples
        How many sample shots to dump per test case
        (which detectors triggered + the true logical observable).
    """
    folder = Path(folder) if folder else DEFAULT_TESTSET_DIR
    files = list_testset(folder)

    if not files:
        print(f"No .npz files found in {folder}")
        return

    print(f"Found {len(files)} test case(s) in {folder}\n")

    for i, npz_path in enumerate(files, start=1):
        print("=" * 64)
        print(f"[{i}/{len(files)}] {npz_path.name}")
        print("=" * 64)

        tc = TestCase.load(npz_path)
        _print_summary(tc)

        if show_samples and tc.num_shots:
            n = min(show_samples, tc.num_shots)
            print(f"\nFirst {n} shot(s):")
            for s in range(n):
                synd_idx = np.flatnonzero(tc.syndromes[s]).tolist()
                obs_val  = tc.obs_true[s].astype(int).tolist()
                print(f"  shot {s:>3}: triggered dets = {synd_idx}, "
                      f"observable = {obs_val}")

        if print_h:
            print()
            print_parity_matrix(tc.H)

        print()


def _print_summary(tc: TestCase) -> None:
    print(f"Test case            : {tc.name}")
    print(f"  detectors          : {tc.num_detectors}")
    print(f"  observables        : {tc.num_observables}")
    print(f"  error mechanisms   : {tc.num_errors}")
    print(f"  shots              : {tc.num_shots}")
    if tc.num_shots:
        per_shot = tc.syndromes.sum(axis=1)
        print(f"  non-zero syndromes : {int((per_shot > 0).sum())} / {tc.num_shots}")
        print(f"  mean syndrome wt   : {per_shot.mean():.2f}")
        print(f"  logical flip rate  : {tc.obs_true.mean(axis=0).tolist()}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate (syndrome, observable) test cases from .stim files"
    )
    parser.add_argument("--type", default="surface", choices=list(SUBDIR_MAP),
                        help="Code family (default: surface)")
    parser.add_argument("--file", default=None,
                        help=".stim filename; default = first file in subdir")
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--list", action="store_true",
                        help="List available files for --type and exit")
    parser.add_argument("--no-decompose", action="store_true",
                        help="Disable DEM error decomposition")
    parser.add_argument("--save", action="store_true",
                        help=f"Save outputs to {DEFAULT_TESTSET_DIR}")
    parser.add_argument("--output-dir", default=None,
                        help=f"Override save location (default: {DEFAULT_TESTSET_DIR})")
    parser.add_argument("--no-print-h", action="store_true",
                        help="Skip printing the parity check matrix")
    args = parser.parse_args()

    if args.list:
        for p in list_files(args.type):
            print(p.name)
        return

    if args.file is None:
        files = list_files(args.type)
        if not files:
            raise SystemExit(f"No .stim files under '{args.type}'")
        args.file = files[0].name
        print(f"(--file not given, defaulting to {args.file})")

    tc = generate_testcase(
        args.type, args.file,
        shots=args.shots,
        seed=args.seed,
        decompose_errors=not args.no_decompose,
    )

    _print_summary(tc)
    print()
    if not args.no_print_h:
        print_parity_matrix(tc.H)

    if args.save:
        out_path = save_testcase(tc, args.output_dir)
        print(f"\nSaved : {out_path}")
        print(f"        {out_path.with_suffix('.dem')}")


if __name__ == "__main__":
    main()
