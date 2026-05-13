"""
Compare Python implementation vs C++ tesseract-decoder.
Run from C:\myfiles\stuttgart\RP\code\
"""

import sys
import numpy as np
import stim

sys.path.insert(0, r"C:\myfiles\stuttgart\RP\code")
from tesseract import Error, TesseractConfig, TesseractDecoder


def dem_to_errors(dem: stim.DetectorErrorModel) -> list[Error]:
    """Convert a stim DEM to our Error list (flattened, zero-prob removed)."""
    errors = []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        if p == 0:
            continue
        cost = np.log((1 - p) / p)
        dets, obs = [], []
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets.append(t.val)
            elif t.is_logical_observable_id():
                obs.append(t.val)
        errors.append(Error(cost, dets, obs))
    return errors


def run_python(dem: stim.DetectorErrorModel,
               shots: list[list[int]],
               det_beam: int = 20,
               pqlimit: int = 100_000) -> list[list[int]]:
    errors = dem_to_errors(dem)
    cfg = TesseractConfig(errors=errors, det_beam=det_beam, pqlimit=pqlimit)
    decoder = TesseractDecoder(cfg)
    return [decoder.decode(shot) for shot in shots]


def run_cpp(dem: stim.DetectorErrorModel,
            shots: list[list[int]]) -> list[list[int]]:
    from tesseract_decoder import tesseract as tess
    cfg = tess.TesseractConfig(dem=dem, det_beam=20, pqlimit=100_000)
    decoder = cfg.compile_decoder()
    results = []
    for shot in shots:
        syndrome = np.zeros(dem.num_detectors, dtype=bool)
        for d in shot:
            syndrome[d] = True
        results.append(list(np.where(decoder.decode(syndrome))[0]))
    return results


def main():
    # --- small hand-crafted DEM for unit test ---
    dem_str = """
        error(0.1) D0 D1 L0
        error(0.2) D1 D2 L1
        error(0.05) D0 D2
        detector(0, 0, 0) D0
        detector(1, 0, 0) D1
        detector(2, 0, 0) D2
    """
    dem = stim.DetectorErrorModel(dem_str)

    test_shots = [
        [0, 1],   # D0, D1 fired
        [1, 2],   # D1, D2 fired
        [0, 2],   # D0, D2 fired
        [],       # nothing fired
        [0],      # single detector (odd parity — may be low-confidence)
    ]

    print("=== Small DEM test ===")
    py_results = run_python(dem, test_shots)
    for shot, obs in zip(test_shots, py_results):
        print(f"  detections={shot}  →  flipped_obs={obs}")

    # --- surface code from stim ---
    print("\n=== Surface code d=3, p=0.01 ===")
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.01,
    )
    dem_sc = circuit.detector_error_model(decompose_errors=False)
    sampler = dem_sc.compile_sampler()
    raw = sampler.sample(shots=200)
    sc_shots = [list(np.where(row)[0]) for row in raw]

    py_res = run_python(dem_sc, sc_shots, det_beam=20, pqlimit=50_000)

    # try C++ comparison if tesseract_decoder is installed
    try:
        cpp_res = run_cpp(dem_sc, sc_shots)
        matches = sum(p == c for p, c in zip(py_res, cpp_res))
        print(f"  Python vs C++: {matches}/200 shots agree")
    except ImportError:
        print("  (tesseract_decoder not installed – skipping C++ comparison)")
        lc_count = sum(1 for r in py_res if r == [])
        print(f"  Python decoded 200 shots, low-confidence: {lc_count}")


if __name__ == "__main__":
    main()
