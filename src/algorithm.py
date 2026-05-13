'''
3 algorithms from paper Tesseract A Search Based Decoder for Quantum Error Correction
'''

from pathlib import Path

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

if __name__ == "__main__":
    path = get_testdata_path("bb")
    print(path)
