import importlib.metadata

DEFAULT_PERT_COL = "target_gene"
DEFAULT_CTRL = "non-targeting"
DEFAULT_COUNTS_COL = "n_cells"
DEFAULT_CELLTYPE_COL = "celltype"
DEFAULT_NTC_NAME = "non-targeting"

DEFAULT_OUTDIR = "./cell-eval-outdir"


def package_version() -> str:
    """Return the installed version, or "unknown" when there is no metadata.

    Every parser reads this while it is being built, so an unguarded lookup
    takes down the whole CLI (not just --version) in a source checkout that
    was never installed.
    """
    try:
        return importlib.metadata.version("cell-eval")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"
