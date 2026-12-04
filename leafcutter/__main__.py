from pathlib import Path
from runpy import run_path

pkg_dir = Path(__file__).resolve().parent


def leafcutter_cluster() -> None:
    """Run the leafcutter-cluster command.

    Returns:
        None
    """
    script_pth = pkg_dir / "clustering" / "leafcutter_cluster_regtools.py"
    run_path(str(script_pth), run_name="__main__")


def leafcutter_lr_junctions() -> None:
    """Run the leafcutter-lr-junctions command.

    Returns:
        None
    """
    script_pth = pkg_dir / "clustering" / "lr_junction_counts.py"
    run_path(str(script_pth), run_name="__main__")


def leafcutter_lr_subisoforms() -> None:
    """Run the leafcutter-lr-subisoforms command.

    Returns:
        None
    """
    script_pth = pkg_dir / "clustering" / "lr_subisoform_counts.py"
    run_path(str(script_pth), run_name="__main__")


def leafcutter_ds() -> None:
    """Run the leafcutter-ds command.

    Returns:
        None
    """
    script_pth = pkg_dir / "differential_splicing" / "leafcutter_ds.py"
    run_path(str(script_pth), run_name="__main__")


def leafcutter_bayes() -> None:
    """Run the leafcutter-bayes command.

    Returns:
        None
    """
    script_pth = pkg_dir / "differential_splicing" / "leafcutter_bayes.py"
    run_path(str(script_pth), run_name="__main__")


def leafcutter_prepare_phenotype() -> None:
    """Run the leafcutter-prepare-phenotype command.

    Returns:
        None
    """
    script_pth = pkg_dir / "prepare_phenotype" / "prepare_phenotype_table.py"
    run_path(str(script_pth), run_name="__main__")


def leafcutter_gtf_to_exons() -> None:
    """Run the leafcutter-gtf-to-exons command.

    Returns:
        None
    """
    script_pth = pkg_dir / "gtf_to_exons.py"
    run_path(str(script_pth), run_name="__main__")
