#!/usr/bin/env python
"""
Long read subisoform counts

Collapses transcripts that share an intron chain within a cluster into
subisoforms, and writes the counts in leafcutter format. Clusters come from
leafcutter-cluster, so the junction level and subisoform level analyses are
built on exactly the same clustering.

Steps
  1. Read the clusters from leafcutter-cluster's *_perind_numers.counts.gz
  2. For each transcript, find which of a cluster's junctions it uses
     (its "intron chain" inside that cluster)
  3. Transcripts with the same intron chain in a cluster = one subisoform;
     sum their counts per sample
  4. Write the subisoform counts in leafcutter format, ready for leafcutter-ds

Outputs (all in --output_dir)
  <basename>.subisoform_clusters.txt: one row per subisoform, with its transcripts
  <basename>_subisoform_perind_numers.counts.gz: subisoform counts (input to leafcutter-ds)
  <basename>_subisoform_perind.counts.gz: subisoform count / cluster total, per sample

Example
  python lr_subisoform_counts.py \
      --junction_counts lr_junction/lr_leafcutter_perind_numers.counts.gz \
      --intron_coords results/transcriptome.filtered_intron_coords.txt \
      --counts transcriptome.filtered_counts.txt \
      --basename lr \
      --output_dir results/lr_subisoform

The same steps run inside leafcutter-cluster --longread (see run() below).

Notes
  - If a transcript is missing from the count matrix, it counts as 0 and a
    warning is printed. (This should not happen when the GTF and count matrix
    come from the same filtered set.)
  - Transcripts are matched to clusters on strand as well as position, so an
    antisense transcript with an identical intron is not counted in the
    cluster.
  - Count files are named <basename>_subisoform_perind_numers.counts.gz and
    <basename>_subisoform_perind.counts.gz, so they can't overwrite
    leafcutter-cluster's junction level files when the same prefix is used.
"""

import argparse
import gzip
import os
import sys

import pandas as pd

try:
    from leafcutter.clustering.lr_utils import (
        join_by_group,
        message,
        open_text,
        read_count_matrix,
        whole_numbers_as_int,
    )
except ImportError:  # run as a script without the leafcutter package installed
    from lr_utils import (
        join_by_group,
        message,
        open_text,
        read_count_matrix,
        whole_numbers_as_int,
    )


# =============================================================================
# Step 1: read clusters from leafcutter-cluster
# =============================================================================
# Row names are chr:start:end:clu_N_strand, so the cluster assignment is
# already in the counts file. leafcutter drops single junction clusters by
# default, so everything here is non-constitutive.

def read_clusters(junction_count_file: str) -> pd.DataFrame:
    """Read the clusters from leafcutter-cluster's junction count file.

    Args:
        junction_count_file (str): Path to *_perind_numers.counts.gz.

    Returns:
        pd.DataFrame: One row per clustered junction with chr, start, end,
            clu, cluster_idx and strand.
    """

    with open_text(junction_count_file) as f:
        next(f)  # first line = sample names only
        junction_ids = [line.split(" ", 1)[0] for line in f]

    if len(junction_ids) == 0:
        sys.exit(
            "ERROR: no clusters in "
            + junction_count_file
            + "; try lowering --minclureads or --mincluratio in "
            "leafcutter-cluster"
        )

    # chr:start:end:clu_N_strand to separate columns
    parts = pd.Series(junction_ids).str.split(":", expand=True)
    clusters = pd.DataFrame(
        {
            "chr": parts[0],
            "start": parts[1].astype(int),
            "end": parts[2].astype(int),
            "clu": parts[3],
        }
    )
    clusters["cluster_idx"] = (
        clusters["clu"].str.extract(r"clu_(\d+)", expand=False).astype(int)
    )
    clusters["strand"] = (
        clusters["clu"].str.rsplit("_", n=1).str[1]
    )  # clu_12_+ -> "+"

    # keep clusters with more than one junction
    n_junctions = clusters.groupby("cluster_idx")["cluster_idx"].transform(
        "size"
    )
    clusters = clusters[n_junctions > 1]

    message(
        str(len(clusters))
        + " junctions in "
        + str(clusters["cluster_idx"].nunique())
        + " clusters"
    )
    return clusters


# =============================================================================
# Step 2 + 3: collapse transcripts sharing an intron chain into subisoforms
# =============================================================================

def make_subisoforms(
    clusters: pd.DataFrame, intron_coords: pd.DataFrame, counts: pd.DataFrame
) -> pd.DataFrame:
    """Collapse transcripts sharing an intron chain into subisoforms.

    Args:
        clusters (pd.DataFrame): Clustered junctions from read_clusters.
        intron_coords (pd.DataFrame): Transcript introns (from
            lr_junction_counts.py).
        counts (pd.DataFrame): trans_id + one column per sample (from
            read_count_matrix).

    Returns:
        pd.DataFrame: One row per subisoform with its ID, cluster, intron
            chain, transcripts and summed counts. The sample columns are
            written as <sample>_counts.
    """

    counts = counts.rename(
        columns={c: c + "_counts" for c in counts.columns[1:]}
    )
    count_cols = list(counts.columns[1:])

    # which transcripts contain each junction (matched on chr, start, end and
    # strand, so an antisense transcript with an identical intron is not
    # pulled into the cluster)
    junc_to_iso = (
        intron_coords[
            ["chr", "intron_start", "intron_end", "strand", "trans_id"]
        ]
        .rename(columns={"intron_start": "start", "intron_end": "end"})
        .drop_duplicates()
    )

    by_junction = clusters.merge(
        junc_to_iso, on=["chr", "start", "end", "strand"], how="left"
    ).sort_values(["start", "end"], kind="stable")

    # each transcript's intron chain within each cluster, introns in genomic
    # order
    # e.g. intron_starts = "1200,1800", intron_ends = "1500,2100"
    iso_keys = ["chr", "cluster_idx", "trans_id", "strand"]
    iso_idx = (
        by_junction.groupby(iso_keys, sort=True, dropna=False)
        .ngroup()
        .to_numpy()
    )
    by_isoform = (
        by_junction[iso_keys]
        .assign(iso_idx=iso_idx)
        .drop_duplicates("iso_idx")
        .sort_values("iso_idx")
    )
    by_isoform["intron_starts"] = join_by_group(
        iso_idx, by_junction["start"].to_numpy(), len(by_isoform)
    )
    by_isoform["intron_ends"] = join_by_group(
        iso_idx, by_junction["end"].to_numpy(), len(by_isoform)
    )
    by_isoform = by_isoform.drop(columns="iso_idx")

    # warn about transcripts that have no counts (they count as 0)
    missing = set(by_isoform["trans_id"].dropna()) - set(counts["trans_id"])
    if missing:
        message(
            "WARNING: "
            + str(len(missing))
            + " transcripts are not in the count matrix, "
            "e.g. " + ", ".join(sorted(missing)[:3])
        )

    # attach transcript counts, then sum per sample per subisoform
    by_isoform = by_isoform.merge(counts, on="trans_id", how="left")

    grouped = by_isoform.groupby(
        ["chr", "cluster_idx", "strand", "intron_starts", "intron_ends"],
        sort=True,
        dropna=False,
    )
    subisoform = grouped[count_cols].sum()
    subisoform.insert(
        0,
        "isoforms",
        join_by_group(
            grouped.ngroup().to_numpy(),
            by_isoform["trans_id"].to_numpy(),
            len(subisoform),
        ),
    )
    subisoform = subisoform.reset_index()

    # subisoform ID: chr:intron_starts:intron_ends:clu_N_strand
    subisoform.insert(
        0,
        "subisoform_id",
        subisoform["chr"]
        + ":"
        + subisoform["intron_starts"]
        + ":"
        + subisoform["intron_ends"]
        + ":clu_"
        + subisoform["cluster_idx"].astype(str)
        + "_"
        + subisoform["strand"].fillna("NA"),
    )

    # sort sample columns so both arms carry the same column order
    other_cols = [c for c in subisoform.columns if c not in count_cols]
    subisoform = subisoform[other_cols + sorted(count_cols)]

    message(
        str(len(subisoform))
        + " subisoforms in "
        + str(subisoform["cluster_idx"].nunique())
        + " clusters"
    )
    return subisoform


# =============================================================================
# Step 4: write counts in leafcutter format
# =============================================================================
# Space delimited, matching what leafcutter-cluster writes so leafcutter-ds
# reads them the same way. The numerators file carries no index label in its
# header; the ratios file labels the first column chrom. That asymmetry is
# leafcutter's.

def write_leafcutter_counts(
    subisoform: pd.DataFrame, output_dir: str, basename: str
) -> None:
    """Write the subisoform counts and ratios in leafcutter format.

    Args:
        subisoform (pd.DataFrame): Subisoforms from make_subisoforms.
        output_dir (str): Output directory.
        basename (str): Prefix of the output file names.

    Returns:
        None
    """

    count_cols = [c for c in subisoform.columns if c.endswith("_counts")]
    sample_names = [c[: -len("_counts")] for c in count_cols]
    counts = whole_numbers_as_int(subisoform[count_cols].copy())

    # numerators: header = sample names only, then "id count count ..."
    numers = counts.copy()
    numers.columns = sample_names
    numers.index = subisoform["subisoform_id"]
    with gzip.open(
        os.path.join(
            output_dir, basename + "_subisoform_perind_numers.counts.gz"
        ),
        "wt",
    ) as f:
        f.write(" ".join(sample_names) + "\n")
        numers.to_csv(f, sep=" ", header=False, na_rep="NA")

    # ratios: "count/cluster total" for each sample
    cluster_keys = [
        subisoform["chr"],
        subisoform["cluster_idx"],
        subisoform["strand"],
    ]
    totals = counts.groupby(cluster_keys, dropna=False).transform("sum")
    ratios = counts.astype(str) + "/" + totals.astype(str)
    ratios.columns = sample_names
    ratios.insert(0, "chrom", subisoform["subisoform_id"])
    with gzip.open(
        os.path.join(output_dir, basename + "_subisoform_perind.counts.gz"),
        "wt",
    ) as f:
        ratios.to_csv(f, sep=" ", index=False)


# =============================================================================
# Main
# =============================================================================

def run(
    junction_count_file: str,
    intron_coords: pd.DataFrame,
    counts: pd.DataFrame,
    basename: str,
    output_dir: str,
) -> pd.DataFrame:
    """Run steps 1-4.

    intron_coords and counts are tables, so leafcutter-cluster --longread can
    pass on the ones it already holds.

    Args:
        junction_count_file (str): Path to leafcutter-cluster's
            *_perind_numers.counts.gz.
        intron_coords (pd.DataFrame): Transcript introns (from
            lr_junction_counts.py).
        counts (pd.DataFrame): Transcript counts (from read_count_matrix).
        basename (str): Prefix of the output file names.
        output_dir (str): Output directory.

    Returns:
        pd.DataFrame: The subisoform table, as written to
            <basename>.subisoform_clusters.txt.
    """

    os.makedirs(output_dir, exist_ok=True)

    # ---- step 1: clusters ----
    clusters = read_clusters(junction_count_file)

    # ---- step 2 + 3: subisoforms ----
    subisoform = make_subisoforms(clusters, intron_coords, counts)

    out = whole_numbers_as_int(subisoform.copy())
    out.to_csv(
        os.path.join(output_dir, basename + ".subisoform_clusters.txt"),
        sep="\t",
        index=False,
        na_rep="NA",
    )

    # ---- step 4: leafcutter format ----
    write_leafcutter_counts(subisoform, output_dir, basename)

    message("Done!")
    return subisoform


def main() -> None:
    """Parse the command line arguments and run steps 1-4.

    Returns: None
    """

    parser = argparse.ArgumentParser(
        description="Long read subisoform counts for leafcutter-ds"
    )

    parser.add_argument(
        "--junction_counts",
        required=True,
        help="leafcutter-cluster *_perind_numers.counts.gz",
    )

    parser.add_argument(
        "--intron_coords",
        required=True,
        help="Intron coords table from lr_junction_counts.py",
    )

    parser.add_argument(
        "--counts", required=True, help="Path to transcript count matrix"
    )

    parser.add_argument("--basename", required=True, help="Output base name")

    parser.add_argument(
        "--output_dir", required=True, help="Output directory for results"
    )

    parser.add_argument(
        "--counts_suffix",
        default="_counts",
        help="Suffix of the sample count columns in the count matrix "
        "[default: %(default)s]",
    )
    
    args = parser.parse_args()

    for label, path in [
        ("Junction count file", args.junction_counts),
        ("Intron coords file", args.intron_coords),
        ("Count file", args.counts),
    ]:
        if not os.path.isfile(path):
            sys.exit(label + " not found: " + path)

    intron_coords = pd.read_csv(
        args.intron_coords,
        sep="\t",
        dtype={"chr": str, "trans_id": str, "gene_id": str},
    )
    counts = read_count_matrix(args.counts, args.counts_suffix)

    run(
        args.junction_counts,
        intron_coords,
        counts,
        args.basename,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
