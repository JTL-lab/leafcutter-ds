#!/usr/bin/env python
"""
Long read subisoform counts  (Python port of lr_subisoform_counts.R)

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
  <basename>.subisoform_clusters.txt   one row per subisoform, with its transcripts
  <basename>_subisoform_perind_numers.counts.gz   subisoform counts (input to leafcutter-ds)
  <basename>_subisoform_perind.counts.gz          subisoform count / cluster total, per sample

Example
  python lr_subisoform_counts.py \
      --junction_counts lr_junction/lr_leafcutter_perind_numers.counts.gz \
      --intron_coords results/transcriptome.filtered_intron_coords.txt \
      --counts transcriptome.filtered_counts.txt \
      --basename lr \
      --output_dir results/lr_subisoform

Differences from the R version
  - The order of transcript IDs inside the "isoforms" column can differ from R,
    because R sorts IDs using the system locale. The contents are the same.
  - If a transcript is missing from the count matrix, R gives its subisoform NA
    counts; here it counts as 0 and a warning is printed. (This should not
    happen when the GTF and count matrix come from the same filtered set.)
  - Transcripts are matched to clusters on strand as well as position, so an
    antisense transcript with an identical intron is not counted in the cluster.
  - Count files are named <basename>_subisoform_perind_numers.counts.gz and
    <basename>_subisoform_perind.counts.gz, so they can't overwrite
    leafcutter-cluster's junction level files when the same prefix is used.
"""

import argparse
import gzip
import os
import sys

import pandas as pd


# =============================================================================
# Small helpers
# =============================================================================

def message(text):
    """Print a progress message to stderr (like message() in R)."""
    sys.stderr.write(text + "\n")


def open_text(path):
    """Open a plain or gzipped text file for reading."""
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path)


def guess_separator(path):
    """Tab if the header line has tabs, otherwise any whitespace (fread guesses this in R)."""
    with open_text(path) as f:
        first_line = f.readline()
    return "\t" if "\t" in first_line else r"\s+"


def whole_numbers_as_int(df):
    """
    Turn float columns that only hold whole numbers into integer columns, so
    they are written as 5 rather than 5.0 (R writes them as 5).
    """
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            values = df[col].dropna()
            if (values == values.round()).all():
                df[col] = df[col].astype("Int64")  # "Int64" allows missing values
    return df


def join_unique(values):
    """Unique values, in the order they appear, joined with commas (like paste0(unique(x), collapse = ","))."""
    return ",".join(str(v) for v in pd.unique(values))


# =============================================================================
# Step 1: read clusters from leafcutter-cluster
# =============================================================================
# Row names are chr:start:end:clu_N_strand, so the cluster assignment is already
# in the counts file. leafcutter drops single junction clusters by default, so
# everything here is non-constitutive; the "more than one junction" filter is a
# safety net. Only the row names are needed, not the counts.

def read_clusters(junction_count_file):

    with open_text(junction_count_file) as f:
        next(f)  # first line = sample names only
        junction_ids = [line.split(" ", 1)[0] for line in f]

    # chr:start:end:clu_N_strand -> separate columns
    parts = pd.Series(junction_ids).str.split(":", expand=True)
    clusters = pd.DataFrame({
        "chr":   parts[0],
        "start": parts[1].astype(int),
        "end":   parts[2].astype(int),
        "clu":   parts[3],
    })
    clusters["cluster_idx"] = clusters["clu"].str.extract(r"clu_(\d+)", expand=False).astype(int)
    clusters["strand"]      = clusters["clu"].str.rsplit("_", n=1).str[1]  # clu_12_+ -> "+"

    # keep clusters with more than one junction
    n_junctions = clusters.groupby("cluster_idx")["cluster_idx"].transform("size")
    clusters = clusters[n_junctions > 1]

    message(str(len(clusters)) + " junctions in " + str(clusters["cluster_idx"].nunique()) + " clusters")
    return clusters


# =============================================================================
# Step 2 + 3: collapse transcripts sharing an intron chain into subisoforms
# =============================================================================

def read_count_matrix(count_file):
    """
    Read the transcript count matrix.
      column 1               = transcript ID (must match the GTF / intron coords)
      columns ending _counts = one per sample, e.g. HepG2_rep1_counts
    Everything else (including _cpm columns) is ignored. Column names keep the
    "_counts" suffix here, as in the R version.
    """
    sep = guess_separator(count_file)
    header = pd.read_csv(count_file, sep=sep, nrows=0).columns
    id_col = header[0]
    count_cols = [c for c in header if c.endswith("_counts")]

    counts = pd.read_csv(count_file, sep=sep, usecols=[id_col] + count_cols, dtype={id_col: str})
    counts = counts[[id_col] + count_cols].rename(columns={id_col: "trans_id"})
    return counts


def make_subisoforms(clusters, intron_coords, counts):

    count_cols = [c for c in counts.columns if c.endswith("_counts")]

    # which transcripts contain each junction (matched on chr, start, end and strand,
    # so an antisense transcript with an identical intron is not pulled into the cluster)
    junc_to_iso = (intron_coords[["chr", "intron_start", "intron_end", "strand", "trans_id"]]
                   .rename(columns={"intron_start": "start", "intron_end": "end"})
                   .drop_duplicates())

    by_isoform = clusters.merge(junc_to_iso, on=["chr", "start", "end", "strand"], how="left")

    # each transcript's intron chain within each cluster, introns in genomic order
    # e.g. intron_starts = "1200,1800", intron_ends = "1500,2100"
    by_isoform = (by_isoform
                  .sort_values(["start", "end"], kind="stable")
                  .groupby(["chr", "cluster_idx", "trans_id", "strand"], sort=True, dropna=False)
                  .agg(intron_starts=("start", join_unique),
                       intron_ends=("end", join_unique))
                  .reset_index())

    # warn about transcripts that have no counts (their counts become NA)
    missing = set(by_isoform["trans_id"].dropna()) - set(counts["trans_id"])
    if missing:
        message("WARNING: " + str(len(missing)) + " transcripts are not in the count matrix, "
                "e.g. " + ", ".join(sorted(missing)[:3]))

    # attach transcript counts, then sum per sample per subisoform
    by_isoform = by_isoform.merge(counts, on="trans_id", how="left")

    grouped = by_isoform.groupby(["chr", "cluster_idx", "strand", "intron_starts", "intron_ends"],
                                 sort=True, dropna=False)
    subisoform = grouped[count_cols].sum()
    subisoform.insert(0, "isoforms", grouped["trans_id"].agg(join_unique))
    subisoform = subisoform.reset_index()

    # subisoform ID: chr:intron_starts:intron_ends:clu_N_strand
    subisoform.insert(0, "subisoform_id",
                      subisoform["chr"] + ":" + subisoform["intron_starts"] + ":" +
                      subisoform["intron_ends"] + ":clu_" +
                      subisoform["cluster_idx"].astype(str) + "_" +
                      subisoform["strand"].fillna("NA"))

    # sort sample columns so both arms carry the same column order
    other_cols = [c for c in subisoform.columns if c not in count_cols]
    subisoform = subisoform[other_cols + sorted(count_cols)]

    message(str(len(subisoform)) + " subisoforms in " +
            str(subisoform["cluster_idx"].nunique()) + " clusters")
    return subisoform


# =============================================================================
# Step 4: write counts in leafcutter format
# =============================================================================
# Space delimited, matching what leafcutter-cluster writes so leafcutter-ds reads
# them the same way. The numerators file carries no index label in its header;
# the ratios file labels the first column chrom. That asymmetry is leafcutter's.

def write_leafcutter_counts(subisoform, output_dir, basename):

    count_cols = [c for c in subisoform.columns if c.endswith("_counts")]
    sample_names = [c[:-len("_counts")] for c in count_cols]
    counts = whole_numbers_as_int(subisoform[count_cols].copy())

    # numerators: header = sample names only, then "id count count ..."
    numers = counts.copy()
    numers.columns = sample_names
    numers.index = subisoform["subisoform_id"]
    with gzip.open(os.path.join(output_dir, basename + "_subisoform_perind_numers.counts.gz"), "wt") as f:
        f.write(" ".join(sample_names) + "\n")
        numers.to_csv(f, sep=" ", header=False, na_rep="NA")

    # ratios: "count/cluster total" for each sample
    cluster_keys = [subisoform["chr"], subisoform["cluster_idx"], subisoform["strand"]]
    totals = counts.groupby(cluster_keys, dropna=False).transform("sum")
    ratios = counts.astype(str) + "/" + totals.astype(str)
    ratios.columns = sample_names
    ratios.insert(0, "chrom", subisoform["subisoform_id"])
    with gzip.open(os.path.join(output_dir, basename + "_subisoform_perind.counts.gz"), "wt") as f:
        ratios.to_csv(f, sep=" ", index=False)


# =============================================================================
# Main
# =============================================================================

def main():

    # ---- command line arguments ----
    parser = argparse.ArgumentParser(description="Long read subisoform counts for leafcutter-ds")
    parser.add_argument("--junction_counts", required=True,
                        help="leafcutter-cluster *_perind_numers.counts.gz")
    parser.add_argument("--intron_coords", required=True,
                        help="Intron coords table from lr_junction_counts.py")
    parser.add_argument("--counts", required=True, help="Path to transcript count matrix")
    parser.add_argument("--basename", required=True, help="Output base name")
    parser.add_argument("--output_dir", required=True, help="Output directory for results")
    args = parser.parse_args()

    for label, path in [("Junction count file", args.junction_counts),
                        ("Intron coords file", args.intron_coords),
                        ("Count file", args.counts)]:
        if not os.path.isfile(path):
            sys.exit(label + " not found: " + path)

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- step 1: clusters ----
    clusters = read_clusters(args.junction_counts)

    # ---- step 2 + 3: subisoforms ----
    intron_coords = pd.read_csv(args.intron_coords, sep="\t",
                                dtype={"chr": str, "trans_id": str, "gene_id": str})
    counts = read_count_matrix(args.counts)
    subisoform = make_subisoforms(clusters, intron_coords, counts)

    out = whole_numbers_as_int(subisoform.copy())
    out.to_csv(os.path.join(args.output_dir, args.basename + ".subisoform_clusters.txt"),
               sep="\t", index=False, na_rep="NA")

    # ---- step 4: leafcutter format ----
    write_leafcutter_counts(subisoform, args.output_dir, args.basename)

    message("Done!")


if __name__ == "__main__":
    main()
