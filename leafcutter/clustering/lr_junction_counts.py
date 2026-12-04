#!/usr/bin/env python
"""
Long read junction counts  (Python port of lr_junction_counts.R)

Produces per-sample junction files in regtools BED12 format from a long read
transcriptome (filtered GTF + transcript count matrix), so long read junctions
can be clustered with leafcutter-cluster using the same code and parameters as
short read data.

Steps
  1. Read exons from the GTF and put each transcript's exons in genomic order
  2. Turn each transcript's exons into intron coordinates
  3. Sum transcript counts onto junctions, per sample
  4. Write one regtools style .junc file per sample

Outputs (all in --output_dir)
  <gtf name>_exon_coords.txt           one row per exon (for plotting)
  <gtf name>_intron_coords.txt         one row per transcript intron
                                       (input to lr_subisoform_counts.py)
  <basename>.lr_junction_counts.txt    junction x sample counts, long
                                       format
  <sample>.junc                        one per sample, input to
                                       leafcutter-cluster

Example
  python lr_junction_counts.py \
      --gtf transcriptome.filtered.gtf \
      --counts transcriptome.filtered_counts.txt \
      --basename lr \
      --output_dir results/

The same steps run inside leafcutter-cluster --longread (see run() below),
which then clusters the junctions and builds the subisoform counts in one
command.

Notes
  - CPM columns in the count matrix are ignored.
  - chrY and chrM introns keep their chromosome. leafcutter-cluster then
    keeps chrY and drops chrM, as it does for short read junctions.
  - Transcript and gene IDs are used exactly as in the GTF, and GTF attributes
    are matched by exact name (so e.g. ref_gene_id is not mistaken for
    gene_id).
  - Exons are always sorted by position, whatever their order in the GTF.
  - Stops with an error if no GTF transcript IDs match the count matrix.
    Transcripts missing from the count matrix are skipped with a warning.
"""

import argparse
import os
import sys
from typing import List, Optional, Tuple

import pandas as pd

try:
    from leafcutter.clustering.lr_utils import (
        join_by_group,
        message,
        open_text,
        read_count_matrix,
        write_tsv,
    )
except ImportError:  # run as a script without the leafcutter package installed
    from lr_utils import (
        join_by_group,
        message,
        open_text,
        read_count_matrix,
        write_tsv,
    )


# =============================================================================
# Step 1: GTF -> exon blocks
# =============================================================================
# Exons of each transcript represented as blocks: block start (0-based),
# block size and block end. Originally adapted from FLAIR, which went via a
# PSL file;
# here the blocks are built directly.


def read_gtf_exons(gtf_file: str, feature: str = "exon") -> pd.DataFrame:
    """Read the rows of one feature type (exon or CDS) from a GTF.

    Args:
        gtf_file (str): Path to the GTF (plain or gzipped).
        feature (str): GTF feature type to keep, "exon" or "CDS".

    Returns:
        pd.DataFrame: One row per feature with chrom, start (0-based), end,
            strand, transcript_id and gene_id.
    """

    message("Importing gtf and filtering by type = " + feature + "...")

    # count the header lines starting with "#" so we can skip them
    n_header = 0
    with open_text(gtf_file) as f:
        for line in f:
            if not line.startswith("#"):
                break
            n_header += 1

    gtf = pd.read_csv(
        gtf_file,
        sep="\t",
        header=None,
        skiprows=n_header,
        quoting=3,  # 3 = ignore quote characters
        usecols=[0, 2, 3, 4, 6, 8],
        names=["chrom", "type", "start", "end", "strand", "attributes"],
        dtype={"chrom": str},
    )
    gtf = gtf[gtf["type"] == feature].copy()

    # match the attribute name exactly (start of line or after ";"), so e.g.
    # ref_gene_id is not mistaken for gene_id; quotes around the value are
    # optional
    gtf["transcript_id"] = gtf["attributes"].str.extract(
        r'(?:^|;)\s*transcript_id "?([^";]+)"?', expand=False
    )
    gtf["gene_id"] = gtf["attributes"].str.extract(
        r'(?:^|;)\s*gene_id "?([^";]+)"?', expand=False
    )

    exons = pd.DataFrame(
        {
            "chrom": gtf["chrom"],
            "start": gtf["start"] - 1,  # GTF is 1-based, blocks are 0-based
            "end": gtf["end"],
            "strand": gtf["strand"].replace(
                ".", "*"
            ),  # unknown strand is written as *
            "transcript_id": gtf["transcript_id"],
            "gene_id": gtf["gene_id"].fillna("NA"),
        }
    )
    return exons


def exons_to_blocks(exons: pd.DataFrame) -> pd.DataFrame:
    """Group exons by transcript and put them in genomic order.

    Args:
        exons (pd.DataFrame): Exons from read_gtf_exons.

    Returns:
        pd.DataFrame: One row per exon (block), with the transcript's span.
    """

    message("Processing transcripts...")

    tx_keys = ["transcript_id", "gene_id", "chrom", "strand"]

    # Sort exons in genomic order within each transcript. GTFs may list minus
    # strand exons 3' -> 5', or occasionally in no particular order so we sort
    # to handle both cases.
    exons = exons.dropna(subset=["transcript_id"]).sort_values(
        tx_keys + ["start", "end"], kind="stable"
    )
    by_tx = exons.groupby(tx_keys, sort=False)

    # one row per exon (block), using the transcript and gene IDs exactly as
    # in the GTF
    exon_coords = pd.DataFrame(
        {
            "chr": exons["chrom"],
            "start": by_tx["start"].transform("first"),  # transcript span
            "end": by_tx["end"].transform("last"),
            "trans_id": exons["transcript_id"],
            "gene_id": exons["gene_id"],
            "strand": exons["strand"],
            "blocksizes": exons["end"] - exons["start"],
            "blockstarts": exons["start"],
            "blockends": exons["end"],
        }
    ).reset_index(drop=True)

    message("Done! " + str(by_tx.ngroups) + " transcripts")
    return exon_coords


# =============================================================================
# Step 2: exon blocks -> intron coordinates
# =============================================================================
# Each intron runs from the end of one block to the start of the next block.
# intron_start = end of the upstream exon (0-based exclusive end)
# intron_end   = start of the downstream exon + 1
# These are the same coordinates leafcutter-cluster reports for regtools
# junctions.


def blocks_to_introns(exon_coords: pd.DataFrame) -> pd.DataFrame:
    """Turn each transcript's exon blocks into intron coordinates.

    Args:
        exon_coords (pd.DataFrame): Exon blocks from exons_to_blocks.

    Returns:
        pd.DataFrame: One row per transcript intron with junc_id, chr,
            intron_start, intron_end, gene_id, trans_id and strand.
    """
    # order rows by transcript, keeping exon order within it
    blocks = exon_coords.sort_values("trans_id", kind="stable")

    # start of the NEXT block in the same transcript (missing for the last
    # block)
    next_start = blocks.groupby("trans_id", sort=False)["blockstarts"].shift(
        -1
    )
    has_next = next_start.notna()

    intron_data = pd.DataFrame(
        {
            "trans_id": blocks.loc[has_next, "trans_id"],
            "intron_start": blocks.loc[has_next, "blockends"],
            "intron_end": next_start[has_next].astype(int) + 1,
        }
    )

    # add chr, gene_id and strand for each transcript.
    # All chromosomes are kept here; leafcutter-cluster's own chromosome check
    # decides which ones are used (it keeps chr1-22, X, Y and drops chrM etc.),
    # the same as for short read junctions.
    trans_info = exon_coords[
        ["chr", "trans_id", "gene_id", "strand"]
    ].drop_duplicates()

    intron_data = intron_data.merge(trans_info, on="trans_id", how="left")
    intron_data = intron_data[
        ["chr", "intron_start", "intron_end", "gene_id", "trans_id", "strand"]
    ]

    # junction ID: chr_start_end
    intron_data.insert(
        0,
        "junc_id",
        intron_data["chr"].fillna("NA")
        + "_"
        + intron_data["intron_start"].astype(str)
        + "_"
        + intron_data["intron_end"].astype(str),
    )

    return intron_data.reset_index(drop=True)


# =============================================================================
# Step 3: transcript counts -> junction counts
# =============================================================================

JUNC_KEYS = [
    "junc_id",
    "chr",
    "intron_start",
    "intron_end",
    "gene_id",
    "strand",
]


def isoform_to_junction(
    intron_coords: pd.DataFrame, counts: pd.DataFrame
) -> pd.DataFrame:
    """Sum transcript counts onto junctions, per sample.

    A junction's count in a sample = sum of the counts of every transcript
    that contains that junction.

    Args:
        intron_coords (pd.DataFrame): Introns from blocks_to_introns.
        counts (pd.DataFrame): Transcript counts from read_count_matrix.

    Returns:
        pd.DataFrame: One row per junction, one column per sample, plus the
            transcripts that use the junction ("isoforms").
    """

    samples = list(counts.columns[1:])

    if len(intron_coords) == 0:
        sys.exit(
            "ERROR: no introns found in the GTF "
            "(no multi-exon transcripts for this feature type)"
        )

    # stop if column 1 of the count matrix uses a different ID type than the
    # GTF
    if not intron_coords["trans_id"].isin(counts["trans_id"]).any():
        sys.exit(
            "ERROR: no transcript IDs in the GTF match column 1 of the count "
            "matrix "
            "(GTF example: "
            + str(intron_coords["trans_id"].iloc[0])
            + ", count matrix example: "
            + str(counts["trans_id"].iloc[0])
            + ")"
        )

    # warn about transcripts in the GTF that have no counts, skip
    missing = set(intron_coords["trans_id"]) - set(counts["trans_id"])
    if missing:
        message(
            "WARNING: "
            + str(len(missing))
            + " spliced transcripts in the GTF are not in "
            "the count matrix and are skipped, e.g. "
            + ", ".join(sorted(missing)[:3])
        )

    # attach each transcript's counts to each of its introns
    merged = intron_coords.merge(counts, on="trans_id", how="inner")

    # per junction: the summed count per sample, and which transcripts use it
    grouped = merged.groupby(JUNC_KEYS, sort=False, dropna=False)
    junctions = grouped[samples].sum().reset_index()
    junctions["isoforms"] = join_by_group(
        grouped.ngroup().to_numpy(),
        merged["trans_id"].to_numpy(),
        len(junctions),
    )

    return junctions[JUNC_KEYS + samples + ["isoforms"]]


def junctions_to_long(junctions: pd.DataFrame) -> pd.DataFrame:
    """Reshape junction counts from wide to long.

    Args:
        junctions (pd.DataFrame): Junction counts from isoform_to_junction,
            one column per sample.

    Returns:
        pd.DataFrame: One row per junction per sample.
    """

    samples = [
        c for c in junctions.columns if c not in JUNC_KEYS + ["isoforms"]
    ]

    jc = junctions.melt(
        id_vars=JUNC_KEYS + ["isoforms"],
        value_vars=samples,
        var_name="sample",
        value_name="lr_junc_count",
    )

    jc = jc[JUNC_KEYS + ["sample", "isoforms", "lr_junc_count"]]
    jc = jc.sort_values(
        ["chr", "intron_start", "junc_id", "sample"], na_position="last"
    )
    return jc.reset_index(drop=True)


# =============================================================================
# Step 4: write regtools style junction files, one per sample
# =============================================================================
# leafcutter-cluster recovers the intron from a BED12 line as
#   start = chromStart + blockSize1, end = chromEnd - blockSize2 + 1
# so with an anchor of length L on each side, chromStart = intron_start - L and
# chromEnd = intron_end + L - 1 round trip exactly. L is arbitrary; only the
# offsets are read back.


def write_junc_files(
    junctions: pd.DataFrame, output_dir: str, anchor: int = 10
) -> List[str]:
    """Write .junc for every sample.

    Args:
        junctions (pd.DataFrame): Junction counts from isoform_to_junction.
        output_dir (str): Directory the <sample>.junc files are written to.
        anchor (int): Anchor length written into the BED12 blocks.

    Returns:
        List[str]: File paths, sorted by sample name.
    """

    samples = [
        c for c in junctions.columns if c not in JUNC_KEYS + ["isoforms"]
    ]
    message("Writing " + str(len(samples)) + " junction files...")

    # everything except the score is the same for every sample, so the text on
    # either side of the score is built and sorted once, and each sample only
    # picks its rows and fills in its counts
    order = (
        pd.DataFrame(
            {
                "chrom": junctions["chr"],
                "chromStart": junctions["intron_start"] - anchor,
                "name": junctions["junc_id"],
            }
        )
        .sort_values(
            ["chrom", "chromStart", "name"], na_position="last", kind="stable"
        )
        .index
    )
    j = junctions.loc[order]

    start = (j["intron_start"] - anchor).astype(str)
    end = (j["intron_end"] + anchor - 1).astype(str)
    before_score = (
        j["chr"].fillna("NA")
        + "\t"
        + start
        + "\t"
        + end
        + "\t"
        + j["junc_id"]
        + "\t"
    ).to_numpy()
    after_score = (
        "\t"
        + j["strand"].fillna("NA")
        + "\t"
        + start
        + "\t"
        + end
        + "\t255,0,0\t2\t"
        + str(anchor)
        + ","
        + str(anchor)
        + "\t0,"
        + (j["intron_end"] - j["intron_start"] - 1 + anchor).astype(str)
    ).to_numpy()
    scores = j[samples].round().astype(int)

    junc_files = []
    for s in sorted(samples):
        score = scores[s].to_numpy()
        used = score > 0

        junc_file = os.path.join(output_dir, s + ".junc")
        with open(junc_file, "w") as f:
            if used.any():
                f.write(
                    "\n".join(
                        before_score[used]
                        + score[used].astype(str).astype(object)
                        + after_score[used]
                    )
                    + "\n"
                )
        junc_files.append(junc_file)

    return junc_files


# =============================================================================
# Main
# =============================================================================


def run(
    gtf: str,
    count_file: str,
    basename: str,
    output_dir: str,
    mode: str = "exon",
    anchor: int = 10,
    counts_suffix: str = "_counts",
    junc_dir: Optional[str] = None,
    coords_base: Optional[str] = None,
    long_table: bool = True,
) -> Tuple[List[str], pd.DataFrame, pd.DataFrame]:
    """Run steps 1-4.

    Also called by leafcutter-cluster --longread, which keeps going with the
    tables returned here instead of reading them back from disk.

    Args:
        gtf (str): Path to the transcript GTF (plain or gzipped).
        count_file (str): Path to the transcript count matrix.
        basename (str): Base name of the long junction count table.
        output_dir (str): Directory for the output tables.
        mode (str): GTF feature the introns are built from, "exon" or "CDS".
        anchor (int): Anchor length written into the BED12 blocks.
        counts_suffix (str): Suffix of the sample count columns.
        junc_dir (Optional[str]): Where the <sample>.junc files go
            [default: output_dir].
        coords_base (Optional[str]): Name for the intron/exon coords tables
            [default: GTF file name].
        long_table (bool): Also write <basename>.lr_junction_counts.txt.

    Returns:
        Tuple[List[str], pd.DataFrame, pd.DataFrame]: Junction file paths,
            intron coords table, transcript count table.
    """

    for label, path in [("Count file", count_file), ("GTF file", gtf)]:
        if not os.path.isfile(path):
            sys.exit(label + " not found: " + path)

    if junc_dir is None:
        junc_dir = output_dir
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(junc_dir, exist_ok=True)

    # output names are based on the GTF file name,
    # e.g. encode.transcriptome.filtered
    if coords_base is None:
        coords_base = os.path.basename(gtf)
        for ext in (".gz", ".gtf"):
            if coords_base.endswith(ext):
                coords_base = coords_base[: -len(ext)]

    # ---- step 1: GTF -> exon blocks ----
    exons = read_gtf_exons(gtf, feature=mode)
    if len(exons) == 0:
        sys.exit("ERROR: no '" + mode + "' rows found in " + gtf)
    exon_coords = exons_to_blocks(exons)

    # ---- step 2: exon blocks -> introns ----
    intron_coords = blocks_to_introns(exon_coords)
    write_tsv(
        intron_coords,
        os.path.join(output_dir, coords_base + "_intron_coords.txt"),
    )
    write_tsv(
        exon_coords, os.path.join(output_dir, coords_base + "_exon_coords.txt")
    )

    # ---- step 3: collapse long read counts to junctions ----
    counts = read_count_matrix(count_file, counts_suffix)
    junctions = isoform_to_junction(intron_coords, counts)
    if long_table:
        write_tsv(
            junctions_to_long(junctions),
            os.path.join(output_dir, basename + ".lr_junction_counts.txt"),
        )

    # ---- step 4: one regtools style junction file per sample ----
    junc_files = write_junc_files(junctions, junc_dir, anchor)

    message(
        "Done! "
        + str(junctions["junc_id"].nunique())
        + " junctions across "
        + str(len(junc_files))
        + " samples"
    )

    return junc_files, intron_coords, counts


def main() -> None:
    """Parse the command line arguments and run steps 1-4.

    Returns:
        None
    """

    # ---- command line arguments ----
    parser = argparse.ArgumentParser(
        description="Long read junction counts for leafcutter-cluster"
    )
    parser.add_argument(
        "--gtf", required=True, help="Path to filtered GTF file"
    )
    parser.add_argument(
        "--counts", required=True, help="Path to transcript count matrix"
    )
    parser.add_argument("--basename", required=True, help="Output base name")
    parser.add_argument(
        "--output_dir", required=True, help="Output directory for results"
    )
    parser.add_argument(
        "--mode",
        default="exon",
        help="CDS or exon mode [default: %(default)s]",
    )
    parser.add_argument(
        "--anchor",
        default=10,
        type=int,
        help="Anchor length written into the BED12 blocks "
        "[default: %(default)s]",
    )
    parser.add_argument(
        "--counts_suffix",
        default="_counts",
        help="Suffix of the sample count columns in the count matrix "
        "[default: %(default)s]",
    )
    args = parser.parse_args()

    run(
        args.gtf,
        args.counts,
        args.basename,
        args.output_dir,
        mode=args.mode,
        anchor=args.anchor,
        counts_suffix=args.counts_suffix,
    )


if __name__ == "__main__":
    main()
