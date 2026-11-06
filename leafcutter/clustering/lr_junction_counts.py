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
  <basename>.lr_junction_counts.txt    junction x sample counts, long format
  <sample>.junc                        one per sample, input to leafcutter-cluster

Example
  python lr_junction_counts.py \
      --gtf transcriptome.filtered.gtf \
      --counts transcriptome.filtered_counts.txt \
      --basename lr \
      --output_dir results/

Differences from the R version
  - CPM columns are ignored, so lr_junction_counts.txt has no lr_junc_cpm column.
  - No .psl file is written; R only used it as an intermediate step.
  - chrY and chrM introns keep their chromosome (R set it to NA). leafcutter-cluster
    then keeps chrY and drops chrM, as it does for short read junctions.
  - Transcript and gene IDs are used exactly as in the GTF (R cut transcript IDs
    at the first "_"), and GTF attributes are matched by exact name (so e.g.
    ref_gene_id is not mistaken for gene_id).
  - Exons are always sorted by position (R only reversed fully descending lists).
  - Stops with an error if no GTF transcript IDs match the count matrix.
    Transcripts missing from the count matrix are skipped with a warning (R kept
    them as rows with sample = NA and wrote an empty NA.junc).
  - Row order of the intron coords table (and the order of transcript IDs inside
    the "isoforms" column) can differ from R, because R sorts IDs using the
    system locale. The contents are the same.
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


def write_tsv(df, path, header=True):
    """Tab separated, missing values written as NA (same as readr::write_tsv)."""
    whole_numbers_as_int(df).to_csv(path, sep="\t", index=False, header=header, na_rep="NA")


# =============================================================================
# Step 1: GTF -> exon blocks
# =============================================================================
# Exons of each transcript become "blocks": block start (0-based), block size and
# block end. Originally adapted from FLAIR, which went via a PSL file; here the
# blocks are built directly.

def read_gtf_exons(gtf_file, feature="exon"):
    """Read the rows of one feature type (exon or CDS) from a GTF."""

    message("Importing gtf and filtering by type = " + feature + "...")

    # count the header lines starting with "#" so we can skip them
    n_header = 0
    with open_text(gtf_file) as f:
        for line in f:
            if not line.startswith("#"):
                break
            n_header += 1

    gtf = pd.read_csv(
        gtf_file, sep="\t", header=None, skiprows=n_header, quoting=3,  # 3 = ignore quote characters
        usecols=[0, 2, 3, 4, 6, 8],
        names=["chrom", "type", "start", "end", "strand", "attributes"],
        dtype={"chrom": str},
    )
    gtf = gtf[gtf["type"] == feature].copy()

    # match the attribute name exactly (start of line or after ";"), so e.g.
    # ref_gene_id is not mistaken for gene_id; quotes around the value are optional
    gtf["transcript_id"] = gtf["attributes"].str.extract(r'(?:^|;)\s*transcript_id "?([^";]+)"?', expand=False)
    gtf["gene_id"]       = gtf["attributes"].str.extract(r'(?:^|;)\s*gene_id "?([^";]+)"?', expand=False)

    exons = pd.DataFrame({
        "chrom":         gtf["chrom"],
        "start":         gtf["start"] - 1,                          # GTF is 1-based, blocks are 0-based
        "end":           gtf["end"],
        "strand":        gtf["strand"].replace(".", "*"),           # rtracklayer writes unknown strand as *
        "transcript_id": gtf["transcript_id"],
        "gene_id":       gtf["gene_id"].fillna("NA"),
    })
    return exons


def exons_to_blocks(exons):
    """
    Group exons by transcript and put them in genomic order.
    Returns one row per exon (block), with the transcript's span.
    """

    message("Processing transcripts...")

    # one row per transcript, with its exon starts and ends as lists
    by_tx = (exons
             .groupby(["transcript_id", "gene_id", "chrom", "strand"], sort=True)
             .agg(starts=("start", list), ends=("end", list))
             .reset_index())

    block_rows = []

    for tx, gene, chrom, strand, starts, ends in by_tx.itertuples(index=False):

        # put exons in genomic order. GTFs may list minus strand exons 3' -> 5',
        # or occasionally in no particular order; sorting handles both.
        exon_pairs = sorted(zip(starts, ends))
        starts = [s for s, e in exon_pairs]
        sizes  = [e - s for s, e in exon_pairs]

        # transcript span
        t_start = starts[0]
        t_end   = starts[-1] + sizes[-1]

        # one row per exon (block), using the transcript and gene IDs exactly as in the GTF
        for block_start, block_size in zip(starts, sizes):
            block_rows.append([chrom, t_start, t_end, tx, gene, strand,
                               block_size, block_start, block_start + block_size])

    exon_coords = pd.DataFrame(block_rows, columns=[
        "chr", "start", "end", "trans_id", "gene_id", "strand",
        "blocksizes", "blockstarts", "blockends"])

    message("Done! " + str(len(by_tx)) + " transcripts")
    return exon_coords


# =============================================================================
# Step 2: exon blocks -> intron coordinates
# =============================================================================
# Each intron runs from the end of one block to the start of the next block.
# intron_start = end of the upstream exon (0-based exclusive end)
# intron_end   = start of the downstream exon + 1
# These are the same coordinates leafcutter-cluster reports for regtools junctions.

def blocks_to_introns(exon_coords):

    # order rows by transcript (R's split() does this), keeping exon order within it
    blocks = exon_coords.sort_values("trans_id", kind="stable")

    # start of the NEXT block in the same transcript (missing for the last block)
    next_start = blocks.groupby("trans_id", sort=False)["blockstarts"].shift(-1)
    has_next   = next_start.notna()

    intron_data = pd.DataFrame({
        "trans_id":     blocks.loc[has_next, "trans_id"],
        "intron_start": blocks.loc[has_next, "blockends"],
        "intron_end":   next_start[has_next].astype(int) + 1,
    })

    # add chr, gene_id and strand for each transcript.
    # All chromosomes are kept here; leafcutter-cluster's own chromosome check
    # decides which ones are used (it keeps chr1-22, X, Y and drops chrM etc.),
    # the same as for short read junctions.
    trans_info = (exon_coords[["chr", "trans_id", "gene_id", "strand"]]
                  .drop_duplicates())

    intron_data = intron_data.merge(trans_info, on="trans_id", how="left")
    intron_data = intron_data[["chr", "intron_start", "intron_end", "gene_id", "trans_id", "strand"]]

    # junction ID: chr_start_end
    intron_data.insert(0, "junc_id",
                       intron_data["chr"].fillna("NA") + "_" +
                       intron_data["intron_start"].astype(str) + "_" +
                       intron_data["intron_end"].astype(str))

    return intron_data.reset_index(drop=True)


# =============================================================================
# Step 3: transcript counts -> junction counts
# =============================================================================

def read_count_matrix(count_file):
    """
    Read the transcript count matrix.
      column 1             = transcript ID (must match transcript_id in the GTF)
      columns ending _counts = one per sample, e.g. HepG2_rep1_counts
    Everything else (including _cpm columns) is ignored.
    Returns trans_id + one column per sample, named without "_counts".
    """
    sep = guess_separator(count_file)
    header = pd.read_csv(count_file, sep=sep, nrows=0).columns
    id_col = header[0]
    count_cols = [c for c in header if c.endswith("_counts")]

    counts = pd.read_csv(count_file, sep=sep, usecols=[id_col] + count_cols, dtype={id_col: str})
    counts = counts[[id_col] + count_cols]
    counts.columns = ["trans_id"] + [c[:-len("_counts")] for c in count_cols]

    counts[counts.columns[1:]] = counts[counts.columns[1:]].fillna(0)  # missing count = 0
    return counts


def isoform_to_junction(intron_coords, counts):
    """
    A junction's count in a sample = sum of the counts of every transcript that
    contains that junction. Returns one row per junction per sample.
    """

    samples = list(counts.columns[1:])
    keys = ["junc_id", "chr", "intron_start", "intron_end", "gene_id", "strand"]
    
    # stop if column 1 of the count matrix uses a different ID type than the GTF
    if not intron_coords["trans_id"].isin(counts["trans_id"]).any():
        sys.exit("ERROR: no transcript IDs in the GTF match column 1 of the count matrix "
                 "(GTF example: " + str(intron_coords["trans_id"].iloc[0]) +
                 ", count matrix example: " + str(counts["trans_id"].iloc[0]) + ")")
                 
    # warn about transcripts in the GTF that have no counts; they are skipped
    missing = set(intron_coords["trans_id"]) - set(counts["trans_id"])
    if missing:
        message("WARNING: " + str(len(missing)) + " spliced transcripts in the GTF are not in "
                "the count matrix and are skipped, e.g. " + ", ".join(sorted(missing)[:3]))

    # attach each transcript's counts to each of its introns
    merged = intron_coords.merge(counts, on="trans_id", how="inner")
    grouped = merged.groupby(keys, sort=False, dropna=False)

    # per junction: which transcripts use it, and the summed count per sample
    isoforms = grouped["trans_id"].agg(lambda ids: ",".join(pd.unique(ids))).rename("isoforms")
    junc_counts = grouped[samples].sum()

    # wide (one column per sample) -> long (one row per junction per sample)
    jc = (junc_counts
          .join(isoforms)
          .reset_index()
          .melt(id_vars=keys + ["isoforms"], value_vars=samples,
                var_name="sample", value_name="lr_junc_count"))

    jc = jc[keys + ["sample", "isoforms", "lr_junc_count"]]
    jc = jc.sort_values(["chr", "intron_start", "junc_id", "sample"], na_position="last")
    return jc.reset_index(drop=True)


# =============================================================================
# Step 4: write regtools style junction files, one per sample
# =============================================================================
# leafcutter-cluster recovers the intron from a BED12 line as
#   start = chromStart + blockSize1, end = chromEnd - blockSize2 + 1
# so with an anchor of length L on each side, chromStart = intron_start - L and
# chromEnd = intron_end + L - 1 round trip exactly. L is arbitrary; only the
# offsets are read back.

def write_junc_files(lr_junctions, output_dir, anchor=10):

    samples = lr_junctions["sample"].unique()
    message("Writing " + str(len(samples)) + " junction files...")

    for s in samples:
        j = lr_junctions[(lr_junctions["sample"] == s) & (lr_junctions["lr_junc_count"] > 0)]

        out = pd.DataFrame({
            "chrom":       j["chr"],
            "chromStart":  j["intron_start"] - anchor,
            "chromEnd":    j["intron_end"] + anchor - 1,
            "name":        j["junc_id"],
            "score":       j["lr_junc_count"].round().astype(int),
            "strand":      j["strand"],
            "thickStart":  j["intron_start"] - anchor,
            "thickEnd":    j["intron_end"] + anchor - 1,
            "itemRgb":     "255,0,0",
            "blockCount":  2,
            "blockSizes":  str(anchor) + "," + str(anchor),
            "blockStarts": "0," + (j["intron_end"] - j["intron_start"] - 1 + anchor).astype(str),
        })
        out = out.sort_values(["chrom", "chromStart", "name"], na_position="last")

        write_tsv(out, os.path.join(output_dir, s + ".junc"), header=False)


# =============================================================================
# Main
# =============================================================================

def main():

    # ---- command line arguments ----
    parser = argparse.ArgumentParser(description="Long read junction counts for leafcutter-cluster")
    parser.add_argument("--gtf", required=True, help="Path to filtered GTF file")
    parser.add_argument("--counts", required=True, help="Path to transcript count matrix")
    parser.add_argument("--basename", required=True, help="Output base name")
    parser.add_argument("--output_dir", required=True, help="Output directory for results")
    parser.add_argument("--mode", default="exon", help="CDS or exon mode [default: %(default)s]")
    parser.add_argument("--anchor", default=10, type=int,
                        help="Anchor length written into the BED12 blocks [default: %(default)s]")
    args = parser.parse_args()

    for label, path in [("Count file", args.counts), ("GTF file", args.gtf)]:
        if not os.path.isfile(path):
            sys.exit(label + " not found: " + path)

    os.makedirs(args.output_dir, exist_ok=True)

    # output names are based on the GTF file name, e.g. encode.transcriptome.filtered
    gtf_base = os.path.basename(args.gtf)
    for ext in (".gz", ".gtf"):
        if gtf_base.endswith(ext):
            gtf_base = gtf_base[:-len(ext)]

    # ---- step 1: GTF -> exon blocks ----
    exons = read_gtf_exons(args.gtf, feature=args.mode)
    exon_coords = exons_to_blocks(exons)

    # ---- step 2: exon blocks -> introns ----
    intron_coords = blocks_to_introns(exon_coords)
    write_tsv(intron_coords, os.path.join(args.output_dir, gtf_base + "_intron_coords.txt"))
    write_tsv(exon_coords, os.path.join(args.output_dir, gtf_base + "_exon_coords.txt"))

    # ---- step 3: collapse long read counts to junctions ----
    counts = read_count_matrix(args.counts)
    lr_junctions = isoform_to_junction(intron_coords, counts)
    write_tsv(lr_junctions, os.path.join(args.output_dir, args.basename + ".lr_junction_counts.txt"))

    # ---- step 4: one regtools style junction file per sample ----
    write_junc_files(lr_junctions, args.output_dir, args.anchor)

    message("Done! " + str(lr_junctions["junc_id"].nunique()) + " junctions across " +
            str(lr_junctions["sample"].nunique()) + " samples")


if __name__ == "__main__":
    main()
