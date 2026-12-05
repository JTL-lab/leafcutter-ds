#!/usr/bin/env python
# https://github.com/griffithlab/regtools
# e.g. regtools junctions extract -a 8 -i 50 -I 500000 bamfile.bam -o outfile.junc
# Using regtools speeds up the junction extraction step by an order of magnitude or more

import sys
import tempfile
import os
import gzip
import shutil
from argparse import Namespace
from typing import IO, TYPE_CHECKING, List, Tuple
from argparse import ArgumentParser

if TYPE_CHECKING:
    import pandas as pd

Interval = Tuple[int, int]  # intron (start, end)
Intron = Tuple[Interval, int]  # intron and its read count


def main(options: Namespace, libl: List[str]) -> None:
    """Cluster the introns of a set of junction files and write the counts.

    Args:
        options (Namespace): Parsed command line options.
        libl (List[str]): Paths of the junction files, one per sample.

    Returns:
        None
    """

    if options.cluster is None:
        pool_junc_reads(libl, options)
        refine_clusters(options)

    sort_junctions(libl, options)
    merge_junctions(options)
    get_numers(options)


def longread_junctions(
    options: Namespace,
) -> Tuple[List[str], "pd.DataFrame", "pd.DataFrame"]:
    """Make the junction files for --longread.

    One regtools style junction file per sample is made from a long read
    transcriptome (GTF + transcript count matrix), so the junctions go through
    exactly the same clustering as short read junctions.

    Args:
        options (Namespace): Parsed command line options.

    Returns:
        Tuple[List[str], pd.DataFrame, pd.DataFrame]: Junction file paths,
            intron coords table, transcript count table.
    """

    try:
        from leafcutter.clustering import lr_junction_counts
    except ImportError:
        # run as a script without the leafcutter package installed
        import lr_junction_counts

    outPrefix = options.outprefix
    rundir = options.rundir

    return lr_junction_counts.run(
        options.gtf,
        options.counts,
        outPrefix,
        rundir,
        mode=options.gtffeature,
        counts_suffix=options.countsuffix,
        junc_dir="%s/%s_juncs" % (rundir, outPrefix),
        coords_base=outPrefix,
        long_table=False,
    )


def longread_subisoforms(
    options: Namespace, intron_coords: "pd.DataFrame", counts: "pd.DataFrame"
) -> None:
    """Write the subisoform counts for --longread.

    Transcripts that share an intron chain within a cluster are collapsed into
    subisoforms and their counts are written in leafcutter format.

    Args:
        options (Namespace): Parsed command line options.
        intron_coords (pd.DataFrame): Transcript introns from
            longread_junctions.
        counts (pd.DataFrame): Transcript counts from longread_junctions.

    Returns:
        None
    """

    try:
        from leafcutter.clustering import lr_subisoform_counts
    except ImportError:
        # run as a script without the leafcutter package installed
        import lr_subisoform_counts

    outPrefix = options.outprefix
    rundir = options.rundir

    if not options.const:
        fname = "%s/%s_perind_numers.counts.gz" % (rundir, outPrefix)
    else:
        fname = "%s/%s_perind_numers.constcounts.gz" % (rundir, outPrefix)

    lr_subisoform_counts.run(fname, intron_coords, counts, outPrefix, rundir)


def pool_junc_reads(flist: List[str], options: Namespace) -> None:
    """Pool the junction reads of all samples and write the first clusters.

    Introns that overlap are put in one cluster; the result is written to
    <rundir>/<outprefix>_pooled.

    Args:
        flist (List[str]): Paths of the junction files.
        options (Namespace): Parsed command line options.

    Returns:
        None
    """

    outPrefix = options.outprefix
    rundir = options.rundir
    maxIntronLen = int(options.maxintronlen)
    minJuncReads = int(options.minjuncreads)
    nochromcheck = options.nochromcheck

    outFile = "%s/%s_pooled" % (rundir, outPrefix)

    chromLst = (
        ["chr%d" % x for x in range(1, 23)]
        + ['chrX', 'chrY']
        + ["%d" % x for x in range(1, 23)]
        + ['X', 'Y']
    )
    by_chrom = {}

    # check that all files exist
    for libl in flist:
        if not os.path.isfile(libl.strip()):
            raise ValueError("File %s does not exist." % libl.strip())

    strandSkipped = 0
    chromSkipped = 0
    maxIntronSkipped = 0
    nIntrons = 0
    for k, libl in enumerate(flist, 1):
        lib = libl.strip()
        if options.verbose:
            sys.stderr.write("scanning %d/%d: %s ...\n" % (k, len(flist), lib))

        if lib.endswith('.gz'):
            opener = gzip.open(lib, 'rt')
        else:
            opener = open(lib, 'r')

        for ln in opener:
            lnsplit = ln.split()
            if len(lnsplit) < 6:
                sys.stderr.write("Error in %s\n" % lib)
                continue
            (
                chrom,
                A,
                B,
                dot,
                counts,
                strand,
                rA,
                rb,
                rgb,
                blockCount,
                blockSize,
                blockStarts,
            ) = lnsplit
            if int(blockCount) > 2:
                print(ln)
                continue
            # regtools -s 0 (unstranded) now puts "?" in strand field when
            # strand is ambiguous
            if strand == "?":
                strandSkipped += 1
                continue  # we should probably throw a warning here .....
            if not nochromcheck and (chrom not in chromLst):
                chromSkipped += 1
                continue  # excludes ALT contigs etc
            Aoff, Boff = blockSize.split(",")
            A, B = int(A) + int(Aoff), int(B) - int(Boff) + 1
            if B - A > int(maxIntronLen):
                maxIntronSkipped += 1
                continue
            try:
                by_chrom[(chrom, strand)][(A, B)] = (
                    int(counts) + by_chrom[(chrom, strand)][(A, B)]
                )
                nIntrons += 1
            except:  # noqa: E722
                try:
                    by_chrom[(chrom, strand)][(A, B)] = int(counts)
                    nIntrons += 1
                except:  # noqa: E722
                    by_chrom[(chrom, strand)] = {(A, B): int(counts)}
                    nIntrons += 1

    # print stats on how many of the introns are skipped because of filters
    sys.stderr.write(
        f"{strandSkipped} of the intron entries were skipped because of RNA "
        "strands being ?\n"
    )
    sys.stderr.write(
        f"{chromSkipped} of the intron entries were skipped because of they "
        "are not human autosomes or sex chromosomes\n"
    )
    sys.stderr.write(
        f"{maxIntronSkipped} of the intron entries were skipped because they "
        "exceeded the maximum intron size\n"
    )
    sys.stderr.write(
        f"{nIntrons} of the intron entries were processed successfully\n"
    )

    fout = open(outFile, 'w')
    Ncluster = 0
    sys.stderr.write("Parsing...\n")
    for chrom in by_chrom:
        read_ks = [
            k for k, v in list(by_chrom[chrom].items()) if v >= minJuncReads
        ]  # a junction must have at least 3 reads (--minjuncreads)
        read_ks.sort()
        sys.stderr.write("%s:%s.." % chrom)
        if len(read_ks) == 0:
            # weird test case for toy data with only 1 gene - two chroms but
            # one is empty after filtering
            continue
        clu = cluster_intervals(read_ks)[0]
        for cl in clu:
            if len(cl) > 1:  # if cluster has more than one intron
                buf = '%s:%s ' % chrom
                for interval, count in [(x, by_chrom[chrom][x]) for x in cl]:
                    buf += "%d:%d" % interval + ":%d" % count + " "
                fout.write(buf + '\n')
            Ncluster += 1
    sys.stderr.write("\nWrote %d clusters...\n" % Ncluster)
    fout.close()


def sort_junctions(libl: List[str], options: Namespace) -> None:
    """Write the counts of every clustered intron, one sorted file per sample.

    The files are named <junction file>.<outprefix>.sorted.gz and listed in
    <rundir>/<outprefix>_sortedlibs.

    Args:
        libl (List[str]): Paths of the junction files.
        options (Namespace): Parsed command line options.

    Returns:
        None
    """

    chromLst = (
        ["chr%d" % x for x in range(1, 23)]
        + ['chrX', 'chrY']
        + ["%d" % x for x in range(1, 23)]
        + ['X', 'Y']
    )
    outPrefix = options.outprefix
    rundir = options.rundir
    nochromcheck = options.nochromcheck

    if options.cluster is None:
        refined_cluster = "%s/%s_refined" % (rundir, outPrefix)
    else:
        refined_cluster = options.cluster
    runName = "%s/%s" % (rundir, outPrefix)

    exons, cluExons = {}, {}
    cluN = 0

    for ln in open(refined_cluster):
        chrom = ln.split()[0]
        cluN += 1
        for exon in ln.split()[1:]:
            A, B, count = exon.split(":")
            if chrom not in exons:
                exons[chrom] = {}
            exons[chrom][(int(A), int(B))] = cluN
            if cluN not in cluExons:
                cluExons[cluN] = []
            cluExons[cluN].append((chrom, A, B))

    merges = {}
    for ll in libl:
        lib = ll.rstrip()
        if not os.path.isfile(lib):
            continue
        libN = lib
        if libN not in merges:
            merges[libN] = []
        merges[libN].append(lib)

    fout_runlibs = open(runName + "_sortedlibs", 'w')

    for k, libN in enumerate(merges, 1):
        libName = "%s/%s" % (rundir, libN.split('/')[-1])
        by_chrom = {}
        foutName = libName + '.%s.sorted.gz' % (runName.split("/")[-1])

        fout_runlibs.write(foutName + '\n')

        if options.verbose:
            sys.stderr.write(
                "Sorting %d/%d: %s ...\n" % (k, len(merges), libN)
            )
        if len(merges[libN]) > 1:
            if options.verbose:
                sys.stderr.write("merging %s...\n" % (" ".join(merges[libN])))
        else:
            pass

        fout = gzip.open(foutName, 'wb')
        header_string = "chrom %s\n" % libN.split("/")[-1].split(".junc")[0]
        fout.write(header_string.encode('utf-8'))

        for lib in merges[libN]:
            if lib.endswith('.gz'):
                opener = gzip.open(lib, 'rt')
            else:
                opener = open(lib, 'r')

            for ln in opener:
                lnsplit = ln.split()
                if len(lnsplit) < 6:
                    sys.stderr.write("Error in %s \n" % lib)
                    continue
                (
                    chrom,
                    A,
                    B,
                    dot,
                    count,
                    strand,
                    rA,
                    rb,
                    rgb,
                    blockCount,
                    blockSize,
                    blockStarts,
                ) = lnsplit
                if int(blockCount) > 2:
                    print(ln)
                    continue

                if not nochromcheck and (chrom not in chromLst):
                    continue
                Aoff, Boff = blockSize.split(",")
                A, B = int(A) + int(Aoff), int(B) - int(Boff) + 1
                chrom = (chrom, strand)
                if chrom not in by_chrom:
                    by_chrom[chrom] = {}
                intron = (A, B)

                if intron in by_chrom[chrom]:
                    by_chrom[chrom][intron] += int(count)
                else:
                    by_chrom[chrom][intron] = int(count)

        for clu in cluExons:
            buf = []
            ks = cluExons[clu]
            ks.sort()
            tot = 0
            for exon in ks:
                chrom, start, end = exon
                chrom = tuple(chrom.split(":"))
                start, end = int(start), int(end)
                if chrom not in by_chrom:
                    pass
                elif (start, end) in by_chrom[chrom]:
                    tot += by_chrom[chrom][(start, end)]
            for exon in ks:

                chrom, start, end = exon
                start, end = int(start), int(end)
                chrom = tuple(chrom.split(":"))
                chromID, strand = chrom
                if chrom not in by_chrom:
                    buf.append(
                        "%s:%d:%d:clu_%d_%s 0/%d\n"
                        % (chromID, start, end, clu, strand, tot)
                    )
                elif (start, end) in by_chrom[chrom]:
                    buf.append(
                        "%s:%d:%d:clu_%d_%s %d/%d\n"
                        % (
                            chromID,
                            start,
                            end,
                            clu,
                            strand,
                            by_chrom[chrom][(start, end)],
                            tot,
                        )
                    )
                else:
                    buf.append(
                        "%s:%d:%d:clu_%d_%s 0/%d\n"
                        % (chromID, start, end, clu, strand, tot)
                    )

            fout.write("".join(buf).encode('utf-8'))
        fout.close()
    fout_runlibs.close()


def refine_clusters(options: Namespace) -> None:
    """Refine the pooled clusters.

    Reads <rundir>/<outprefix>_pooled, applies the read and ratio cutoffs and
    writes <rundir>/<outprefix>_refined.

    Args:
        options (Namespace): Parsed command line options.

    Returns:
        None
    """

    outPrefix = options.outprefix
    rundir = options.rundir
    minratio = float(options.mincluratio)
    minreads = int(options.minclureads)

    inFile = "%s/%s_pooled" % (rundir, outPrefix)
    outFile = "%s/%s_refined" % (rundir, outPrefix)
    fout = open(outFile, 'w')

    Ncl = 0
    for ln in open(inFile):
        clu = []
        totN = 0
        chrom = ln.split()[0]
        for ex in ln.split()[1:]:
            A, B, N = ex.split(":")
            clu.append(((int(A), int(B)), int(N)))
            totN += int(N)

        if totN < minreads:
            continue

        if options.const:
            if len(clu) == 1:
                buf = '%s ' % chrom
                for interval, count in clu:
                    buf += "%d:%d" % interval + ":%d" % (count) + " "
                Ncl += 1
                fout.write(buf + '\n')

        for cl in refine_linked(clu):
            rc = refine_cluster(cl, minratio, minreads)

            if len(rc) > 0:
                for clu in rc:
                    buf = '%s ' % chrom
                    for interval, count in clu:
                        buf += "%d:%d" % interval + ":%d" % (count) + " "
                    Ncl += 1
                    fout.write(buf + '\n')

    sys.stderr.write("Split into %s clusters...\n" % Ncl)
    fout.close()


def merge_junctions(options: Namespace) -> None:
    """Merge the sorted per-sample files into one counts table.

    Args:
        options (Namespace): Parsed command line options.

    Returns:
        None
    """

    outPrefix = options.outprefix
    rundir = options.rundir
    fnameout = "%s/%s" % (rundir, outPrefix)
    flist = "%s/%s_sortedlibs" % (rundir, outPrefix)

    lsts = []
    for ln in open(flist):
        lsts.append(ln.strip())
    if options.verbose:
        sys.stderr.write("merging %d junction files...\n" % (len(lsts)))

    # Change 300 if max open file is < 300
    N = min([300, max([100, int(len(lsts) ** (0.5))])])

    tmpdirs = []
    while len(lsts) > 1:
        clst = []

        for i in range(0, (len(lsts) // N) + 1):
            lst = lsts[N * i:N * (i + 1)]
            if len(lst) > 0:
                clst.append(lst)
        lsts = []

        for lst in clst:
            if len(lst) == 0:
                continue
            tmpdir = tempfile.mkdtemp()
            foutname = tmpdir + "/tmpmerge.gz"
            fout = gzip.open(foutname, 'w')

            merge_files(lst, fout, options)
            lsts.append(foutname)
            tmpdirs.append(tmpdir)
            fout.close()

    if not options.const:
        shutil.move(lsts[0], fnameout + "_perind.counts.gz")
    else:
        shutil.move(lsts[0], fnameout + "_perind.constcounts.gz")

    # remove the temporary merge directories
    for tmpdir in tmpdirs:
        shutil.rmtree(tmpdir, ignore_errors=True)


def merge_files(
    fnames: List[str], fout: IO[bytes], options: Namespace
) -> None:
    """Merge count files line by line, side by side.

    Args:
        fnames (List[str]): Paths of the files to merge (plain or gzipped).
        fout (IO[bytes]): Open binary output file.
        options (Namespace): Parsed command line options.

    Returns:
        None
    """

    fopen = []
    for fname in fnames:
        if fname.endswith(".gz"):
            fopen.append(gzip.open(fname, "rt"))
        else:
            fopen.append(open(fname))

    finished = False
    N = 0
    while not finished:
        N += 1
        if N % 50000 == 0:
            sys.stderr.write(".")
        buf = []
        for f in fopen:
            ln = f.readline().split()
            if len(ln) == 0:
                finished = True
                break
            chrom = ln[0]
            data = ln[1:]
            if len(buf) == 0:
                buf.append(chrom)
            buf += data
        if len(buf) > 0:
            if buf[0] == "chrom":
                if options.verbose:
                    sys.stderr.write("merging %d files" % (len(buf) - 1))

            out_string = " ".join(buf) + '\n'
            fout.write(out_string.encode('utf-8'))
        else:
            break

    sys.stderr.write(" done.\n")
    for fin in fopen:
        fin.close()


def cluster_intervals(
    E: List[Interval],
) -> Tuple[List[List[Interval]], List[Interval]]:
    """Clusters intervals together.

    Args:
        E (List[Interval]): Intervals as (start, end); sorted in place.

    Returns:
        Tuple[List[List[Interval]], List[Interval]]: The clusters of
            overlapping intervals, and the sorted intervals.
    """
    E.sort()
    current = E[0]
    Eclusters, cluster = [], []

    i = 0
    while i < len(E):

        if overlaps(E[i], current):
            cluster.append(E[i])
        else:
            Eclusters.append(cluster)
            cluster = [E[i]]
        current = (E[i][0], max([current[1], E[i][1]]))
        i += 1

    if len(cluster) > 0:

        Eclusters.append(cluster)

    return Eclusters, E


def overlaps(A: Interval, B: Interval) -> bool:
    """Checks if A and B overlaps.

    Args:
        A (Interval): First interval as (start, end).
        B (Interval): Second interval as (start, end).

    Returns:
        bool: True if the two intervals overlap.
    """

    if A[1] < B[0] or B[1] < A[0]:
        return False
    else:
        return True


def refine_linked(clusters: List[Intron]) -> List[List[Intron]]:
    """Split a cluster into groups of introns linked by shared splice sites.

    Args:
        clusters (List[Intron]): Introns of one cluster as
            ((start, end), count).

    Returns:
        List[List[Intron]]: One list of introns per linked group.
    """

    unassigned = [x for x in clusters[1:]]
    current = [clusters[0]]
    splicesites = set([current[0][0][0], current[0][0][1]])
    newClusters = []
    while len(unassigned) > 0:
        finished = False

        while not finished:
            finished = True
            torm = []
            for intron in unassigned:
                inter, count = intron
                start, end = inter
                if start in splicesites or end in splicesites:
                    current.append(intron)
                    splicesites.add(start)
                    splicesites.add(end)
                    finished = False
                    torm.append(intron)
            for intron in torm:
                unassigned.remove(intron)
        newClusters.append(current)
        current = []
        if len(unassigned) > 0:
            current = [unassigned[0]]
            splicesites = set([current[0][0][0], current[0][0][1]])
            unassigned = unassigned[1:]
    return newClusters


def refine_cluster(
    clu: List[Intron], cutoff: float, readcutoff: int
) -> List[List[Intron]]:
    """Remove weakly supported introns from a cluster and recluster.

    For each intron in the cluster compute the ratio of reads; if smaller
    than cutoff, remove and recluster.

    Args:
        clu (List[Intron]): Introns of one cluster as ((start, end), count).
        cutoff (float): Minimum fraction of the cluster's reads.
        readcutoff (int): Minimum number of reads.

    Returns:
        List[List[Intron]]: The refined clusters; empty if none is left.
    """

    remove = []
    dic = {}
    intervals = []

    reCLU = False
    totN = 0

    for inter, count in clu:
        totN += count
    for inter, count in clu:
        if count / float(totN) >= cutoff and count >= readcutoff:
            intervals.append(inter)
            dic[inter] = count
        else:
            reCLU = True
    if len(intervals) == 0:
        return []

    # This makes sure that after trimming, the clusters are still good
    Atmp, B = cluster_intervals(intervals)
    A = []
    for cl in Atmp:
        for c in refine_linked([(x, 0) for x in cl]):
            if len(c) > 0:
                A.append([x[0] for x in c])

    if len(A) == 1:
        rc = [(x, dic[x]) for x in A[0]]
        if len(rc) > 1:
            if reCLU:
                return refine_cluster(
                    [(x, dic[x]) for x in A[0]], cutoff, readcutoff
                )
            else:
                return [[(x, dic[x]) for x in A[0]]]
        else:
            return []
    NCs = []
    for c in A:
        if len(c) > 1:
            NC = refine_cluster([(x, dic[x]) for x in c], cutoff, readcutoff)
            NCs += NC

    return NCs


def get_numers(options: Namespace) -> None:
    """Write the numerators (counts) of the merged counts table.

    Args:
        options (Namespace): Parsed command line options.

    Returns:
        None
    """
    outPrefix = options.outprefix
    rundir = options.rundir

    if not options.const:
        fname = "%s/%s_perind.counts.gz" % (rundir, outPrefix)
        fnameout = "%s/%s_perind_numers.counts.gz" % (rundir, outPrefix)
    else:
        fname = "%s/%s_perind.constcounts.gz" % (rundir, outPrefix)
        fnameout = "%s/%s_perind_numers.constcounts.gz" % (rundir, outPrefix)

    input_file = gzip.open(fname, 'rt')
    fout = gzip.open(fnameout, 'w')
    first_line = True

    for ln in input_file:
        if first_line:
            header_string = " ".join(ln.strip().split(" ")[1:]) + '\n'
            fout.write(header_string.encode('utf-8'))  # print the sample names
            first_line = False
        else:
            ln = ln.strip()
            words = ln.split(" ")
            words_string = (
                words[0]
                + " "
                + " ".join([g.split("/")[0] for g in words[1:]])
                + '\n'
            )
            fout.write(words_string.encode('utf-8'))

    input_file.close()
    fout.close()


def str2bool(value: str) -> bool:
    """Read a True/False command line value.

    -k used to need a value (e.g. -k True); keep accepting one, but read it
    properly.

    Args:
        value (str): Text given on the command line.

    Returns:
        bool: The value it stands for.

    Raises:
        ValueError: If the text is not a recognised true or false value.
    """
    if value.lower() in ("true", "t", "yes", "y", "1"):
        return True
    if value.lower() in ("false", "f", "no", "n", "0"):
        return False
    raise ValueError("expected True or False, got %s" % value)


def get_version() -> str:
    """Get the version of the installed leafcutter package.

    Returns:
        str: The version, or "unknown" if the package is not installed.
    """
    try:
        from leafcutter import __version__

        return __version__
    except ImportError:
        # run as a script without the leafcutter package installed
        return "unknown"


if __name__ == "__main__":

    parser = ArgumentParser(
        description="LeafCutter intron clustering. Short read: give the "
        "junction files (regtools junctions extract) with -j. Long read: "
        "use --longread with --gtf and --counts."
    )

    parser.add_argument(
        "--version", action="version", version="leafcutter " + get_version()
    )

    parser.add_argument(
        "-j",
        "--juncfiles",
        dest="juncfiles",
        help="text file with all junction files to be processed",
    )

    parser.add_argument(
        "-o",
        "--outprefix",
        dest="outprefix",
        default='leafcutter',
        help="output prefix (default leafcutter)",
    )

    parser.add_argument(
        "-q",
        "--quiet",
        action="store_false",
        dest="verbose",
        default=True,
        help="don't print status messages to stdout",
    )

    parser.add_argument(
        "-r",
        "--rundir",
        dest="rundir",
        default='./',
        help="write to directory, created if it does not exist (default ./)",
    )

    parser.add_argument(
        "-l",
        "--maxintronlen",
        dest="maxintronlen",
        default=100000,
        type=int,
        help="maximum intron length in bp (default 100,000bp)",
    )

    parser.add_argument(
        "-m",
        "--minclureads",
        dest="minclureads",
        default=30,
        type=int,
        help="minimum reads in a cluster (default 30 reads)",
    )

    parser.add_argument(
        "-p",
        "--mincluratio",
        dest="mincluratio",
        default=0.001,
        type=float,
        help="minimum fraction of reads in a cluster that support a "
        "junction (default 0.001)",
    )

    parser.add_argument(
        "--minjuncreads",
        dest="minjuncreads",
        default=3,
        type=int,
        help="minimum reads, summed over all samples, for a junction to be "
        "clustered (default 3 reads)",
    )

    parser.add_argument(
        "-c",
        "--cluster",
        dest="cluster",
        default=None,
        help="refined cluster file when clusters are already made",
    )

    parser.add_argument(
        "-k",
        "--nochromcheck",
        dest="nochromcheck",
        default=False,
        nargs="?",
        const=True,
        type=str2bool,
        help="Don't check that the chromosomes are well formated e.g. chr1, "
        "chr2, ..., or 1, 2, ...",
    )

    parser.add_argument(
        "-C",
        "--includeconst",
        dest="const",
        action="store_true",
        default=False,
        help="also include constitutive introns",
    )

    parser.add_argument(
        "--longread",
        dest="longread",
        action="store_true",
        default=False,
        help="long read mode: junction counts are made from a transcript "
        "GTF (--gtf) and a transcript count matrix (--counts) instead of "
        "junction files, clustered as usual, and subisoform counts are "
        "written for leafcutter-ds",
    )

    parser.add_argument(
        "--gtf",
        dest="gtf",
        default=None,
        help="--longread only: GTF of the long read transcripts "
        "(.gtf or .gtf.gz)",
    )

    parser.add_argument(
        "--counts",
        dest="counts",
        default=None,
        help="--longread only: transcript count matrix. Column 1 = "
        "transcript ID as in the GTF, then one column per sample named "
        "<sample>_counts",
    )

    parser.add_argument(
        "--gtffeature",
        dest="gtffeature",
        default="exon",
        help="--longread only: GTF feature the introns are built from, exon "
        "or CDS (default exon)",
    )

    parser.add_argument(
        "--countsuffix",
        dest="countsuffix",
        default="_counts",
        help="--longread only: suffix of the sample count columns in "
        "--counts (default _counts)",
    )

    options = parser.parse_args()

    if options.longread:
        if options.gtf is None or options.counts is None:
            sys.exit("Error: --longread needs --gtf and --counts.")
        if options.juncfiles is not None:
            sys.exit(
                "Error: --longread makes its own junction files from --gtf "
                "and --counts; don't give -j as well."
            )
    else:
        if options.gtf is not None or options.counts is not None:
            sys.exit(
                "Error: --gtf and --counts are only used with --longread."
            )
        if options.juncfiles is None:
            sys.exit("Error: no junction file provided...")

    if options.cluster is not None and not os.path.isfile(options.cluster):
        sys.exit("Error: cluster file %s does not exist." % options.cluster)

    os.makedirs(options.rundir, exist_ok=True)

    if options.longread:
        libl, intron_coords, counts = longread_junctions(options)
    else:
        # Get the junction file list
        if not os.path.isfile(options.juncfiles):
            sys.exit("Error: %s does not exist." % options.juncfiles)
        libl = []
        for junc in open(options.juncfiles):
            junc = junc.strip()
            if junc == "":
                continue
            if not os.path.isfile(junc):
                sys.exit(
                    "%s does not exist... check your junction files." % junc
                )
            libl.append(junc)
        if len(libl) == 0:
            sys.exit("Error: %s lists no junction files." % options.juncfiles)

    # sorted files and sample names come from the junction file names, so
    # they must differ
    libNames = [lib.split("/")[-1] for lib in libl]
    if len(set(libNames)) < len(libNames):
        sys.exit(
            "Error: junction files must have different file names, but found "
            "duplicates: %s"
            % ", ".join(
                sorted(set([x for x in libNames if libNames.count(x) > 1]))
            )
        )

    main(options, libl)

    if options.longread:
        longread_subisoforms(options, intron_coords, counts)
