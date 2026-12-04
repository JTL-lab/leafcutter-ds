import pandas as pd

def map_clusters_to_genes(intron_meta, exons_table):
    """ Work out which gene each cluster belongs to. 
    
    Note the chromosome names used in the two inputs must match. 
    
    Parameter: 
        intron_meta Data.frame describing the introns, usually from get_intron_meta
        exons_table Data.frame of exons, see e.g. /data/gencode19_exons.txt.gz
    Returns: Data.frame with cluster ids and genes separated by commas
    """
    
    # 3' splice sites: an intron end is the start of the exon after it
    exons_table['temp'] = exons_table['start'].astype(int)
    three_prime_matches = pd.merge(exons_table, splice_sites(intron_meta, 'end'), on = ['chr', 'temp'], how = 'inner')

    # 5' splice sites: an intron start is the end of the exon before it
    exons_table['temp'] = exons_table['end'].astype(int)
    five_prime_matches = pd.merge(exons_table, splice_sites(intron_meta, 'start'), on = ['chr', 'temp'], how = 'inner')

    gene_df = pd.concat([three_prime_matches, five_prime_matches]).drop_duplicates().loc[:,('chr', 'cluster', 'gene_name')]
    
    if gene_df.shape[0] == 0:
        return None

    clu_df = gene_df.groupby('cluster')['gene_name'].apply(lambda x: ','.join(sorted(set(x)))).reset_index()
    clu_df.rename(columns={'gene_name': 'genes'}, inplace=True)
    return clu_df

def splice_sites(intron_meta, side):
    """ One row per splice site on one side ('start' or 'end') of the introns, in a `temp` column. 

    Long read subisoforms are chains of introns, so their start and end hold several 
    comma separated positions (e.g. chr10:1200,1800:1500,2100:clu_5_+) and get one row each. 
    """
    sites = intron_meta.drop(columns = 'temp', errors = 'ignore')
    positions = sites[side].astype(str)
    if positions.str.contains(',').any(): 
        sites = sites.assign(temp = positions.str.split(',')).explode('temp')
    else: 
        sites = sites.assign(temp = positions)
    sites['temp'] = sites['temp'].astype(int)
    return sites

def get_intron_meta(introns):
    """ Make a data.frame of meta data about the introns
    
    introns Names of the introns
    Returns: Data.frame with chr, start, end, cluster_name
    """
    intron_meta = pd.Series(introns).str.split(":", expand = True)
    if intron_meta.shape[1] == 4:
        intron_meta.columns = ['chr', 'start', 'end', 'cluster']
    elif intron_meta.shape[1] == 5:
        intron_meta.columns = ['chr', 'start', 'end', 'cluster', 'annotation']
    return intron_meta

def add_chr(chrs):
    """Add `chr` as a prefix if not currently there. """ 
    
    if not ('chr' in str(chrs[0])): 
        chrs = 'chr' + chrs
    return chrs


