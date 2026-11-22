# Historical CADD column reference for the ClinVar pipeline. This is not a
# complete or verified schema of the Parquet files on the cluster. Feature
# selection is controlled by the task-specific lists below.
CLINVAR_CADD_COLUMN_REFERENCE = [
    "Chrom", "Pos", "Ref", "Alt", "Type", "Length", "AnnoType", "Consequence",
    "ConsScore", "ConsDetail", "GC", "CpG", "motifECount", "motifEName",
    "motifEHIPos", "motifEScoreChng", "oAA", "nAA", "GeneID", "FeatureID",
    "GeneName", "CCDS", "Intron", "Exon", "cDNApos", "relcDNApos", "CDSpos",
    "relCDSpos", "protPos", "relProtPos", "Domain", "Dst2Splice", "Dst2SplType",
    "minDistTSS", "minDistTSE", "SIFTcat", "SIFTval", "PolyPhenCat", "PolyPhenVal",
    "priPhCons", "mamPhCons", "verPhCons", "priPhyloP", "mamPhyloP", "verPhyloP",
    "bStatistic", "targetScan", "mirSVR-Score", "mirSVR-E", "mirSVR-Aln",
    "cHmm_E1", "cHmm_E2", "cHmm_E3", "cHmm_E4", "cHmm_E5", "cHmm_E6",
    "cHmm_E7", "cHmm_E8", "cHmm_E9", "cHmm_E10", "cHmm_E11", "cHmm_E12",
    "cHmm_E13", "cHmm_E14", "cHmm_E15", "cHmm_E16", "cHmm_E17", "cHmm_E18",
    "cHmm_E19", "cHmm_E20", "cHmm_E21", "cHmm_E22", "cHmm_E23", "cHmm_E24",
    "cHmm_E25", "GerpRS", "GerpRSpval", "GerpN", "GerpS", "tOverlapMotifs",
    "motifDist", "EncodeH3K4me1-sum", "EncodeH3K4me1-max", "EncodeH3K4me2-sum",
    "EncodeH3K4me2-max", "EncodeH3K4me3-sum", "EncodeH3K4me3-max",
    "EncodeH3K9ac-sum", "EncodeH3K9ac-max", "EncodeH3K9me3-sum",
    "EncodeH3K9me3-max", "EncodeH3K27ac-sum", "EncodeH3K27ac-max",
    "EncodeH3K27me3-sum", "EncodeH3K27me3-max", "EncodeH3K36me3-sum",
    "EncodeH3K36me3-max", "EncodeH3K79me2-sum", "EncodeH3K79me2-max",
    "EncodeH4K20me1-sum", "EncodeH4K20me1-max", "EncodeH2AFZ-sum",
    "EncodeH2AFZ-max", "EncodeDNase-sum", "EncodeDNase-max",
    "EncodetotalRNA-sum", "EncodetotalRNA-max", "Grantham", "SpliceAI-acc-gain",
    "SpliceAI-acc-loss", "SpliceAI-don-gain", "SpliceAI-don-loss",
    "MMSp_acceptorIntron", "MMSp_acceptor", "MMSp_exon", "MMSp_donor",
    "MMSp_donorIntron", "Dist2Mutation", "Freq100bp", "Rare100bp", "Sngl100bp",
    "Freq1000bp", "Rare1000bp", "Sngl1000bp", "Freq10000bp", "Rare10000bp",
    "Sngl10000bp", "EnsembleRegulatoryFeature", "dbscSNV-ada_score",
    "dbscSNV-rf_score", "RemapOverlapTF", "RemapOverlapCL", "EsmScoreMissense",
    "EsmScoreInFrame", "EsmScoreFrameshift", "RegSeq0", "RegSeq1", "RegSeq2",
    "RegSeq3", "RegSeq4", "RegSeq5", "RegSeq6", "RegSeq7", "Aparent2",
    "ZooPriPhyloP", "ZooVerPhyloP", "ZooRoCC", "ZooUCE", "Roulette-FILTER",
    "Roulette-MR", "Roulette-AR", "RawScore", "PHRED"
]

# Features used by the existing ClinVar/pathogenicity CADD PCA workflow.
# Keep this selection unchanged when reproducing the current ClinVar tokens.
CLINVAR_NUMERICAL_COLS = [
    "motifECount", "motifEHIPos", "motifEScoreChng",
    "cDNApos", "relcDNApos", "CDSpos", "relCDSpos", "protPos",
    "relProtPos", "Dst2Splice", "minDistTSS", "minDistTSE",
    "targetScan", "mirSVR-Score", "mirSVR-E", "mirSVR-Aln",
    "cHmm_E1", "cHmm_E2", "cHmm_E3", "cHmm_E4", "cHmm_E5",
    "cHmm_E6", "cHmm_E7", "cHmm_E8", "cHmm_E9", "cHmm_E10",
    "cHmm_E11", "cHmm_E12", "cHmm_E13", "cHmm_E14", "cHmm_E15",
    "cHmm_E16", "cHmm_E17", "cHmm_E18", "cHmm_E19", "cHmm_E20",
    "cHmm_E21", "cHmm_E22", "cHmm_E23", "cHmm_E24", "cHmm_E25",
    "tOverlapMotifs", "motifDist",
    "EncodeH3K4me1-sum", "EncodeH3K4me1-max",
    "EncodeH3K4me2-sum", "EncodeH3K4me2-max",
    "EncodeH3K4me3-sum", "EncodeH3K4me3-max",
    "EncodeH3K9ac-sum", "EncodeH3K9ac-max",
    "EncodeH3K9me3-sum", "EncodeH3K9me3-max",
    "EncodeH3K27ac-sum", "EncodeH3K27ac-max",
    "EncodeH3K27me3-sum", "EncodeH3K27me3-max",
    "EncodeH3K36me3-sum", "EncodeH3K36me3-max",
    "EncodeH3K79me2-sum", "EncodeH3K79me2-max",
    "EncodeH4K20me1-sum", "EncodeH4K20me1-max",
    "EncodeH2AFZ-sum", "EncodeH2AFZ-max",
    "EncodeDNase-sum", "EncodeDNase-max",
    "EncodetotalRNA-sum", "EncodetotalRNA-max",
    "Grantham",
    "RemapOverlapTF", "RemapOverlapCL",
    "Roulette-MR", "Roulette-AR", "Pos"
]

CLINVAR_CATEGORICAL_COLS = [
    "Consequence", "AnnoType", "ConsDetail", "SIFTcat", "PolyPhenCat",
    "Domain", "Dst2SplType", "EnsembleRegulatoryFeature", "Roulette-FILTER",
    "Ref", "#Chrom",
]

# Input features for the SCREEN cCRE class task. SCREEN classes are
# defined from accessibility, histone marks, TF binding, and TSS proximity, so
# this list intentionally excludes those CADD feature families. It also omits
# CADD's composite pathogenicity scores and gene/consequence categories.
# GC and CpG are excluded because their centered windows include future bases
# during causal language model pretraining. The remaining annotations still
# require review against the prediction target and annotation-token placement.
# All 15 names appear in the three CADD Parquet headers supplied by the user.
# SCREEN trainers use these columns directly without PCA. Missing columns
# raise an error; other numeric columns are never auto-selected for SCREEN.
SCREEN_NUMERICAL_COLS = [
    "priPhCons", "mamPhCons", "verPhCons",
    "priPhyloP", "mamPhyloP", "verPhyloP",
    "bStatistic", "GerpRS", "GerpRSpval", "GerpN", "GerpS",
    "ZooPriPhyloP", "ZooVerPhyloP", "ZooRoCC", "ZooUCE",
]
SCREEN_CATEGORICAL_COLS = []

# Cohn classification excludes composition and mutation/population window summaries.
COHN_NUMERICAL_COLS = [
    "priPhCons", "mamPhCons", "verPhCons",
    "priPhyloP", "mamPhyloP", "verPhyloP",
    "bStatistic", "GerpRS", "GerpRSpval", "GerpN", "GerpS",
    "ZooPriPhyloP", "ZooVerPhyloP", "ZooRoCC", "ZooUCE",
]

# Ensembl enhancer classification starts with sitewise conservation. Keep
# regulatory annotations and broad neighborhood summaries out of this profile.
ENSEMBL_NUMERICAL_COLS = [
    "priPhyloP", "mamPhyloP", "verPhyloP", "ZooPriPhyloP", "ZooVerPhyloP",
]

# Human Regulatory classifies enhancer, OCR, and promoter intervals.
# Apply the same neighborhood-summary exclusion to Human Regulatory.
REGULATORY_NUMERICAL_COLS = [
    *COHN_NUMERICAL_COLS,
    "targetScan", "mirSVR-Score", "mirSVR-E", "mirSVR-Aln",
]


def enhancer_columns(benchmark):
    return {"cohn": COHN_NUMERICAL_COLS, "ensembl": ENSEMBL_NUMERICAL_COLS,
            "regulatory": REGULATORY_NUMERICAL_COLS}[benchmark]
