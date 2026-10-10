#!/usr/bin/env python3
"""
CADD v1.7 -> normalized Parquet, TRUE SINGLE-PASS STREAMING PIPELINE
WITH BACKGROUND (PARALLEL) SECTION FINALIZATION

One gzip stream, read once, sequentially, line by line. No intermediate
batch files -- each line is parsed and routed directly into the correct
per-(chromosome, section) accumulator as it comes out of the decompressor:

    gzip line -> parse chrom/pos -> append to current section's temp file
                 -> (on boundary) hand the just-completed section off to a
                    background worker for aggregation -> keep streaming

Section aggregation (AVG numeric / MODE non-numeric / normalize / write
parquet) runs in a background ProcessPoolExecutor so it overlaps with
continued streaming instead of blocking it. This is safe and never changes
output ordering because:
  - which line lands in which section is decided synchronously, in read
    order, in the main loop -- that never changes
  - row order WITHIN a finished parquet file comes from `ORDER BY pos`
    inside the aggregation SQL itself, independent of when that SQL runs
  - each section is an independent output file (chrNN_SS.parquet); there is
    no ordering relationship between one section and another
So background workers finishing in a different order than they were
submitted, or several running at once, changes nothing about correctness.

The number of in-flight (submitted but not yet finished) section jobs is
capped at CADD_MAX_PENDING_SECTIONS so fast streaming can't pile up an
unbounded number of large temp section files while finalization lags.

DuckDB's own per-call thread count is reduced to roughly
THREADS / FINALIZE_WORKERS so N workers running at once don't oversubscribe
the machine's CPUs.
"""

import os
import sys
import time
import gzip
import shutil
import csv
import traceback
import logging
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait as futures_wait

import duckdb

logger = logging.getLogger("cadd_convert")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

# ======================================================================
# CONFIG
# ======================================================================

TSV_PATH = os.environ.get("CADD_TSV")
STATS_PATH = os.environ.get("CADD_STATS", "stats_summary.csv")
OUT_DIR = os.environ.get("CADD_OUT", "cadd_processed")
TMP_DIR = os.environ.get("CADD_TMP", "/tmp/cadd_work")
THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 8))
MEM_LIMIT = os.environ.get("CADD_MEM", "180GB")
COMPRESSION = os.environ.get("CADD_COMPRESSION", "zstd")
COMPRESSION_LEVEL = int(os.environ.get("CADD_COMPRESSION_LEVEL", "1"))
CLEAN_OUTPUT = os.environ.get("CADD_CLEAN_OUTPUT", "0")
VERIFY_INPUT = os.environ.get("CADD_VERIFY_INPUT", "1")
FAIL_FAST = os.environ.get("CADD_FAIL_FAST", "0")
FORCE = os.environ.get("CADD_FORCE", "0")
LOG_SECONDS = float(os.environ.get("CADD_LOG_SECONDS", "30"))

# Parallel section finalization
FINALIZE_WORKERS = int(os.environ.get("CADD_FINALIZE_WORKERS", max(1, min(4, THREADS - 1))))
MAX_PENDING_SECTIONS = int(os.environ.get("CADD_MAX_PENDING_SECTIONS", FINALIZE_WORKERS + 1))
DUCKDB_THREADS_PER_WORKER = max(1, THREADS // max(1, FINALIZE_WORKERS))

CHROMOSOMES = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
               "11", "12", "13", "14", "15", "16", "17", "18", "19", "20",
               "21", "22", "X", "Y"]

GRCH38_LENGTHS = {
    "1": 248956422, "2": 242193529, "3": 198295559, "4": 190214555,
    "5": 181538259, "6": 170805979, "7": 159345973, "8": 145138636,
    "9": 138394717, "10": 133797422, "11": 135086622, "12": 133275309,
    "13": 114364328, "14": 107043718, "15": 101991189, "16": 90338345,
    "17": 83257441, "18": 80373285, "19": 58617616, "20": 64444167,
    "21": 46709983, "22": 50818468, "X": 156040895, "Y": 57227415,
}

NUMERICAL_COLS = [
    "GC", "CpG", "motifECount", "motifEHIPos", "motifEScoreChng",
    "cDNApos", "relcDNApos", "CDSpos", "relCDSpos", "protPos",
    "relProtPos", "Dst2Splice", "minDistTSS", "minDistTSE",
    "SIFTval", "PolyPhenVal", "priPhCons", "mamPhCons", "verPhCons",
    "priPhyloP", "mamPhyloP", "verPhyloP", "bStatistic",
    "targetScan", "mirSVR-Score", "mirSVR-E", "mirSVR-Aln",
    "cHmm_E1", "cHmm_E2", "cHmm_E3", "cHmm_E4", "cHmm_E5",
    "cHmm_E6", "cHmm_E7", "cHmm_E8", "cHmm_E9", "cHmm_E10",
    "cHmm_E11", "cHmm_E12", "cHmm_E13", "cHmm_E14", "cHmm_E15",
    "cHmm_E16", "cHmm_E17", "cHmm_E18", "cHmm_E19", "cHmm_E20",
    "cHmm_E21", "cHmm_E22", "cHmm_E23", "cHmm_E24", "cHmm_E25",
    "GerpRS", "GerpRSpval", "GerpN", "GerpS",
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
    "SpliceAI-acc-gain", "SpliceAI-acc-loss",
    "SpliceAI-don-gain", "SpliceAI-don-loss",
    "MMSp_acceptorIntron", "MMSp_acceptor", "MMSp_exon",
    "MMSp_donor", "MMSp_donorIntron",
    "Dist2Mutation",
    "Freq100bp", "Rare100bp", "Sngl100bp",
    "Freq1000bp", "Rare1000bp", "Sngl1000bp",
    "Freq10000bp", "Rare10000bp", "Sngl10000bp",
    "dbscSNV-ada_score", "dbscSNV-rf_score",
    "RemapOverlapTF", "RemapOverlapCL",
    "EsmScoreMissense", "EsmScoreInFrame", "EsmScoreFrameshift",
    "RegSeq0", "RegSeq1", "RegSeq2", "RegSeq3",
    "RegSeq4", "RegSeq5", "RegSeq6", "RegSeq7",
    "Aparent2",
    "ZooPriPhyloP", "ZooVerPhyloP", "ZooRoCC", "ZooUCE",
    "Roulette-MR", "Roulette-AR",
]

os.makedirs(TMP_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
SPILL_DIR = os.path.join(TMP_DIR, "duckdb_spill")
os.makedirs(SPILL_DIR, exist_ok=True)
OUT_ROOT = os.path.join(OUT_DIR, "cadd")


# ======================================================================
# HELPERS
# ======================================================================

def qi(name):
    return '"' + name.replace('"', '""') + '"'


def ql(value):
    return "'" + str(value).replace("'", "''") + "'"


def normalize_name(name):
    return name.removeprefix("#").strip().lower()


def chrom_file_label(chrom):
    chrom = str(chrom)
    if chrom.isdigit():
        return f"chr{int(chrom):02d}"
    return f"chr{chrom}"


def section_file_path(chrom, section):
    return os.path.join(OUT_ROOT, f"{chrom_file_label(chrom)}_{section:02d}.parquet")


def normalize_chrom_value(value):
    value = str(value).strip().strip('"')
    if value.lower().startswith("chr"):
        value = value[3:]
    return value.upper()


def chromosome_index(value):
    value = normalize_chrom_value(value)
    if value.isdigit():
        n = int(value)
        if 1 <= n <= 22:
            return n
    if value == "X":
        return 23
    if value == "Y":
        return 24
    return 10_000


def sec_id_for(chrom, pos):
    return min(9, ((pos - 1) * 10) // GRCH38_LENGTHS[chrom])


def verify_input_file(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Input file not found: {path}")
    size_gb = os.path.getsize(path) / (1024 ** 3)
    logger.info(f"[input] file size = {size_gb:.2f} GB")
    if path.endswith(".gz"):
        try:
            with gzip.open(path, "rt") as f:
                next(f)
            logger.info("[input] gzip integrity check: OK")
        except Exception as e:
            raise RuntimeError(f"Input file appears corrupt: {e}")


def find_header(path):
    opener = gzip.open if path.lower().endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8", errors="replace") as fh:
        for line_number, line in enumerate(fh, start=1):
            fields = [x.strip().strip('"') for x in line.rstrip("\r\n").split("\t")]
            normalized = {normalize_name(x) for x in fields}
            if "chrom" in normalized and "pos" in normalized:
                return fields, line_number - 1
    raise RuntimeError("Could not find CADD header")


def load_stats():
    if not os.path.isfile(STATS_PATH):
        raise FileNotFoundError(f"Stats file not found: {STATS_PATH}")
    stats = {}
    with open(STATS_PATH, "r", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"column", "count", "mean", "std"}
        actual = set(reader.fieldnames or [])
        missing = required - actual
        if missing:
            raise RuntimeError(f"stats_summary.csv is missing: {missing}")
        for row in reader:
            name = row["column"].strip()
            key = normalize_name(name)
            if key in stats:
                raise RuntimeError(f"Duplicate statistics row: {name}")
            stats[key] = {
                "mean": float(row["mean"]),
                "std": float(row["std"]),
                "count": int(float(row["count"])),
            }
    return stats


def build_schema(header, chrom_col, pos_col, numeric_set):
    full_schema = []
    for col in header:
        if col == chrom_col:
            dtype = "VARCHAR"
        elif col == pos_col:
            dtype = "BIGINT"
        elif normalize_name(col) in numeric_set:
            dtype = "DOUBLE"
        else:
            dtype = "VARCHAR"
        full_schema.append(f"{ql(col)}: {ql(dtype)}")
    return "{" + ", ".join(full_schema) + "}"


def sanity_check_sql(q):
    problems = []
    if "--" in q:
        i = q.index("--")
        problems.append(f"found '--' at offset {i}: ...{q[max(0,i-60):i+60]}...")
    if "/*" in q:
        problems.append("found '/*'")
    if ";" in q:
        i = q.index(";")
        problems.append(f"found ';' at offset {i}")
    if problems:
        raise RuntimeError("SQL looks dangerous: " + "; ".join(problems))


# ======================================================================
# SECTION FINALIZATION (runs in a background worker process)
# ======================================================================

def process_section(chrom, section, section_tsv, input_rows,
                    chrom_col, pos_col, numeric_cols, non_numeric_cols,
                    columns_sql, stats, threads):
    """Aggregate + normalize one complete (chrom, section) group into its final parquet file.
    Runs inside a worker process -- only picklable args in/out; returns a
    result tuple instead of logging directly.
    """
    out_file = section_file_path(chrom, section)

    if section_tsv == os.devnull:
        return chrom, section, True, "skipped, output already existed"

    if os.path.isfile(out_file) and FORCE != "1":
        try:
            os.remove(section_tsv)
        except FileNotFoundError:
            pass
        return chrom, section, True, "skipped, output already existed"

    con = None
    q = "<SQL not built yet>"
    try:
        con = duckdb.connect(":memory:")
        con.execute(f"SET threads TO {threads}")
        con.execute(f"SET memory_limit={ql(MEM_LIMIT)}")
        con.execute(f"SET temp_directory={ql(SPILL_DIR)}")
        con.execute("SET max_temp_directory_size='800GB'")
        con.execute("SET preserve_insertion_order=false")

        ag, norm = [], []
        for col in numeric_cols:
            z = stats[normalize_name(col)]
            mean, std = z["mean"], z["std"]
            ag.append(f"COALESCE(AVG({qi(col)}), ({mean:.17g})) AS {qi(col)}")
            if std == 0:
                norm.append(f"0.0 AS {qi(col)}")
            else:
                norm.append(f"(({qi(col)} - ({mean:.17g})) / ({std:.17g})) AS {qi(col)}")

        for col in non_numeric_cols:
            ag.append(f"mode({qi(col)}) AS {qi(col)}")
            norm.append(f"{qi(col)}")

        if os.path.exists(out_file):
            os.remove(out_file)

        q = (
            "COPY (WITH aggregated AS ("
            f"SELECT {ql(chrom)} AS chrom, {qi(pos_col)} AS pos, "
            f"{','.join(ag)} "
            f"FROM read_csv({ql(section_tsv)}, "
            f"auto_detect=false, delim='\\t', header=false, "
            f"columns={columns_sql}, "
            f"nullstr=['NA','NaN','nan','na','.','']) "
            f"WHERE {qi(chrom_col)} IS NOT NULL AND {qi(pos_col)} IS NOT NULL "
            f"GROUP BY {qi(chrom_col)},{qi(pos_col)}) "
            f"SELECT chrom, pos, {','.join(norm)}, {section} AS __section "
            f"FROM aggregated ORDER BY pos) "
            f"TO {ql(out_file)} "
            f"(FORMAT PARQUET, COMPRESSION {ql(COMPRESSION)}, "
            f"COMPRESSION_LEVEL {COMPRESSION_LEVEL})"
        )

        sanity_check_sql(q)
        con.execute(q)
        return chrom, section, True, f"{input_rows:,} input rows -> {os.path.basename(out_file)}"

    except Exception as e:
        detail = f"{type(e).__name__}: {e}"
        if q and q != "<SQL not built yet>":
            detail += "\n---- SQL ----\n" + q + "\n---- end SQL ----"
        return chrom, section, False, detail

    finally:
        if con is not None:
            con.close()
        if os.path.exists(section_tsv) and section_tsv != os.devnull:
            try:
                os.remove(section_tsv)
            except FileNotFoundError:
                pass


class SectionAccumulator:
    """
    Routes lines into the correct per-(chrom, section) temp file as they
    arrive (in order, straight from the gzip stream). When a different
    (chrom, section) shows up, the just-completed group is handed to a
    background worker pool for aggregation instead of being processed
    inline.
    """

    def __init__(self, chrom_col, pos_col, numeric_cols, non_numeric_cols,
                columns_sql, stats, executor):
        self.chrom_col = chrom_col
        self.pos_col = pos_col
        self.numeric_cols = numeric_cols
        self.non_numeric_cols = non_numeric_cols
        self.columns_sql = columns_sql
        self.stats = stats
        self.executor = executor
        self.cur_chr = None
        self.cur_sec = None
        self.cur_path = None
        self.cur_fh = None
        self.rows = 0
        self.pending = set()
        self.successful = 0
        self.failed = []
        self.stop_requested = False

    def _open_new(self, chrom, sec_id):
        final_out = section_file_path(chrom, sec_id)
        skip_existing = os.path.isfile(final_out) and FORCE != "1"
        if skip_existing:
            self.cur_path = os.devnull
            logger.info(f"[section] chr{chrom} section {sec_id+1}/10 -> output exists, will skip")
        else:
            self.cur_path = os.path.join(TMP_DIR, f"cadd_chr_{chrom}_section_{sec_id:02d}.tsv")
            if os.path.exists(self.cur_path):
                os.remove(self.cur_path)
        self.cur_fh = open(self.cur_path, "w", buffering=1024 * 1024, encoding="utf-8", newline="")
        self.cur_chr, self.cur_sec, self.rows = chrom, sec_id, 0

    def _drain(self, wait_for_one=False):
        if not self.pending:
            return
        done, not_done = futures_wait(
            self.pending,
            return_when=FIRST_COMPLETED if wait_for_one else 0,
            timeout=None if wait_for_one else 0,
        )
        for fut in done:
            chrom, section, ok, message = fut.result()
            if ok:
                self.successful += 1
                logger.info(f"[chr{chrom}/section {section+1}] {message}")
            else:
                self.failed.append((chrom, section))
                logger.error(f"[chr{chrom}/section {section+1}] ERROR: {message}")
                if FAIL_FAST == "1":
                    self.stop_requested = True
        self.pending = not_done

    def _finalize_current(self):
        self.cur_fh.close()
        while len(self.pending) >= MAX_PENDING_SECTIONS:
            self._drain(wait_for_one=True)
        fut = self.executor.submit(
            process_section, self.cur_chr, self.cur_sec, self.cur_path, self.rows,
            self.chrom_col, self.pos_col, self.numeric_cols, self.non_numeric_cols,
            self.columns_sql, self.stats, DUCKDB_THREADS_PER_WORKER,
        )
        self.pending.add(fut)
        self._drain(wait_for_one=False)

    def add_line(self, chrom, pos, raw_line):
        sec_id = sec_id_for(chrom, pos)
        if (chrom, sec_id) != (self.cur_chr, self.cur_sec):
            if self.cur_fh is not None:
                self._finalize_current()
            self._open_new(chrom, sec_id)
        self.cur_fh.write(raw_line)
        self.rows += 1

    def finalize_pending(self):
        if self.cur_fh is not None:
            self._finalize_current()
        while self.pending:
            self._drain(wait_for_one=True)


# ======================================================================
# MAIN PIPELINE: single gzip pass, straight into the section accumulator
# ======================================================================

def run_pipeline(tsv_path, header, skip_lines, chrom_col, pos_col,
                 numeric_cols, non_numeric_cols, columns_sql, stats):
    chrom_idx = header.index(chrom_col)
    pos_idx = header.index(pos_col)
    opener = gzip.open if tsv_path.lower().endswith(".gz") else open

    with ProcessPoolExecutor(max_workers=FINALIZE_WORKERS) as executor:
        writer = SectionAccumulator(chrom_col, pos_col, numeric_cols, non_numeric_cols,
                                    columns_sql, stats, executor)

        total_lines = 0
        last_chrom_pos = None
        last_chrom_index = -1
        t0 = time.time()
        last_log = t0

        with opener(tsv_path, "rt", newline="", encoding="utf-8", errors="replace") as fh:
            for _ in range(skip_lines):
                next(fh, None)
            hdr = next(fh, None)
            if hdr is None:
                raise RuntimeError("Input ended before header")

            for line in fh:
                if writer.stop_requested:
                    logger.error("[main] stopping early: FAIL_FAST and a section failed")
                    break
                if not line.strip():
                    continue
                f = line.rstrip("\r\n").split("\t")
                if max(chrom_idx, pos_idx) >= len(f):
                    raise RuntimeError("Malformed row (too few columns)")

                chrom = normalize_chrom_value(f[chrom_idx])
                if chrom not in GRCH38_LENGTHS:
                    continue
                try:
                    pos = int(f[pos_idx])
                except Exception:
                    continue
                if not 1 <= pos <= GRCH38_LENGTHS[chrom]:
                    continue

                ci = chromosome_index(chrom)
                if last_chrom_pos is not None and chrom != last_chrom_pos[0]:
                    if ci < last_chrom_index:
                        raise RuntimeError(
                            f"Input is not chromosome-sorted: chrom {chrom} "
                            f"appeared after chrom {last_chrom_pos[0]}"
                        )
                    last_chrom_index = ci

                f[chrom_idx] = chrom
                norm_line = "\t".join(f) + "\n"
                writer.add_line(chrom, pos, norm_line)

                total_lines += 1
                last_chrom_pos = (chrom, pos)

                now = time.time()
                if now - last_log >= LOG_SECONDS:
                    logger.info(
                        f"[stream] {total_lines:,} lines processed so far "
                        f"({len(writer.pending)} section(s) finalizing in background), "
                        f"currently chr{chrom}:{pos:,}"
                    )
                    last_log = now

        writer.finalize_pending()

        if writer.stop_requested and writer.failed:
            raise RuntimeError(f"Failed sections (FAIL_FAST): {writer.failed}")

        logger.info(f"[pipeline] done: {total_lines:,} lines in {time.time() - t0:.1f}s")
        return writer.successful, writer.failed, total_lines


# ======================================================================
# MAIN
# ======================================================================

def main():
    start_time = time.time()

    logger.info("=" * 80)
    logger.info("CADD v1.7 -> NORMALIZED PARQUET (TRUE SINGLE-PASS + BACKGROUND FINALIZE)")
    logger.info("one gzip stream, one pass: decompress -> route -> (background) aggregate")
    logger.info("=" * 80)

    logger.info(f"[config] threads = {THREADS}, memory = {MEM_LIMIT}")
    logger.info(
        f"[config] finalize_workers = {FINALIZE_WORKERS}, "
        f"duckdb_threads_per_worker = {DUCKDB_THREADS_PER_WORKER}, "
        f"max_pending_sections = {MAX_PENDING_SECTIONS}"
    )

    if len(NUMERICAL_COLS) != 126:
        raise RuntimeError(f"Expected 126 features, got {len(NUMERICAL_COLS)}")

    if not TSV_PATH or not os.path.isfile(TSV_PATH):
        raise FileNotFoundError(f"Set CADD_TSV to the input .tsv.gz (got: {TSV_PATH!r})")

    if VERIFY_INPUT == "1":
        verify_input_file(TSV_PATH)

    stats = load_stats()
    logger.info(f"[stats] loaded {len(stats)} rows")

    header, skip_lines = find_header(TSV_PATH)
    lookup = {normalize_name(c): c for c in header}
    if "chrom" not in lookup or "pos" not in lookup:
        raise RuntimeError("Could not find Chrom/#Chrom or Pos column")
    chrom_col = lookup["chrom"]
    pos_col = lookup["pos"]
    logger.info(f"[header] {len(header)} columns, Chrom={chrom_col!r}, Pos={pos_col!r}")

    numeric_cols = []
    for requested in NUMERICAL_COLS:
        key = normalize_name(requested)
        if key not in lookup:
            raise RuntimeError(f"Numeric column missing from CADD: {requested}")
        numeric_cols.append(lookup[key])

    missing_stats = [c for c in numeric_cols if normalize_name(c) not in stats]
    if missing_stats:
        raise RuntimeError(f"No supplied statistics for: {missing_stats}")

    numeric_set = {normalize_name(c) for c in numeric_cols}
    non_numeric_cols = [c for c in header if c not in (chrom_col, pos_col)
                        and normalize_name(c) not in numeric_set]
    logger.info(
        f"[features] {len(numeric_cols)} numeric (AVG) + "
        f"{len(non_numeric_cols)} non-numeric (MODE/majority) columns"
    )

    columns_sql = build_schema(header, chrom_col, pos_col, numeric_set)

    if os.path.exists(OUT_ROOT):
        if CLEAN_OUTPUT == "1":
            logger.info(f"[output] removing old output: {OUT_ROOT}")
            shutil.rmtree(OUT_ROOT)
        elif os.listdir(OUT_ROOT):
            logger.info(f"[output] {OUT_ROOT} not empty -- resuming, existing sections will be skipped")
    os.makedirs(OUT_ROOT, exist_ok=True)

    successful, failed, total_lines = run_pipeline(
        TSV_PATH, header, skip_lines, chrom_col, pos_col,
        numeric_cols, non_numeric_cols, columns_sql, stats,
    )

    parquet_files = [f for f in os.listdir(OUT_ROOT) if f.endswith(".parquet")]
    total_gb = sum(os.path.getsize(os.path.join(OUT_ROOT, f)) for f in parquet_files) / (1024 ** 3)

    logger.info("=" * 80)
    logger.info(f"[verify] parquet files = {len(parquet_files):,}, total size = {total_gb:.2f} GB")
    logger.info(f"[verify] sections processed successfully = {successful}")
    logger.info(f"[verify] total input lines read = {total_lines:,}")
    if failed:
        logger.error(f"[verify] FAILED sections = {failed}")
    logger.info(f"[done] total runtime = {time.time() - start_time:.1f}s, output = {OUT_ROOT}")
    logger.info("=" * 80)

    if failed:
        sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"[fatal] {e}")
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)