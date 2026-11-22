"""Project previously verified loci to a smaller feature profile."""
import argparse
import json
import shutil
from pathlib import Path
import pyarrow.parquet as pq
from config import enhancer_columns
from prepare_cohn_cadd import CHROMOSOME, POSITION, REFERENCE, FIT, sha256, write_json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("source",type=Path)
p.add_argument("destination",type=Path)
p.add_argument("benchmark",choices=("cohn","regulatory"))
a=p.parse_args()
columns=enhancer_columns(a.benchmark)
source=a.source/"data"
dest=a.destination/"data"
dest.mkdir(parents=True,exist_ok=True)
manifest=json.loads((source/"manifest.json").read_text())
if sha256(source/"loci.parquet") != manifest["loci_sha256"]:
    raise ValueError("Source loci checksum differs")
if not set(columns).issubset(manifest["features"]):
    raise ValueError("Projection can only remove existing features")
for name in ("mapping.json","windows.parquet"):
    shutil.copyfile(source/name,dest/name)
wanted=[CHROMOSOME,POSITION,REFERENCE,FIT,*columns]
pending=dest/"loci.parquet.tmp"
parquet=pq.ParquetFile(source/"loci.parquet")
with pq.ParquetWriter(pending,parquet.schema_arrow.empty_table().select(wanted).schema) as writer:
    for batch in parquet.iter_batches(batch_size=65536,columns=wanted):
        writer.write_batch(batch)
pending.replace(dest/"loci.parquet")
manifest.update(features=columns,feature_profile=a.benchmark,loci_sha256=sha256(dest/"loci.parquet"),
                projection_source=str(a.source),excluded_features=sorted(set(manifest["features"])-set(columns)))
write_json(dest/"manifest.json",manifest)
print(json.dumps({"features":columns,"fit_counts":manifest["fit_counts"]}),flush=True)
