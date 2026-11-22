"""Reconstruct legacy chunk splits and check held-out chromosome exposure."""
import json
import random
from pathlib import Path
import pyarrow.parquet as pq
from prepare_cohn_cadd import write_json

home=Path.home()
report={"scope":"Saved metadata plus reconstruction of documented seed-42 chunk split; original fit file hashes were not recorded.","profiles":{}}
for profile,directory in (("screen",home/"datasets/cadd"),("clinvar",home/"datasets/cadd_pca")):
    files=sorted(directory.glob("*.parquet"))
    shuffled=files.copy()
    random.Random(42).shuffle(shuffled)
    training=shuffled[:int(.7*len(files))]
    heldout_files=[str(p) for p in training if p.name.split("_")[0] in ("chr8","chr9")]
    entry={"files":len(files),"reconstructed_training_files":len(training),
           "reconstructed_training_files_on_chromosomes_8_9":heldout_files,
           "training_only_fit_provenance":"not established by saved immutable source-file manifest"}
    if profile=="screen":
        entry["finding"]="Reconstructed training chunk selection includes held-out SCREEN chromosome data." if heldout_files else "No held-out chromosome files found in reconstruction."
    else:
        summary=json.loads((directory/"pca_summary.json").read_text())
        fields=summary["numerical_cols"]
        entry.update(features=fields,n_components=summary["n_components"],
                     forbidden_fields_present=[x for x in fields if x in ("GC","CpG","Dist2Mutation") or x.startswith(("Freq","Rare","Sngl"))],
                     finding="PCA sample and codebook fitting were not aligned to ClinVar held-out genomic blocks.")
    report["profiles"][profile]=entry
write_json(Path("legacy_cadd_audit.json"),report)
print(json.dumps(report,indent=2))
