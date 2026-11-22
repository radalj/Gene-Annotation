"""Call the unmodified upstream Hydra entry point with a logging-only callback."""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(os.environ["PAPER_RUN"]) / "upstream"))
import train
from src.utils import registry

registry.callbacks["paper_audit"] = "paper_audit.PaperAudit"
train.main()
