"""Use the existing integer/Tolk pipeline with geometry codes active for both banks."""

from prepare import HERE
from integer import export
from stage import stage
import sys

if __name__ == "__main__":
    if len(sys.argv) > 1:
        tag = sys.argv[1]
        export(HERE / f"net{tag}1.pt", HERE / "model.bin", first=HERE / f"net{tag}0.pt")
    stage(HERE, both_styles=True)
