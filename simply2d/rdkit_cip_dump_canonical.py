"""rdkit_cip_dump.py with --aromaticity canonical (featurize the RDKit
canonical SMILES, map back to the input atoms), as a featurizer path the gate
and the store builder can call with their fixed argument list."""
import sys

import rdkit_cip_dump

if __name__ == "__main__":
    sys.argv += ["--aromaticity", "canonical"]
    rdkit_cip_dump.main()
