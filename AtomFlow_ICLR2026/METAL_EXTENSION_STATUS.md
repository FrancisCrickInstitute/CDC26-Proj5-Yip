# Metal Extension: Current Progress

Updated: 12 November 2026

| Component | Current progress |
|---|---|
| Input preparation | Supports SMILES and prepared SDF/MOL2. PDB/mmCIF references require atom mapping and annotations. |
| Metal features | Added element, formal charge, oxidation state, coordination and cis/trans features. |
| Protein-metal coordination | Added an auxiliary neural head to reconstruct donor atoms and support coordination training. |
| Training and evaluation | Implemented training, checkpoint saving/loading, geometry evaluation and recovery tests. Training stability remains unresolved. |
| Code validation | All 47 software tests passed; several mapping, loss and checkpoint issues were fixed. |
| Dataset | Tested with synthetic examples only. Experimental-data training has not started. |

The latest reviewed implementation is in the staging copy; its code changes have not yet been synchronized into the Desktop GitHub checkout. Passing software tests does not establish binding or generalization.
