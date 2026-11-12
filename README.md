# Project5

Notes from discussion on Wednesday


## Modules needed

1. Data cleaning module
2. Feature extraction module
3. Model module
4. Testing module



## Issue 1 - Data sanitisation tasks

Bottleneck - converting organometalic ligands into SMILES - SMILES is out

Determine options to replace SMILES

	- PDB + HETATM + CONECT records
	- xyz forat - but misses atom connectivity
	- .mol2 - looks promising has xyz + bond info


Data cleaning / conversion

	- Have PDBs (gzipped)
	- Need converter format between file formats
	- PDB is a mess - will need to account for sources
	





