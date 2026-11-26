# Third-party software and data

The reproduction adapters are distributed under GPL-3.0. Upstream source code
is downloaded separately at the exact commits and file hashes in
`configs/upstream.json`. It is excluded from Git history. ACANet is GPL-3.0;
GraphCliff is MIT. Their license files and attribution remain with the fetched
sources. The headless compatibility modules only replace unused plotting imports
and implement ordinary Levenshtein distance; they do not modify training math.

Sources:

- ACANet: https://github.com/shenwanxiang/ACANet
  DOI: https://doi.org/10.1038/s41467-026-75713-2
- GraphCliff: https://github.com/dmis-lab/GraphCliff
  DOI: https://doi.org/10.1145/3770855.3818898
- MoleculeACE: https://github.com/molML/MoleculeACE
  DOI: https://doi.org/10.1021/acs.jcim.2c01073
  Correction: https://doi.org/10.1021/acs.jcim.3c01576
  Benchmark input bytes are frozen from GraphCliff's `benchmark_data` directory.
  The source hashes are checked separately from the correction's publication.
- ChEMBL data retain their upstream CC BY-SA 3.0 terms:
  https://chembl.gitbook.io/chembl-interface-documentation/about
- BindingDB: https://www.bindingdb.org/
  DOI: https://doi.org/10.1093/nar/gkae1075
  Only the two curated endpoint subsets are included, not the database dump.
  Data source and reuse terms remain those of BindingDB and the original data.
- The invariant feature mask is a matched-backbone control inspired by RIGR,
  not an implementation of the complete RIGR system:
  https://doi.org/10.1021/acs.jcim.5c00495

The software license does not replace upstream dataset terms.
