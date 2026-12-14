# Site sizes: identifiers, counts and provenance

The model's sites are sized by public-school membership in 2019–20. This folder holds the ten county identifiers and
counts together with where they came from (third pre-submission review, 13 December 2026).

- `county_sizes.csv`: the ten counties in the order of the model's list (position 0 is the single site of the
  one-site task and the first county of the ten-county task; a county's place in the list fixes its seasonal timing in
  the network regimes), with the county FIPS code, the 2019–20 public-school membership and the number of schools
  summed. The memberships are the vector frozen in `src/voa/data/registered_designs.json`
  (`tasks/allocation/scenario_design/populations`), in the same order; they sum to 361,144 over 510 schools.
- `county_sizes_manifest.json`: a copy of the structural-input manifest from the wider project
  (`02_Research_Workspace/data/processed/nc_structural_2019/manifest.json` in the handover, SHA-256
  `3d4ded263b7a18da84af567b16740c4239fd1ccfa9f45173ac5003ed58a5d0ec`), which records the sources, their checksums, the
  transformations and the invariant checks. The counts were taken from that folder's `case_inputs.json` (SHA-256
  `39c278bb827f91aacbaf775f0ed2fcb8ab15c0dc90d4db461403607a09941e11`).

## Sources

- NCES Common Core of Data (CCD) 2019–20 public-school directory, `ccd_sch_029_1920_w_1a_082120.zip`
  (https://nces.ed.gov/ccd/Data/zip/ccd_sch_029_1920_w_1a_082120.zip).
- NCES CCD 2019–20 membership, long format, `ccd_SCH_052_1920_l_1a_082120.zip`
  (https://nces.ed.gov/ccd/Data/zip/ccd_SCH_052_1920_l_1a_082120.zip).
- NCES EDGE 2019–20 public-school geocodes, `EDGE_GEOCODE_PUBLICSCH_1920.zip`
  (https://nces.ed.gov/programs/edge/data/EDGE_GEOCODE_PUBLICSCH_1920.zip).

The checksums of the extracted members are in the manifest.

## Extraction

1. The CCD directory is filtered to North Carolina (ST/FIPST = NC/37), keeping unique NCESSCH school IDs (2,725).
2. Each school's county is its five-digit EDGE county code, joined on NCESSCH; no county is inferred from an address
   or ZIP code. Every school with membership is in the directory and geocoded.
3. Membership is the CCD row with TOTAL_INDICATOR = "Education Unit Total" (2,664 North Carolina rows); detailed
   race, sex and grade rows are ignored.
4. A blank education-unit total stops the extraction unless its DMS_FLAG is "Not reported", in which case the school
   is excluded and its enrollment is not imputed. Four North Carolina schools were excluded this way
   (370035503306, 370126003130, 370268002196, 370393002049), two of them in the ten counties (370035503306 and
   370126003130), so those counties' sizes omit them.
5. Membership is summed by county for the ten counties.

## What the counts are and are not

The counts set the sites' population sizes only. The epidemic designs, the network regimes that couple the counties
and every transmission path are synthetic (Section 3 of the manuscript). The wider project also built a commuting
proxy between these counties from Census LODES (recorded in the same manifest); this manuscript does not use it.
