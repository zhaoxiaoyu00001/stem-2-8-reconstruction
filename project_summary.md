# Inferring a 2D material’s three-dimensional structure from one STEM image
**Microscopy Hackathon 3 · Task 2.8 · Local validation study**

## What can one view tell us?

A periodic array of bright spots reveals projected atomic columns. A single bright column can contain several atoms, and a weak neighbor can disappear into a heavy atom’s scattering tail. Even an exact projection cannot generally tell us which layer is above another. We therefore generate several physically plausible crystals for a given image and evaluate the evidence for each one.

Our main experiment assumes a known reduced chemical formula. This supplies ratios, not the number of atoms per cell. Competition permission to use this information is unconfirmed. Our numerical results do not apply to the image-only control.

## Reconstruction

We use a 256 × 256 grayscale image, a calibrated 0.05 Å pixel spacing and a mixed Gaussian–Lorentzian probe. Periodic copies and weighted columns predict the image. We retain competing lattices from Fourier and real-space evidence. If multiple sites scatter alike, the image may repeat over a smaller area than the chemical unit cell. Integer cell expansions and training-derived prototypes propose alternative cells. Residual peaks and symmetry-related positions provide candidates for missed weak columns.

A Wyckoff orbit ties symmetry-related atoms to a small number of free coordinates. We transfer candidate orbits from a training library, check stoichiometry and fit in-plane geometry. The B3 physical selector supplies a baseline structure. In the H3 variant, an Extra Trees model estimates slab thickness and vacuum spacing. We scale the relative layer heights and add the estimated gap to obtain the cell height. These vertical coordinates are inferred from structural priors. Our image model does not directly measure them.

## Evidence from 473 held-out validation images

We separated 3,155 labeled examples into 2,209 training, 473 validation and 473 reserved internal examples by reduced formula. We report a local proxy, with one global cell alignment and a one-to-one assignment between atoms of the same element. The final competition evaluator has not been confirmed.

| Measurement | B3 | B3 plus H3 |
|---|---:|---:|
| Original lattice a MAE | 0.199 Å | 0.199 Å |
| Lattice c MAE | 0.615 Å | 0.253 Å |
| Mean Cartesian RMSD over 458 alignable cases | 0.510 Å | 0.435 Å |
| Strict match and RMSD below 0.1 Å | 130/473 | 200/473 |

The original-axis lattice a error is below the 0.3 Å numerical target locally. H3 recovered 95 threshold successes and lost 25. All 473 outputs were structurally well formed. Fifteen lacked a valid correspondence. Among 458 alignable structures, the median error was 0.124 Å and the atom-pooled RMSD was 0.774 Å. Restricting analysis to the 266 strict matches lowers the mean to 0.069 Å. That selection excludes large errors and cannot establish performance on all images.

## Next decision

For the 79 cases with errors between 0.1 and 0.2 Å, the main candidate bank already contained 59 strict successes. Among the 79 cases above 1 Å, 71 showed layer-order inversions after alignment. Ranking must consider both the likelihood of obtaining an alignment and the magnitude of coordinate error. The most informative future experiment would test whether additional views or height-sensitive measurements distinguish competing layer orders.
