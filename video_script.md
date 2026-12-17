# Two-minute presentation · Task 2.8

### 0–20 s · Show one simulated image beside two possible stacks

Can we recover a complete crystal from a single STEM image? The bright spots look like atoms. But several atoms can share one spot, and reversing the order of layers may leave the projection unchanged.

### 20–45 s · Animate the proposed lattice outlines and residual

We start by finding several plausible repeating cells. Sometimes the brightness repeats more often than the chemical structure. We expand the candidate cells and simulate each image with a calibrated probe. Residuals help us locate weak columns near stronger neighbors.

### 45–70 s · Show an orbit and a side view

We use training structures to propose crystal prototypes. Symmetry ties related sites together, reducing the number of coordinates to estimate. In our main experiment we assume a reduced formula is available. A tree ensemble estimates thickness and vacuum spacing. These heights come from structural priors, so they remain uncertain.

### 70–100 s · Show the validation table with denominators

On 473 validation images, the original lattice a error averaged zero point two angstroms, below the local numerical target. Height correction increased our strict precision count from 130 to 200 images. The mean error among 266 strict matches was only zero point zero six nine angstroms. But among 458 alignable cases, it rose to zero point four three five. Fifteen cases could not be aligned.

### 100–120 s · Show a failure and the batch output

Our largest errors often involve layer order. The pipeline exports lattice vectors, elements, and fractional coordinates and checks each submission record. Our next step is to rank candidates by both alignment risk and coordinate accuracy. All numbers shown are local validation results.
