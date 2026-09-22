# Synthetic example

`synthetic.h5ad` contains six curved spatial bands generated with `HGB_ST.train.make_synthetic_data(seed=42, n_spots=600, n_genes=120)`. Gene counts are drawn from domain-specific Poisson rates with per-observation multiplicative variation. Coordinates include a small amount of Gaussian noise.

This is a software example, not measured tissue data. `ground` stores the generating domain and is used only to evaluate the inferred partition. The fixture and its generator are distributed with HGB-ST under the MIT licence.
