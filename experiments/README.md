# Numerical experiments

Run these commands from the repository root.

You can also run the scripts directly, for example
`uv run experiments/eigenvalue_spreading.py`.

| Experiment | Command | Purpose and outputs |
| --- | --- | --- |
| [Eigenvalue spreading](eigenvalue_spreading.py) | `uv run -m experiments.eigenvalue_spreading` | Uses Gaussian Monte Carlo simulations to reproduce the spectral spreading of identity and heterogeneous covariance matrices in Johnstone and Paul's Figure 2. Recreates the Marchenko–Pastur comparisons in Figure 3 and adds a quarter-circle comparison for singular values at aspect ratio one. Prints spectral summaries and writes `johnstone_paul_figure2_spreading.pdf` and `johnstone_paul_figure3_mp_quarter_circle.pdf` with PNG previews. |
| [PPCA eigenvalue bias](ppca_eigenvalue_bias.py) | `uv run -m experiments.ppca_eigenvalue_bias` | Compares PCA and PPCA factor variance estimates at asset-to-observation ratios of 4 and 12. Prints bias summaries and writes [estimated versus population variances](ppca_eigenvalue_comparison.pdf) and [signed bias with Monte Carlo standard errors](ppca_eigenvalue_bias.pdf), with PNG previews. |
| [Sample eigenvalue bias](eigenvalue_bias.py) | `uv run -m experiments.eigenvalue_bias` | Simulates a ten-factor PPCA covariance with unit residual variance. Compares fixed 500 assets with fixed 500 observations at matched asset-to-observation ratios of 0.2, 0.5, 2, and 5. Plots mean sample eigenvalues against population eigenvalues at fixed observation count for ratios 0.5 and 5. Shows pointwise normal-approximation 95% Monte Carlo confidence intervals for the leading eigenvalues and the range of rank-wise residual means at population eigenvalue one. Compares residual spectra by fractional rank across all four ratios. Prints the weakest leading eigenvalue bias, residual spectrum summaries, and observed, population, and expected sample traces for the plotted ratios. The centered sample covariance divides by the observation count, so its expected trace is the population trace times `(T-1)/T`. It also reports the mean trace rescaled to the `T-1` divisor. Writes `sample_eigenvalue_bias.pdf` and `sample_bulk_spreading.pdf` with PNG previews. |
| [Population spectral gap](spectral_gap.py) | `uv run -m experiments.spectral_gap` | Shows how the population spectral gap and leading eigenvalues grow as assets are added to a three-factor universe, with scree plots comparing 10, 250, and 1,000 assets. Prints numerical summaries and writes `population_spectral_gap.pdf`, a PNG preview, the standalone `population_scree.pdf` and `normalized_spikes.pdf`, and `spectral_gap_table.csv`. |

The PPCA experiment follows the setup of Figure 7.2 in Chapter 7 of
Giuseppe A. Paleologo's *The Elements of Quantitative Investing*. It runs 50
Gaussian trials for each of two universes (1,000 and 3,000 assets), each with
250 observations, 10 factor volatilities from 1 to 10, and unit residual variance.
PCA uses the leading sample covariance eigenvalues as factor variance estimates.
PPCA subtracts the mean of the remaining sample eigenvalues, including zeros.
[Publisher's book page](https://www.wiley.com/en-us/The%2BElements%2Bof%2BQuantitative%2BInvesting-p-9781394265466)

Figures use the shared Matplotlib theme in `plotting.py`, with Computer Modern
text and math, a white background, and a muted palette. The theme uses fonts
bundled with Matplotlib and requires no LaTeX installation.
