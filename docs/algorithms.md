# SynthForge Generative & Evaluation Algorithms

## 1. Gaussian Copula Generator
1. **Marginal Estimation:** Continuous/discrete columns use empirical cumulative distribution functions with randomized tie-breaking for discrete values; categorical columns map frequency intervals onto $[0, 1]$.
2. **Probability Integral Transform (PIT) & Latent Mapping:** $u_j = F_j(x_j) \in (\varepsilon, 1 - \varepsilon)$ is transformed via inverse standard normal CDF $z_j = \Phi^{-1}(u_j)$.
3. **Positive Definite Correlation Estimation:** Sample Pearson correlation of latent $Z$ is shrunk toward $I$ ($\Sigma_{\text{shrunk}} = (1-\alpha)R + \alpha I$) and projected onto the positive definite cone via eigenvalue clipping ($\lambda_i \ge 10^{-6}$) with unit-diagonal rescaling.
4. **Cholesky Sampling & Inverse Marginals:** $Z_{\text{syn}} = \mathcal{E} L^\top$, $U_{\text{syn}} = \Phi(Z_{\text{syn}})$, followed by linear quantile interpolation for continuous/datetime features and cumulative interval lookup for categories.

## 2. Tabular Variational Autoencoder (VAE / CVAE)
- **Architecture:** LayerNorm + SiLU + Dropout MLP encoder mapping $(x, c) \mapsto (\mu, \log\sigma^2)$, reparameterization $z = \mu + \epsilon \odot \exp(0.5\log\sigma^2)$, and decoder mapping $(z, c)$ to mixed-type output heads.
- **Loss:** Mean-squared error across numeric/datetime/ordinal slices, cross-entropy across one-hot categorical logit slices, binary cross-entropy across missingness indicators, plus $\beta$-weighted KL divergence with linear warmup.

## 3. Tabular Generative Adversarial Network (WGAN-GP / BCE / CGAN)
- **Architecture:** Generator with BatchNorm1d + LeakyReLU and Gumbel-Softmax (`tau=0.6`) differentiable relaxation for one-hot categorical blocks; Critic/Discriminator with LeakyReLU + Dropout.
- **Optimization:** Configurable critic-to-generator step ratio and gradient penalty $\lambda \mathbb{E}[(\|\nabla_{\hat{x}} D(\hat{x})\|_2 - 1)^2]$ on interpolated samples $\hat{x}$.

## 4. Evaluation Metrics
- **Univariate:** Kolmogorov-Smirnov (KS) statistic, Wasserstein-1 distance, Jensen-Shannon divergence (JSD), quantile MAE, and categorical Total Variation Distance (TVD).
- **Multivariate:** Pearson/Spearman correlation MAE, Correlation Matrix Distance (CMD), binned Mutual Information difference, and RBF-kernel Maximum Mean Discrepancy (MMD).
- **Memorization & Privacy Risk:** Gower-normalized mixed-type Distance to Closest Record (DCR), Nearest-Neighbor Distance Ratio (NNDR = $d_1 / d_2$), train-vs-holdout proximity ratio, aggregate MIA distance AUC, and rare-category exact reproduction rate.
