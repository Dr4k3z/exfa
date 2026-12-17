\begin{algorithm}[H]
\caption{Marchenko--Pastur Bulk Fitting}
\label{alg:mp-bulk-fitting}
\begin{algorithmic}[1]
    \Require Ordered sample eigenvalues
        $\lambda_1 \geq \cdots \geq \lambda_N$,
        aspect ratio $\gamma$,
        quantile bounds $0 < p_l < p_u < 1$
    \Ensure Estimated residual variance $\widehat{\sigma}^2$

    \State $r \gets \#\{j : \lambda_j > 0\}$

    \State Let $F_{\mathrm{MP},\gamma}^{+}$ denote the
        CDF of the MP distribution conditional on
        strictly positive eigenvalues

    \For{$j = 1,\ldots,r$}
        \State $p_j \gets 1-\dfrac{j-1/2}{r}$
        \State $q_j \gets
            (F_{\mathrm{MP},\gamma}^{+})^{-1}(p_j)$
    \EndFor

    \State $\mathcal{J} \gets
        \{j : p_l \leq p_j \leq p_u\}$

    \State $\widehat{\sigma}^2 \gets
        \dfrac{
            \sum_{j \in \mathcal{J}} q_j \lambda_j
        }{
            \sum_{j \in \mathcal{J}} q_j^2
        }$

    \State \Return $\widehat{\sigma}^2$
\end{algorithmic}
\end{algorithm}

\begin{algorithm}[H]
\caption{Heterogeneous RMT Factor Estimator}
\label{alg:heterogeneous-rmt}
\begin{algorithmic}[1]
    \Require Return matrix $X \in \mathbb{R}^{N \times T}$,
        significance level $\alpha$,
        variance floor $\delta > 0$,
        damping parameter $\omega \in (0,1]$,
        tolerance $\epsilon > 0$,
        maximum iterations $J_{\max}$
    \Ensure Estimated number of factors $\widehat{k}_0$,
        loading matrix $\widehat{B}$,
        residual covariance $\widehat{D}$,
        covariance estimator $\widehat{\Omega}_r$

    \Statex
    \Statex \Comment{Initialization}

    \State $\widehat{\boldsymbol{\alpha}} \gets
        \dfrac{1}{T}X\mathbf{1}_T$

    \State $X \gets
        X-\widehat{\boldsymbol{\alpha}}\mathbf{1}_T^\top$

    \State $S \gets \dfrac{1}{T}XX^\top$

    \State $D^{(0)} \gets \mathcal{P}_\delta(S)$

    \For{$j=0,\ldots,J_{\max}-1$}

        \Statex
        \Statex \Comment{Residual whitening}

        \State $Y^{(j)} \gets
            (D^{(j)})^{-1/2}X$

        \Statex
        \Statex \Comment{Systematic component estimation}

        \State $(k^{(j)},B_y^{(j)},L_y^{(j)})
            \gets \Call{RMTFactorEstimation}
                {Y^{(j)},\alpha}$

        \State $B^{(j)} \gets
            (D^{(j)})^{1/2}B_y^{(j)}$

        \State $L^{(j)} \gets
            B^{(j)}(B^{(j)})^\top$

        \Statex
        \Statex \Comment{Residual covariance update}

        \State $R^{(j)} \gets S-L^{(j)}$

        \State $\widetilde{D}^{(j+1)}
            \gets \mathcal{P}_\delta(R^{(j)})$

        \State $D^{(j+1)} \gets
            (1-\omega)D^{(j)}
            +\omega\widetilde{D}^{(j+1)}$

        \Statex
        \Statex \Comment{Stopping criterion}

        \If{$
            \dfrac{
                \Vert D^{(j+1)}-D^{(j)}\Vert_F
            }{
                \Vert D^{(j)}\Vert_F
            } < \epsilon
        $}
            \State \textbf{break}
        \EndIf

    \EndFor

    \Statex
    \Statex \Comment{Final estimation}

    \State $\widehat{D} \gets D^{(j+1)}$

    \State $Y \gets \widehat{D}^{-1/2}X$

    \State $(\widehat{k}_0,\widehat{B}_y,\widehat{L}_y)
        \gets \Call{RMTFactorEstimation}{Y,\alpha}$

    \State $\widehat{B} \gets
        \widehat{D}^{1/2}\widehat{B}_y$

    \State $\widehat{\Omega}_r \gets
        \widehat{B}\widehat{B}^\top+\widehat{D}$

    \State \Return
        $\widehat{k}_0,\widehat{B},
         \widehat{D},\widehat{\Omega}_r$

\end{algorithmic}
\end{algorithm}

\begin{algorithm}[H]
\caption{Generalized RMT Factor Estimator}
\label{alg:generalized-rmt}
\begin{algorithmic}[1]
    \Require Return matrix $X \in \mathbb{R}^{N \times T}$,
        residual regularization operator $\mathcal{R}_\theta$,
        significance level $\alpha$,
        damping parameter $\omega \in (0,1]$,
        tolerance $\epsilon > 0$,
        maximum iterations $J_{\max}$
    \Ensure Estimated number of factors $\widehat{k}_0$,
        loading matrix $\widehat{B}$,
        residual covariance $\widehat{\Omega}_\varepsilon$,
        covariance estimator $\widehat{\Omega}_r$

    \Statex
    \Statex \Comment{Initialization}

    \State $\widehat{\boldsymbol{\alpha}} \gets
        \dfrac{1}{T}X\mathbf{1}_T$

    \State $X \gets
        X-\widehat{\boldsymbol{\alpha}}\mathbf{1}_T^\top$

    \State $S \gets \dfrac{1}{T}XX^\top$

    \State $\Omega_\varepsilon^{(0)} \gets
        \mathcal{R}_\theta(S)$

    \For{$j=0,\ldots,J_{\max}-1$}

        \Statex
        \Statex \Comment{Residual whitening}

        \State $Y^{(j)} \gets
            (\Omega_\varepsilon^{(j)})^{-1/2}X$

        \Statex
        \Statex \Comment{Systematic component estimation}

        \State $(k^{(j)},B_y^{(j)},L_y^{(j)})
            \gets \Call{RMTFactorEstimation}
                {Y^{(j)},\alpha}$

        \State $B^{(j)} \gets
            (\Omega_\varepsilon^{(j)})^{1/2}B_y^{(j)}$

        \State $L^{(j)} \gets
            B^{(j)}(B^{(j)})^\top$

        \Statex
        \Statex \Comment{Residual covariance regularization}

        \State $R^{(j)} \gets S-L^{(j)}$

        \State $\widetilde{\Omega}_\varepsilon^{(j+1)}
            \gets \mathcal{R}_\theta(R^{(j)})$

        \State $\Omega_\varepsilon^{(j+1)} \gets
            (1-\omega)\Omega_\varepsilon^{(j)}
            +\omega\widetilde{\Omega}_\varepsilon^{(j+1)}$

        \Statex
        \Statex \Comment{Stopping criterion}

        \If{$
            \dfrac{
                \Vert\Omega_\varepsilon^{(j+1)}
                    -\Omega_\varepsilon^{(j)}\Vert_F
            }{
                \Vert\Omega_\varepsilon^{(j)}\Vert_F
            } < \epsilon
        $}
            \State \textbf{break}
        \EndIf

    \EndFor

    \Statex
    \Statex \Comment{Final estimation}

    \State $\widehat{\Omega}_\varepsilon
        \gets \Omega_\varepsilon^{(j+1)}$

    \State $Y \gets
        \widehat{\Omega}_\varepsilon^{-1/2}X$

    \State $(\widehat{k}_0,\widehat{B}_y,\widehat{L}_y)
        \gets \Call{RMTFactorEstimation}{Y,\alpha}$

    \State $\widehat{B} \gets
        \widehat{\Omega}_\varepsilon^{1/2}
        \widehat{B}_y$

    \State $\widehat{\Omega}_r \gets
        \widehat{B}\widehat{B}^\top
        +\widehat{\Omega}_\varepsilon$

    \State \Return
        $\widehat{k}_0,\widehat{B},
        \widehat{\Omega}_\varepsilon,
        \widehat{\Omega}_r$

\end{algorithmic}
\end{algorithm}