import numpy as np
import torch
from torch.func import vmap, grad_and_value
from scipy.sparse import coo_matrix, diags
from fgp.interpolate import fd_interpolate_cuts
from fgp.gbp import FactorGP

_DATA_FACTOR_JITTER = 1e-8
_NODE0_PRIOR_LAM = 1e-10

def build_fgp_full(inducing_xs, train_xs, train_zs, kappa_sq,
                   h, noise_var=0.01):
    """Builds a fully connected 4-grid factor graph

    Args:
        inducing_xs (np.array) : (n,d) array of inducing point locations (grid nodes)
        train_xs (np.array)    : (m,d) array of training data locations
        train_zs (np.array)    : (m,1) array of training data/observations
        kappa_sq (float)       : inverse 'lengthscale' of the approximated Matern kernel
        h (float)              : grid spacing
        noise_var (float)      : measurement noise variance

    Returns:
        fgp (FactorGP)         : Factor GP object
    """
    edges, nx, ny = build_candidate_edges(inducing_xs)
    d = 2
    a = kappa_sq * h**2 + 2 * d
    fgp = FactorGP(h=h)
    factor_id = 0

    for i, x in enumerate(inducing_xs):
        fgp.add_var_node(i, x,
                         prior_eta=np.zeros((1,1)) if i == 0 else None,
                         prior_lam=np.array([[1e-10]]) if i == 0 else None
                         )

    for (i, j) in edges:
        lam = np.array([[a/(2**d), -1.], [-1., a/(2**d)]]) / h**2
        fgp.add_gp_factor(factor_id,
                          np.zeros((2,1)),
                          lam,
                          [i, j]
                          )
        factor_id += 1

    for i, tx in enumerate(train_xs):
        x_obs = tx.reshape(1, -1)
        W_sp  = fd_interpolate_cuts(x_obs,
                                    np.array([nx, ny]),
                                    h,
                                    edges,
                                    edges
                                    )
        fgp.add_data_factor(z=train_zs[i],
                            x=x_obs,
                            adj_list=W_sp.indices,
                            jac=W_sp.data.reshape(-1, 1),
                            msmt_cov=noise_var
                            )
        factor_id += 1
    return fgp

def build_fgp_from_pi(inducing_xs, train_xs, train_zs, kappa_sq, grid_size,
                      h, edges, pi_mean, threshold=0.5, noise_var=0.01,
                      node_prior_lam=1.0):
    """Build FactorGP keeping only edges where probability of inclusion >= threshold.

    Args:
        inducing_xs (np.array) : (n,d) array of inducing point locations (grid nodes)
        train_xs (np.array)    : (m,d) array of training data locations
        train_zs (np.array)    : (m,1) array of training data/observations
        kappa_sq (float)       : inverse 'lengthscale' of the approximated Matern kernel
        grid_size (list)       : [nx, ny, (nz)] grid size in each direction/dim
        h (float)              : grid spacing
        edges (list)           : list of tuples describing all possible edges in graph
        pi_mean (np.array)     : array of edge probabilities ordered according to edges
        threshold (float)      : the threshold for edge inclusion
        noise_var (float)      : measurement noise variance
        node_prior_lam (float) : diagonal prior precision on each variable node in
                                 normalised z-space. Default 1.0 (prior std = 1σ),
                                 which prevents extreme predictions at under-sampled
                                 nodes while being dominated by data in observed regions.

    Returns:
        fgp (FactorGP)         : Factor GP object
    """
    nx = grid_size[0]
    ny = grid_size[1]
    d  = len(grid_size)
    n_nodes = len(inducing_xs)
    pi_mean = np.asarray(pi_mean)

    keep = pi_mean >= threshold
    ei   = np.fromiter((e[0] for e in edges), dtype=np.int64, count=len(edges))
    ej   = np.fromiter((e[1] for e in edges), dtype=np.int64, count=len(edges))

    a      = np.asarray(kappa_sq, dtype=np.float64) * h**2 + 2 * d
    diag_c = (a / (2**d)) / h**2
    off_c  = 1.0 / h**2

    ki, kj, kd = ei[keep], ej[keep], diag_c[keep]
    n_keep     = ki.size

    rows = np.concatenate([ki, kj, ki, kj, [0]])
    cols = np.concatenate([ki, kj, kj, ki, [0]])
    vals = np.concatenate([kd, kd,
                           np.full(n_keep, -off_c), np.full(n_keep, -off_c),
                           [_NODE0_PRIOR_LAM]])
    lam = coo_matrix((vals, (rows, cols)),
                     shape=(n_nodes, n_nodes)).tocsr()

    n_obs = len(train_xs)
    noise_per_obs = np.broadcast_to(
        np.asarray(noise_var, dtype=np.float64).ravel(), (n_obs,))

    edges_after = [edges[i] for i in range(len(edges)) if pi_mean[i] > threshold]

    eta = np.zeros((n_nodes, 1))
    if n_obs:
        W = fd_interpolate_cuts(np.asarray(train_xs), [nx, ny], h,
                                edges, edges_after).tocsr()
        inv_noise = diags(1.0 / noise_per_obs)
        lam = lam + (W.T @ inv_noise @ W)
        eta = np.asarray(W.T @ (np.asarray(train_zs).reshape(-1, 1)
                                / noise_per_obs[:, None]))

        touch = np.bincount(W.indices, minlength=n_nodes)
        lam   = lam + diags(_DATA_FACTOR_JITTER * touch)

    prior_lam_diag    = np.zeros(n_nodes)
    prior_lam_diag[0] = _NODE0_PRIOR_LAM

    fgp = FactorGP(h=h)
    fgp.init_from_canonical(inducing_xs, eta, lam, prior_lam_diag)
    return fgp

def build_candidate_edges(inducing_xs):
    """
    Builds all candidate edges, assuming a 4-connected grid

    Args:
        inducing_xs (np.array) : (n,d) array of inducing point locations (grid nodes)

    Returns:
        edges (list)           : list of all edges as tuples (i,j) if connecting node i to j
        nx (int)               : grid size in x
        ny (int)               : grid size in y

    """
    x_axis = np.unique(inducing_xs[:, 0])
    y_axis = np.unique(inducing_xs[:, 1])
    nx, ny = len(x_axis), len(y_axis)

    def flat(ix, iy):
        return iy * nx + ix

    edges = []
    for iy in range(ny):
        for ix in range(nx - 1):
            edges.append((flat(ix, iy), flat(ix + 1, iy)))   # horizontal
    for iy in range(ny - 1):
        for ix in range(nx):
            edges.append((flat(ix, iy), flat(ix, iy + 1)))   # vertical

    return edges, nx, ny

def build_Lambda(edges, pi, kappa_sq, n_nodes, h, d=2):
    """
    Assembles the relaxed GMRF precision matrix given edge inclusion probabilites
    (soft Lambda)

    Exactly matches matern_approx_uncorrelated at probability=1:
        Q_ii = sum_{e incident to i} pi_e * a/(2^d * h^2)
        Q_ij = -pi_e / h^2
    where a = kappa_sq * h^2 + 2*d.

    Args:
        edges (list)              : list of tuples of all candidate edges
        particles (torch array)   : array of edge inclusion probabilities, ordered according to edges
        n_nodes (int)             : number of nodes in the graph
        h (float)                 : grid spacing
        d (int)                   : grid dimension

    Returns:
        Lambda (np.array) : the precision matrix with entries weighted by edge probabilites

    """
    E=len(edges)
    # a      = kappa_sq * h**2 + 2 * d
    # diag_c = (a / (2**d)) / h**2    # diagonal contribution per edge, matches prior_lam
    # off_c  = 1.0 / h**2             # off-diagonal magnitude
    dtype, device = pi.dtype, pi.device

    ei = torch.tensor([e[0] for e in edges], dtype=torch.long, device=device)
    ej = torch.tensor([e[1] for e in edges], dtype=torch.long, device=device)

    a      = kappa_sq * h**2 + 2 * d    # (E,)
    diag_c = (a / (2**d)) / h**2        # (E,)
    off_c  = 1.0 / h**2

    # Four contributions per edge: (i,i), (j,j), (i,j), (j,i).
    # scatter_add into a flat buffer avoids in-place indexed assignment,
    # which is incompatible with vmap.
    rows = torch.cat([ei, ej, ei, ej])
    cols = torch.cat([ei, ej, ej, ei])
    vals = torch.cat([pi * diag_c, pi * diag_c, -pi * off_c, -pi * off_c])

    flat   = torch.zeros(n_nodes * n_nodes, dtype=dtype, device=device)
    flat   = flat.scatter_add(0, rows * n_nodes + cols, vals)
    Lambda = flat.reshape(n_nodes, n_nodes)
    Lambda = Lambda + torch.eye(n_nodes, dtype=dtype, device=device) * 1e-6
    return Lambda

def gmrf_log_marginal_likelihood(Lambda, W, z, noise_var=0.01):
    """ Calculates the log marginal likelihood log p(D|G) given the
    GMRF/factor GP model.

    Args:
        Lambda (torch tensor) : the precision matrix of the GMRF
        W (torch tensor)      : the interpolation matrix for training data z
        z (torch tensor)      : training data/observations
        noise_var             : measurement noise variance. A scalar applies one
                                variance to every observation; an (M,) tensor
                                gives each observation its own.

    Returns:
        log p(D|G) (see latex note eqn 24 for exact form)
    """
    M = W.shape[0]

    noise_t = torch.as_tensor(noise_var, dtype=Lambda.dtype, device=Lambda.device)
    noise_diag = (noise_t * torch.ones(M, dtype=Lambda.dtype, device=Lambda.device)
                  if noise_t.ndim == 0 else noise_t)

    # cholesky_ex returns info=0 on success instead of raising, which is
    # required for per-particle failure handling inside vmap.
    L,    info_L   = torch.linalg.cholesky_ex(Lambda)
    X       = torch.cholesky_solve(W.T.contiguous(), L)
    Sigma_y = W @ X + torch.diag(noise_diag)
    L_sy, info_Lsy = torch.linalg.cholesky_ex(Sigma_y)

    log_det = 2.0 * L_sy.diagonal().log().sum()
    z_vec   = z.reshape(-1, 1)
    alpha   = torch.cholesky_solve(z_vec, L_sy)
    quad    = (z_vec * alpha).sum()
    result  = -0.5 * quad - 0.5 * log_det

    failed = (info_L != 0) | (info_Lsy != 0)
    return torch.where(failed, torch.zeros_like(result), result)

def gmrf_sufficient_stats(W, z, noise_var=0.01):
    """Precompute the data statistics the Woodbury form of the log marginal
    likelihood needs. None of these depend on the graph, so they are computed
    once per solve rather than per particle per SVGD iteration.

    Args:
        W (torch tensor)  : (M,N) interpolation matrix for training data z
        z (torch tensor)  : (M,) training data/observations
        noise_var         : scalar or (M,) measurement noise variance
    """
    M = W.shape[0]
    noise_t = torch.as_tensor(noise_var, dtype=W.dtype, device=W.device)
    noise_diag = (noise_t * torch.ones(M, dtype=W.dtype, device=W.device)
                  if noise_t.ndim == 0 else noise_t)
    inv = 1.0 / noise_diag
    Wi  = W * inv.unsqueeze(1)              # D^-1 W
    return (W.T @ Wi, Wi.T @ z, (z * inv * z).sum(),
            noise_diag.log().sum(), M)

def gmrf_log_marginal_likelihood_woodbury(Lambda, S, b, ztz, log_det_D, M):
    """
    Mathematically identical to gmrf_log_marginal_likelihood, but works in node
    space (N x N) instead of observation space (M x M).

    Args:
        Lambda (torch tensor) : the precision matrix of the GMRF
        S, b, ztz, log_det_D, M : as returned by gmrf_sufficient_stats

    Returns:
        log p(D|G)
    """
    # cholesky_ex returns info=0 on success instead of raising, which is
    # required for per-particle failure handling inside vmap.
    L_lam, info_lam = torch.linalg.cholesky_ex(Lambda)
    L_a,   info_a   = torch.linalg.cholesky_ex(Lambda + S)

    log_det = (log_det_D
               + 2.0 * L_a.diagonal().log().sum()
               - 2.0 * L_lam.diagonal().log().sum())
    b_vec   = b.reshape(-1, 1)
    alpha   = torch.cholesky_solve(b_vec, L_a)
    quad    = ztz - (b_vec * alpha).sum()
    result  = -0.5 * quad - 0.5 * log_det

    failed = (info_lam != 0) | (info_a != 0)
    return torch.where(failed, torch.zeros_like(result), result)

def log_posterior(particle, edges, n_nodes, h,
                  z, W_t, noise_var, log_p1, log_p0,
                  log_kappa_mean, log_kappa_std, stats=None):
    """ Calculates the log posterior log p(G|D) given the Bernoulli prior
    and the GMRF.

    Args:
        particle (torch tensor)  : SVGD particle, array of logits per edge
        edges (list)             : list of tuples describing candidate edge set
        n_nodes (int)            : number of nodes in graph
        h (float)                : grid spacing
        z (torch tensor)         : training data/observations
        W_t (torch tensor)       : training data to inducing grid interpolation matrix
        noise_var (float)        : measurement noise variance
        log_p1 (torch tensor)    : Bernoulli prior log probability of inclusion
        log_p0 (torch tensor)    : Bernoulli prior log probability of exclusion (1-log_p1)
        stats (tuple)            : optional precomputed (S, b, ztz, log_det_D, M) from
                                   gmrf_sufficient_stats.

    Returns:
        log_p (torch tensor)   : log p(G|D) = log p(D|G) + log p(G)
    """
    E = len(edges)
    pi = particle[:E]
    log_kappa_sq = particle[E:]
    kappa_sq = torch.exp(log_kappa_sq)

    Lambda = build_Lambda(edges, pi, kappa_sq, n_nodes, h)
    if stats is None:
        log_ml = gmrf_log_marginal_likelihood(Lambda, W_t, z, noise_var)
    else:
        log_ml = gmrf_log_marginal_likelihood_woodbury(Lambda, *stats)

    # Bernoulli prior: spike
    log_pr_spike = (pi * log_p1 + (1 - pi) * log_p0)

    # Log normal prior: slab
    log_pr_slab = -0.5 * ((log_kappa_sq - log_kappa_mean) ** 2 / log_kappa_std**2)
    log_pr_slab -= torch.log(log_kappa_std * torch.sqrt(torch.tensor(2 * np.pi)))

    log_prior = (log_pr_spike + log_pr_slab).sum()

    return log_ml + log_prior

def svgd_phi(particles, log_p_grads):
    r"""
    Calculates the SVGD optimal vector field $\phi$, uses exponential kernel

    Args:
        particles (torch.tensor)   : the SVGD particles/ edge inclusion logits
        log_p_grads (torch.tensor) : gradient of log p(G|D) w.r.t. particles

    Returns:
        phi (torch.tensor) : the SVGD optimal perturbation direction
    """
    K = particles.shape[0] #(K=n_particles, E=n_edges)
    with torch.no_grad():
        # broadcasting to calculate pairwise diff
        diff   = particles[:,None,:] - particles[None,:,:]        # (K, K, E)
        d2     = (diff ** 2).sum(dim=2)                           # (K, K)
        # rbf kernel
        med2   = torch.median(d2)
        h2     = torch.clamp(med2 / torch.log(torch.tensor(K + 1.0)),
                             min=0.1)
        K_mat  = torch.exp(-d2 / h2)                             # (K, K)
        grad_K = -2.0 * diff / h2 * K_mat.unsqueeze(2)           # (K, K, E)
        # first term of SVGD vector field pushes to density, k(G, \cdot)\nabla_G log_p(G|D)
        drive   = torch.einsum('li,le->ie', K_mat, log_p_grads) / K
        # second term pushes particles apart, \nabda_G k(G, \cdot)
        repulse = grad_K.sum(dim=0) / K
    return drive + repulse, K_mat

def learn_graph_structure(inducing_xs, train_xs, train_zs, h,
                           noise_var=0.01,
                           n_particles=30,
                           n_iter=300,
                           lr=0.05,
                           logit_init=0.1,
                           logit_std = 0.1,
                           log_kappa_mean=1.0,
                           log_kappa_std=1.0,
                           tau_init=1.0,
                           tau_min=0.1,
                           tau_anneal=0.02,
                           threshold=0.5,
                           snapshot_every=20,
                           verbose=True,
                           device = 'cpu',
                           woodbury=None):
                           learn_noise=True,
                           noise_lr=0.05,
                           noise_warmup_iters=20,
                           noise_update_every=1,
                           noise_prior_std=2.0,
                           noise_extra_iters=500):
    """
    Runs SVGD to learn the posterior p(G|D) over all edges, and (optionally)
    learns the measurement noise variance via a gradient step on the same marginal likelihood.
    Graph learning and noise variance learning are interleaved in an EM-like fashion.

    The model is:
        log p(G|D) = log p(D|G) + log p(G)
        log p(G)   = sum_e [ e_ij * log pi + (1-e_ij) * log(1-pi) ]
                     independent multi-var Bernoulli prior, sum over all edges
        log p(D|G) comes from the GMRF model

    Args:
        inducing_xs (np.array) : (n,d) array of inducing point locations (grid nodes)
        train_xs (np.array)    : (m,d) array of training data locations
        train_zs (np.array)    : (m,1) array of training data/observations
        kappa_sq (float)       : 'lengthscale' of the approximated Matern kernel (smaller is longer correlation)
        h (float)              : grid spacing
        noise_var (float)      : initial measurement noise variance. Also the
                                 log-normal prior mean for the noise M-step
                                 when learn_noise=True.
        n_particles (int)      : the number of particles to run SVGD with
        n_iter (int)           : number of iterations for SVGD
        lr (float)             : SVGD learning rate
        lambda_prior (float)   : prior on the logits (0 is uninformative)
        tau_init (float)       : initial temp for the gumbel softmax
        tau_min (float)        : minimum temp possible during annealing
        tau_anneal (float)     : annealing rate
        threshold (float)      : threshold on edge probability for hard inclusion
        snapshot_every (int)   : how many iterations to save SVGD progress with
        verbose (bool)         : True to print SVGD updates
        woodbury (bool)        : evaluate log p(D|G) in node space (N x N) instead of
                                 observation space (M x M). None (default) picks whichever
                                 is cheaper.

    Returns:
        final_pi (np.array)    : the final probabilities of inclusions for all particles
        final_kappa (np.array) : the final kappa^2 for all particles
        edges (list)           : all candidate edges represented as tuples
        snapshots (list)       : snapshots of SVGD progress, (iteration, pi_mean, pi_std)
        particles (torch)      : only when return_particles=True
        learn_noise (bool)     : if True, adapt noise_var via a decoupled M-step
                                 interleaved with the SVGD sweep. If False,
                                 noise_var is held fixed (previous behaviour).
        noise_lr (float)       : Adam learning rate for the noise M-step
        noise_warmup_iters (int) : delay (in SVGD iterations) before the first
                                   noise update, so it isn't fit against a
                                   still-unstable early graph posterior
        noise_update_every (int) : do one noise M-step every this many SVGD
                                   iterations once past the warmup
        noise_prior_std (float)  : log-normal prior std (in log-space) around
                                    the initial noise_var
        noise_extra_iters (int)  : extra noise-only M-steps run *after* the
                                   SVGD loop ends, with the final particle
                                   ensemble held fixed.

    Returns:
        final_pi (np.array)      : the final probabilities of inclusions for all particles
        final_kappa (np.array)   : the final kappa_sq per edge, per particle
        edges (list)              : all candidate edges represented as tuples
        snapshots (list)          : snapshots of SVGD progress, (iteration, pi_mean,
                                    pi_std, K_mat, noise_var, log_p_vals)
        final_noise_var (float)   : the learned (or fixed, if learn_noise=False)
                                    measurement noise variance
    """
    dtype  = torch.float64
    device = torch.device(device)

    edges, nx, ny = build_candidate_edges(inducing_xs)
    n_nodes = inducing_xs.shape[0]
    E       = len(edges)

    z   = torch.tensor(train_zs, dtype=dtype, device=device).reshape(-1)
    W   = fd_interpolate_cuts(train_xs, [nx,ny], h, edges, edges)
    W_t = torch.tensor(W.toarray(), dtype=dtype, device=device)

    noise_var = torch.as_tensor(noise_var, dtype=dtype, device=device)

    if woodbury is None:
        woodbury = W_t.shape[0] > n_nodes
    stats = gmrf_sufficient_stats(W_t, z, noise_var) if woodbury else None

    # prior prb of inclusion
    p1     = 1.0 / (1.0 + np.exp(-logit_init))
    # init log prior for inclusion
    log_p1 = torch.tensor(np.log(p1 + 1e-10),   dtype=dtype, device=device)
    # log prior for exclusion
    log_p0 = torch.tensor(np.log(1-p1 + 1e-10), dtype=dtype, device=device)

    # optimise the logits for unrestricted domain, then map back to probabilities with sigmoid
    particles = torch.zeros(n_particles, 2*E, dtype=dtype, device=device)
    particles[:,:E]  = logit_init + torch.randn(n_particles, E, dtype=dtype, device=device) * 0.1
    particles[:,E:]  = log_kappa_mean + torch.randn(n_particles, E, dtype=dtype, device=device) * 0.1
    if verbose:
        print(f"SVGD: {n_particles} particles, {E} edges "
              f"({nx}x{ny} grid), {n_iter} iters"
              + (f", learning noise (init={noise_var:.4g})" if learn_noise else ""))

    snapshots = []

    # noise_var_t is the detached value the SVGD E-step (per_particle) sees each iteration
    # log_noise/noise_opt are the M-step's own leaf parameter + optimizer.
    log_noise_prior_mean = float(np.log(noise_var))
    log_noise = torch.tensor(log_noise_prior_mean, dtype=dtype, device=device,
                             requires_grad=True)
    noise_opt   = torch.optim.Adam([log_noise], lr=noise_lr) if learn_noise else None
    noise_var_t = torch.tensor(noise_var, dtype=dtype, device=device)

    def per_particle(logit_p, gumbel_k):
        pi_soft = torch.sigmoid((logit_p[:E] + gumbel_k) / tau)
        pi_hard = (pi_soft > threshold).float().detach()
        pi_st   = pi_soft + (pi_hard - pi_soft).detach()
        pc      = torch.cat([pi_st, logit_p[E:]])
        return log_posterior(pc, edges, n_nodes, h,
                             z, W_t, noise_var, log_p1, log_p0,
                             log_kappa_mean, log_kappa_std, stats=stats)

    batched = vmap(grad_and_value(per_particle))

    def _noise_m_step():
        """M-step: one Adam step on E_q[log p(z|G,kappa,noise_var)] + a weak
        log-normal prior, holding the current particle ensemble (q) fixed."""
        with torch.no_grad():
            pi_hard_particles = (torch.sigmoid(particles[:, :E]) > threshold).to(dtype)
            kappa_particles   = torch.exp(particles[:, E:])

        noise_var_m = torch.exp(log_noise)

        def _ll(pi_k, kappa_k):
            Lambda_k = build_Lambda(edges, pi_k, kappa_k, n_nodes, h)
            return gmrf_log_marginal_likelihood(Lambda_k, W_t, z, noise_var_m)

        log_mls = vmap(_ll)(pi_hard_particles, kappa_particles)      # (K,)
        log_prior_noise = -0.5 * ((log_noise - log_noise_prior_mean)
                                  / noise_prior_std) ** 2

        noise_opt.zero_grad()
        loss = -(log_mls.mean() + log_prior_noise)
        loss.backward()
        noise_opt.step()

    for it in range(n_iter):
        # Anneal temperature
        tau = max(tau_min, tau_init * np.exp(-tau_anneal * it))

        u = torch.rand(n_particles, E, dtype=dtype, device=device)
        gumbel_noise = -torch.log(-torch.log(u + 1e-8) + 1e-8)  # (n_particles, E)

        grads, log_p_vals = batched(particles, gumbel_noise)

        # Clip gradients — prevents large steps early when likelihood
        # gradient is steep and particles are far from the posterior
        grads = torch.clamp(grads, -5.0, 5.0)

        phi, K_mat   = svgd_phi(particles, grads)
        particles    = particles + lr * phi

        # M-step
        if learn_noise and it >= noise_warmup_iters and (it % noise_update_every == 0):
            _noise_m_step()
            noise_var_t = torch.exp(log_noise).detach()

        if (it % snapshot_every == 0 or it == n_iter - 1):
            pi_np  = torch.sigmoid(particles[:,:E]).detach().cpu().numpy()
            pi = torch.sigmoid(particles[:,:E])  # (n_particles, E)
            prior_grads = (log_p1 - log_p0) * pi * (1 - pi)
            # Likelihood gradient is just the difference
            ml_grads = grads[:,:E] - prior_grads
            n_kept = (pi_np.mean(axis=0) > threshold).sum()
            pm = pi_np.mean(axis=0)
            ps = pi_np.std(axis=0)
            snapshots.append((it, pm.copy(), ps.copy(), K_mat.cpu().numpy(),
                             float(noise_var_t.item()),
                             log_p_vals.detach().cpu().numpy()))
            if verbose:
                print(f"  iter {it:4d}  mean log p={log_p_vals.mean().item():10.3f}  "
                      f"edges kept={n_kept}/{E}  "
                      f"mean pi={pi_np.mean():.3f}  "
                      f"mean |ml grad|: {ml_grads.abs().mean():.6f}  "
                      f"mean |prior grad|: {prior_grads.abs().mean():.6f}"
                      + (f"  noise_var={noise_var_t.item():.4g}" if learn_noise else "")
                      )

    # Noise-only refinement
    if learn_noise and noise_extra_iters > 0:
        _, pm_final, ps_final, K_mat_final, _, log_p_vals_final = snapshots[-1]
        for j in range(1, noise_extra_iters + 1):
            _noise_m_step()
            noise_var_t = torch.exp(log_noise).detach()
            it_ext = n_iter - 1 + j
            if (j % snapshot_every == 0 or j == noise_extra_iters):
                snapshots.append((it_ext, pm_final, ps_final, K_mat_final,
                                  float(noise_var_t.item()), log_p_vals_final))
                if verbose:
                    print(f"  iter {it_ext:4d}  [noise-only refinement]  "
                          f"noise_var={noise_var_t.item():.4g}")

    final_pi = torch.sigmoid(particles[:,:E]).detach().cpu().numpy()
    final_kappa = torch.exp(particles[:,E:]).detach().cpu().numpy()
    final_noise_var = float(torch.exp(log_noise).detach().item()) if learn_noise else float(noise_var)

    # def _eval_clean(logit_p):
    #     pi_hard = (logit_p[:E].sigmoid() > threshold).double()
    #     pc = torch.cat([pi_hard, logit_p[E:]])
    #     return log_posterior(pc, edges, n_nodes, h,
    #                          z, W_t, noise_var, log_p1, log_p0,
    #                          log_kappa_mean, log_kappa_std)

    # with torch.no_grad():
    #     final_log_p = torch.stack([_eval_clean(particles[i])
                                #    for i in range(n_particles)]).cpu().numpy()

    if return_particles:
        return final_pi, final_kappa, edges, snapshots, particles.detach(), final_noise_var
    return final_pi, final_kappa, edges, snapshots, final_noise_var
