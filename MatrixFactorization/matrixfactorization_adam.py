#!/usr/bin/env python3
import os
import math
import time
import numpy as np
import torch

def cholesky_ut_l(A):
    # 1. Flip A both ways (effectively rotating it 180 degrees)
    A_flipped = np.flip(np.flip(A, axis=0), axis=1)

    # 2. Perform standard Cholesky (L L.T)
    L_flipped = np.linalg.cholesky(A_flipped)

    # 3. Flip the result back and transpose it
    B = np.flip(np.flip(L_flipped, axis=0), axis=1).T
    return B

def prefix_sum_matrix(T: int, device, dtype):
    """
    A[t, j] = 1 if j <= t else 0
    """
    # Just lower triangular matrix of ones
    # Same as Eirik but faster with tril
    # A = torch.randn(T, T, device=device, dtype=torch.float64)
    A = torch.tril(torch.ones((T, T), device=device, dtype=dtype))
    return A

# Main part for Adam diag on paper Adaptive optimizer, get the magnitude of Adam's Q matrix
def build_Q_adam_stp(T: int, vhat_step, eps_s: float, device, dtype):
    """
    Q_adam = S Q S, where Q = A^T A and A is prefix-sum matrix,
    and S_jj = 1/(sqrt(vhat_j) + eps_s).

    vhat_step: length T array-like, bias-corrected-ish proxy for Adam vhat per step.
    """
    A = prefix_sum_matrix(T, device, dtype)
    # A = torch.randn(T, T, device=device, dtype=torch.float64)
    Q = A.T @ A  # (T,T)

    vhat = torch.as_tensor(vhat_step, device=device, dtype=dtype).clamp_min(0.0)
    inv_sqrt = 1.0 / (torch.sqrt(vhat) + eps_s)
    S = torch.diag(inv_sqrt)  # (T,T)

    Q_adam = S @ Q @ S
    print(Q_adam)
    return Q_adam

def lower_triangular_param(T: int, device, dtype):
    """
    Lower-triangular matrix B (including diagonal).
    """
    # number of elements in lower triangle including diag
    # PSD matrix M = B B^T, then normalize to diag=1.
    n = T * (T + 1) // 2
    theta = torch.zeros((n,), device=device, dtype=dtype, requires_grad=True)
    return theta

def theta_to_B(theta, T: int, device, dtype):
    """
    Convert packed lower-triangular vector -> matrix B.
    """
    B = torch.zeros((T, T), device=device, dtype=dtype)
    tril = torch.tril_indices(T, T, offset=0, device=device)
    B[tril[0], tril[1]] = theta
    return B

def normalize_diag_to_one(M: torch.Tensor, eps: float = 1e-12):
    """
    Given PSD M, return Mbar = D M D where D = diag(M)^(-1/2),
    """
    d = torch.diag(M).clamp_min(eps)
    inv_sqrt_d = 1.0 / torch.sqrt(d)
    D = torch.diag(inv_sqrt_d)
    Mbar = D @ M @ D
    return Mbar

def trace_Q_Minv(Q: torch.Tensor, M: torch.Tensor):
    """
    Compute tr(Q M^{-1}) stably via Cholesky solve.
    """
    T = M.shape[0]
    jitter = 1e-9
    I = torch.eye(T, device=M.device, dtype=M.dtype)
    Mj = M + jitter * I

    L = torch.linalg.cholesky(Mj)  # lower
    # Solve M^{-1} Q by two triangular solves: L Y = Q, L^T X = Y -> X = M^{-1} Q
    Y = torch.cholesky_solve(Q, L)  # gives M^{-1} Q
    return torch.trace(Y)

def make_lower_Cinv_from_M(M: np.ndarray):
    """
    Given M (diag=1, PSD), compute lower-triangular C such that M = C C^T,
    and output lower-triangular C^{-1}.
    """
    import scipy.linalg
    # C = np.linalg.cholesky(M) # lower, decomposition
    C = cholesky_ut_l(M)
    Cinv = scipy.linalg.solve_triangular(C, np.eye(C.shape[0]), lower=True)
    return Cinv

# Main optimization
def optimize_M_for_adam_stp(
    T: int = 750,
    vhat_step=None,
    eps_s: float = 1e-6, # Same as adaptive paper
    num_adam_steps: int = 4000, # We have to minimize the loss
    adam_lr: float = 3e-2,
    use_lbfgs_refine: bool = True,
    lbfgs_steps: int = 200,
    out_npz: str = "C_star_pinv_adam_stp_T750.npz",
    seed: int = 0,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64
    torch.manual_seed(seed)
    np.random.seed(seed)

    if vhat_step is None:
        # Baseline: no Adam weighting
        vhat_step = np.ones((T,), dtype=np.float64)

    Q_adam = build_Q_adam_stp(T, vhat_step=vhat_step, eps_s=eps_s, device=device, dtype=dtype)

    theta = lower_triangular_param(T, device=device, dtype=dtype)

    # IMPORTANT to use no grad
    with torch.no_grad():
        B0 = torch.eye(T, device=device, dtype=dtype)
        tril = torch.tril_indices(T, T, offset=0, device=device)
        theta.copy_(B0[tril[0], tril[1]])


    def current_Mbar():
        B = theta_to_B(theta, T, device=device, dtype=dtype)
        M = B @ B.T  # PSD
        Mbar = normalize_diag_to_one(M)
        return Mbar

    def loss_fn():
        Mbar = current_Mbar()
        return trace_Q_Minv(Q_adam, Mbar)

    # Adam optimizatio
    opt = torch.optim.Adam([theta], lr=adam_lr) # Put theta in optimizer
    t0 = time.time()
    for step in range(1, num_adam_steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([theta], 1.0) # To avoid instability

        opt.step()

        if step % 200 == 0 or step == 1:
            print(f"[Adam] step {step:5d}/{num_adam_steps}  loss={loss.item():.6e}")

    print(f"[Adam] done in {time.time()-t0:.2f}s")

    # L-BFGS refinement, to strengthen convergence
    # Same as Eirik alghoritm
    if use_lbfgs_refine:
        opt2 = torch.optim.LBFGS([theta], lr=1.0, max_iter=lbfgs_steps, line_search_fn="strong_wolfe")

        def closure():
            opt2.zero_grad(set_to_none=True)
            loss = loss_fn()
            loss.backward()
            return loss

        t1 = time.time()
        loss2 = opt2.step(closure)
        print(f"[LBFGS] done in {time.time()-t1:.2f}s  loss={float(loss2):.6e}")

    # Export C^{-1}
    with torch.no_grad():
        Mbar = current_Mbar().cpu().numpy()

    # Basic checks
    diag_err = np.max(np.abs(np.diag(Mbar) - 1.0))
    print(f"diag(M) max error: {diag_err:.3e}")

    eigs = np.linalg.eigvalsh(Mbar)
    print(f"min eigenvalue(M): {eigs.min():.3e}  (should be >= ~0)")

    Cinv = make_lower_Cinv_from_M(Mbar)

    # Print the A first
    A = prefix_sum_matrix(T, device=device, dtype=dtype).cpu().numpy()
    print("A preview:")
    print(np.round(A[:5, :5], 3))

    # Save in the exact key your DPOptimizer expects
    np.savez_compressed(out_npz, C_star_pinv=Cinv, M=Mbar, vhat_step=np.array(vhat_step, dtype=np.float64))
    print(f"Saved: {out_npz}")
    print("C_inv preview:")
    print(np.round(Cinv[:5, :5], 3))

    # Concept check
    C_matrix = np.linalg.cholesky(Mbar)
    vhat_np = np.array(vhat_step, dtype=np.float64)
    vhat_np = np.maximum(vhat_np, 0.0)
    inv_sqrt_np = 1.0 / (np.sqrt(vhat_np) + eps_s)
    S_np = np.diag(inv_sqrt_np)
    
    # A_weighted = A_prefix * S
    A_prefix_np = A
    A_weighted = A_prefix_np @ S_np

    print("\n--- Verification: A = C_inv @ B ---")
    print("True Weighted A (Target):")
    print(np.round(A_weighted[:5, :5], 3))

    # Sets B = A @ Cinv
    
    # B_matrix = A_weighted @ Cinv
    P = A_prefix_np @ Cinv

    # A_reconstructed = C_inv @ B
    A_reconstructed =  P @ C_matrix

    print("Reconstructed A (from C_inv @ B):")
    print(np.round(A_reconstructed[:5, :5], 3))

    # 4. Check error
    diff = np.max(np.abs(A_weighted - A_reconstructed))
    print(f"Max Reconstruction Error (Because of FP): {diff:.3e}")

    A = prefix_sum_matrix(T, "cpu", dtype)
    #P = A @ np.transpose(Cinv)
    P = A @ (Cinv)
    norm_sq = np.linalg.norm(P, 'fro')**2
    print(f"Frobenius norm squared of (A @ pinv(C*)): {norm_sq}")

    Peye = A @ np.eye(T)
    norm_sq_eye = np.linalg.norm(Peye, 'fro')**2
    print(f"Frobenius norm squared of (A @ pinv(eye(T))): {norm_sq_eye}")
    print(f"Error Ratio (MF/SGD): {norm_sq/norm_sq_eye}")

    return out_npz

if __name__ == "__main__":
    T = 750
    eps_s = 1e-6

    vhat_step = np.ones((T,), dtype=np.float64)
    optimize_M_for_adam_stp(
        T=T,
        vhat_step=vhat_step,
        eps_s=eps_s,
        num_adam_steps=5000,
        adam_lr=1e-3,
        use_lbfgs_refine=True,
        lbfgs_steps=200,
        out_npz=f"C_star_pinv_T{T}_adam_stp_v5.npz",
        seed=42,
    )
