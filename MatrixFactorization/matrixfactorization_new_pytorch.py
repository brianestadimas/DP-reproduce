import numpy as np
import networkx as nx
from scipy.linalg import cholesky, pinv, block_diag, inv
from scipy.optimize import minimize
import time
import math
import torch
import torch.optim as optim

def cholesky_ut_l(A):
    # 1. Flip A both ways (effectively rotating it 180 degrees)
    A_flipped = np.flip(np.flip(A, axis=0), axis=1)
    
    # 2. Perform standard Cholesky (L L.T)
    L_flipped = np.linalg.cholesky(A_flipped)
    
    # 3. Flip the result back and transpose it
    B = np.flip(np.flip(L_flipped, axis=0), axis=1).T
    return B
    
def create_mixing_matrix(n_nodes: int, topology: str = 'cycle', device: torch.device = torch.device('cpu')) -> torch.Tensor:
    W = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    
    if topology == 'cycle':
        for i in range(n_nodes):
            W[i, i] = 1/3
            W[i, (i-1) % n_nodes] = 1/3
            W[i, (i+1) % n_nodes] = 1/3
    
    #return torch.tensor(W, dtype=torch.float32, device=device)
    return W
    
def create_gossip_matrix_from_graph(n, p):
    """
    Generates an n x n row-stochastic gossip matrix W
    from an Erdos-Renyi graph G(n, p).
    """
    """
    print(f"Generating Erdos-Renyi graph G({n}, {p})...")
    G = nx.erdos_renyi_graph(n, p)
    """
    
    G = nx.gnp_random_graph(n, (1.0-p)*(math.log(float(n))/float(n)))
    """
    while not nx.is_connected(G):
        print("Graph is not connected, regenerating...")
        G = nx.erdos_renyi_graph(n, p)
    """
    """
    A = nx.adjacency_matrix(G).toarray()
    A_self = A + np.eye(n) # Add self-loops
    degrees = A_self.sum(axis=1)
    degrees[degrees == 0] = 1 
    D_inv = np.diag(1.0 / degrees)
    W_gossip = D_inv @ A_self
    """
    
    degree = nx.degree(G)
    for u in nx.nodes(G):
        G.add_edge(u,u)
    for u in nx.nodes(G):
        out_w = 0
        for v in nx.neighbors(G, u):
            if v != u:
                w = 1 / (max(degree[u],degree[v]) - 1)
                out_w += w
                G[u][v]['weight'] = w
        G[u][u]['weight'] = 1 - out_w
            
    W_gossip = nx.to_numpy_array(G)
    
    return W_gossip


def build_H_matrix_efficient_pytorch(T, W_numpy, device, T_gossip, GradBeforeGossip:bool = False):
    """
    Builds the H matrix efficiently on the target device (GPU/CPU).
    """
    
    # Use float64 (double precision) for numerical stability
    W = torch.tensor(W_numpy, device=device, dtype=torch.float64)
    
    print(f"Pre-computing {T+1} matrix powers of W ({n}x{n}) on {device}...")
    
    W_powers = []
    W_k = torch.eye(n, device=device, dtype=torch.float64)
    for _ in range(T + 1):
        W_powers.append(W_k)
        #W_k = W_k @ W
        for __ in range(T_gossip):
            W_k = (W_k @ W)
    
    print("Computing H matrix (T x T)...")
    H = torch.zeros((T, T), device=device, dtype=torch.float64)
    
    # Use torch.sum(A * B) which is Tr(A^T B)
    for j in range(T):
        for k in range(j, T): # H is symmetric
            s = torch.tensor(0.0, device=device, dtype=torch.float64)
            for t in range(k, T): # t starts from max(j,k) which is k
                '''
                if (t == j and n > 1):
                    P_1 = W_powers[t - j + 1]  # W^{t-j+1}
                else:
                    P_1 = W_powers[t - j] # W^{t-j}
                    
                if (t == k and n > 1):
                    P_2 = W_powers[t - k + 1]  # W^{t-k+1}
                else:
                    P_2 = W_powers[t - k]  # W^{t-k}
                '''
                ''' New '''
                if GradBeforeGossip:
                    P_1 = W_powers[t - j + 1]  # W^{t-j+1}
                else:
                    P_1 = W_powers[t - j]  # W^{t-j}
                    
                if GradBeforeGossip:
                    P_2 = W_powers[t - k + 1]  # W^{t-k+1}
                else:
                    P_2 = W_powers[t - k]  # W^{t-k}
                
                # Tr(P_1^T @ P_2) is equivalent to sum(P_1 * P_2)
                s += torch.sum(P_1 * P_2)
                
            H[j, k] = s
            H[k, j] = s # Set the symmetric part
            
    return H

def build_H_matrix_local_momentum_global_gossip_efficient_pytorch(T, W_numpy, device, T_gossip, eta=1.0, beta=0.9, weighted=False, GradBeforeGossip:bool = False):
    """
    Builds H matrix for:
    1. m_t = beta * m_{t-1} + eta (1-beta) * g_t
    2. x_{t+1/2} = x_t - m_t
    3. x_{t+1} = W @ x_{t+1/2}
    """
    
    n = W_numpy.shape[0]
    W = torch.tensor(W_numpy, device=device, dtype=torch.float64)
    
    # Effective Gossip: If T_gossip > 1, the 'W' in the formula is W^T_gossip
    W_eff = W
    if T_gossip > 1:
        for _ in range(T_gossip - 1):
            W_eff = W_eff @ W
            
    grad_scale = eta * (1.0 - beta) if weighted else eta

    M_list = []
    
    # Entry point (t=j): m_j = scale*g_j -> x_{j+1} = W(x_j - m_j)
    # Influence on x_{j+1} is -scale * W
    phi_val = grad_scale  # This tracks (beta^k * grad_scale)
    
    if GradBeforeGossip:
        M_curr = -phi_val * W_eff
    else:
        M_curr = phi_val * torch.eye(n, device=device, dtype=torch.float64)
        
    #print(f"Pre-computing {T} matrices. Recurrence: M_k = W(M_{k-1} - beta^k * scale * I)")
    
    for k in range(T):
        M_list.append(M_curr.clone())
        
        # Evolution for step k+1:
        # phi_next = beta * phi_curr
        phi_val = phi_val * beta
        
        # M_next = W_eff @ (M_curr - phi_val * I)
        # This iteratively builds the powers: W^2, W^3... weighted by beta
        
        if GradBeforeGossip:
            M_curr = W_eff @ (M_curr + phi_val * torch.eye(n, device=device,dtype=torch.float64))
        else:
            M_curr = W_eff @ (M_curr) + phi_val * torch.eye(n, device=device, dtype=torch.float64)

    # Build H Matrix (Gramian of the M influences)
    H = torch.zeros((T, T), device=device, dtype=torch.float64)
    for j in range(T):
        for k in range(j, T):
            s = torch.tensor(0.0, device=device, dtype=torch.float64)
            for t in range(k, T):
                # Gradient j affects x_{t+1} via M_{t-j}
                P_1 = M_list[t - j]
                P_2 = M_list[t - k]
                    
                s += torch.sum(P_1 * P_2)
                
            H[j, k] = s
            H[k, j] = s
            
    return H
    
def build_H_matrix_efficient_pytorch_LAMBDA(T, W_numpy, device, T_gossip,GradBeforeGossip:bool = False):
    """
    Builds the H' matrix efficiently for the special case tau=T.
    
    H'_jk = sum_{t=max(j,k)}^{T-1} D_tt * Tr( (W^{t-j+1})^T W^{t-k+1} )
    
    where D = diag(1/T, ..., 1/T, 1)
    """
    
    n = W_numpy.shape[0]
    W = torch.tensor(W_numpy, device=device, dtype=torch.float64)
    
    print(f"Pre-computing {T+1} matrix powers of W ({n}x{n}) on {device}...")
    W_powers = []
    W_k = torch.eye(n, device=device, dtype=torch.float64)
    for _ in range(T + 1):
        W_powers.append(W_k)
        #W_k = W_k @ W
        for __ in range(T_gossip):
            W_k = (W_k @ W)
    
    # Build the (T x T) diagonal matrix D = Lambda^2
    D = torch.full((T,), 1.0/T, device=device, dtype=torch.float64)
    D[-1] = 1.0 # Set the last diagonal element to 1
    
    print("Computing modified H' matrix (T x T)...")
    H_prime = torch.zeros((T, T), device=device, dtype=torch.float64)
    
    for j in range(T):
        for k in range(j, T): # H is symmetric
            s = torch.tensor(0.0, device=device, dtype=torch.float64)
            for t in range(k, T): # t starts from max(j,k) which is k
                '''
                if (t == j and n > 1):
                    P_1 = W_powers[t - j + 1] # W^{t-j+1}
                else:
                    P_1 = W_powers[t - j] # W^{t-j}
                    
                if (t == k and n > 1):
                    P_2 = W_powers[t - k + 1] # W^{t-k+1}
                else:
                    P_2 = W_powers[t - k] # W^{t-k}
                '''
                
                if GradBeforeGossip:
                    P_1 = W_powers[t - j + 1]  # W^{t-j+1}
                else:
                    P_1 = W_powers[t - j]  # W^{t-j}
                    
                if GradBeforeGossip:
                    P_2 = W_powers[t - k + 1]  # W^{t-k+1}
                else:
                    P_2 = W_powers[t - k]  # W^{t-k}
                    
                # The original term: Tr(P_1^T @ P_2)
                trace_term = torch.sum(P_1 * P_2)
                
                # The NEW part: apply the D_tt weight
                s += D[t] * trace_term
                
            H_prime[j, k] = s
            H_prime[k, j] = s # Set the symmetric part
            
    return H_prime
    
def get_cholesky_L_pytorch(H):
    """
    Performs Cholesky decomposition on the GPU.
    """
    try:
        epsilon = 1e-9
        I = torch.eye(H.shape[0], device=H.device, dtype=H.dtype)
        H_reg = H + I * epsilon
        # PyTorch cholesky returns lower-triangular by default
        L = torch.linalg.cholesky(H_reg)
        #L = cholesky_ut_l(H_reg)
        return L
    except Exception as e:
        print(f"Cholesky decomposition failed: {e}")
        raise ValueError("Matrix H is not positive definite.")
        
        
def unpack_symmetric_matrix_fixed_diag_torch(m_vec, d, device):
    """
    Unpacks a 1D vector (containing off-diagonal elements)
    back into a full dxd symmetric matrix with a diagonal of 1s.
    """
    # Infer dtype from the input vector
    dtype = m_vec.dtype

    # Start with an identity matrix (diagonal = 1)
    M = torch.eye(d, device=device, dtype=dtype)
    
    # Get indices for lower-triangle (excluding diagonal)
    tril_indices = torch.tril_indices(d, d, offset=-1, device=device)
    
    # Fill in the lower triangle
    M[tril_indices[0], tril_indices[1]] = m_vec
    
    # Reflect the lower triangle to the upper triangle to make it symmetric
    M = M + M.T - torch.eye(d, device=device, dtype=dtype) # Subtract torch.eye(d) to avoid doubling the diag
    return M
    

if __name__ == "__main__":
    
    start_time = time.time()
    
    T = 750  # time dimension
    n = 1 # number of users
    p = 0.0001 # connection probability for Erdos-Renyi graph
    LEARNING_RATE = 0.000001  # Learning rate for LBFGS
    MAX_ITER = 40        # Max iterations for LBFGS (each can have many func evals)
    NUM_EPOCHS = 20      # Number of optimization steps to take
    num_graph_avg = 100
    T_gossip = 1;
    beta1 = 0.9; # for momentum in ADAM-like algorithms. Otherwise, beta1=0
    num_adam_steps = 12000
    adam_lr=3e-4
    use_lbfgs_refine = False

    #if (n > 1):
    #    beta1 = 0.0
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 2. Generate Data (as PyTorch tensors) ---
    torch.manual_seed(42)
    # Use torch.float64 for numerical stability in optimization
    #A_torch = torch.randn(T, T, device=device, dtype=torch.float64)
    
    
    
    W_numpy = create_gossip_matrix_from_graph(n, p)
    
    for i in range(num_graph_avg):
        W_numpy = W_numpy + create_gossip_matrix_from_graph(n, p)
    W_numpy = W_numpy/(num_graph_avg+1)
    
    #W_numpy = W_numpy*beta1 #momentum
    
    '''
    W_numpy = create_mixing_matrix(n, 'cycle', device)
    '''
    print(W_numpy)
    
    
    if (n==1 and beta1==0):
        A_torch = torch.tril(torch.ones((T, T), device=device, dtype=torch.float64))
    else:
        print("\nBuilding H matrix...")
        start_H = time.time()
        # Build H on the GPU
        if (beta1==0):
            H_gpu = build_H_matrix_efficient_pytorch(T, W_numpy, device,T_gossip,GradBeforeGossip=False)
        else:
            H_gpu = build_H_matrix_local_momentum_global_gossip_efficient_pytorch(T, W_numpy, device, T_gossip, eta=1.0, beta=beta1, weighted=False,GradBeforeGossip=False)
        #H_gpu = build_H_matrix_efficient_pytorch_LAMBDA(T, W_numpy, device,T_gossip,GradBeforeGossip=False)
        end_H = time.time()
        print(f"H matrix build time: {end_H - start_H:.4f} seconds.")
        #print(H_gpu)
        #print(H_gpu_new)
    
        print("\n--- Overall Workload (Gram Matrix H) ---")
        print(np.round(H_gpu.cpu().numpy()[:5, :5], 3), "... (truncated)")
    
        print("\nComputing Cholesky decomposition L...")
        L_gpu = get_cholesky_L_pytorch(H_gpu)
        A_torch = L_gpu.T
    
    
    
    #A_torch = L_gpu.T
    print(A_torch)
    
    # Pre-compute Q = A.T @ A for efficiency
    Q_torch = A_torch.T @ A_torch
        
    print(f"Optimizing a {T}x{T} matrix 'M' using PyTorch L-BFGS.")
    print(f"Constraint diag(M)=1 is fixed by re-parameterization.")
    print(f"Using a {T}x{T} matrix 'A'")
    
    
    # Initial guess: A zero vector for the off-diagonals.
    # This corresponds to an initial M = Identity matrix.
    num_off_diags = T * (T - 1) // 2
    
    # This is the tensor we will optimize
    m_vec_offdiag_torch = torch.zeros(num_off_diags, device=device, requires_grad=True,dtype=torch.float64)
    
    #
    # Adam optimization
    #
    opt = torch.optim.AdamW([m_vec_offdiag_torch], lr=adam_lr) # Put m_vec_offdiag_torch in optimizer
    t0 = time.time()
    for step in range(1, num_adam_steps + 1):
        opt.zero_grad(set_to_none=True)
        
        M = unpack_symmetric_matrix_fixed_diag_torch(m_vec_offdiag_torch, T, device)
        M_pinv = torch.pinverse(M)
        
        # Calculate the loss: Tr(A @ M_pinv @ A.T) = Tr(Q @ M_pinv)
        loss = torch.trace(Q_torch @ M_pinv)
        
        # Backpropagate: PyTorch computes gradients automatically
        loss.backward()
        
        #loss = loss_fn()
        #loss.backward()
        torch.nn.utils.clip_grad_norm_([m_vec_offdiag_torch], 1.0) # To avoid instability

        opt.step()

        if step % 200 == 0 or step == 1:
            print(f"[Adam] step {step:5d}/{num_adam_steps}  loss={loss.item():.6e}")

    print(f"[Adam] done in {time.time()-t0:.2f}s")
    
    # LBFGS is a standard optimizer in PyTorch
    
    if use_lbfgs_refine:
        optimizer = optim.LBFGS(
            [m_vec_offdiag_torch],
            lr=LEARNING_RATE,
            max_iter=MAX_ITER,
            line_search_fn="strong_wolfe"
        )

        print("\nStarting L-BFGS optimization...")

        # The 'closure' is a function L-BFGS calls repeatedly to get loss and grad
        def closure():
            # Clear previous gradients
            optimizer.zero_grad()
            
            # Reconstruct M from our optimization variables
            M = unpack_symmetric_matrix_fixed_diag_torch(m_vec_offdiag_torch, T, device)
            
            # Use pseudoinverse to avoid M > 0 constraint
            try:
                M_pinv = torch.pinverse(M)
            except torch._C._LinAlgError:
                # Handle rare numerical failures
                print("Numerical error in pinverse.")
                return torch.tensor(float('inf'))

            # Calculate the loss: Tr(A @ M_pinv @ A.T) = Tr(Q @ M_pinv)
            loss = torch.trace(Q_torch @ M_pinv)
            
            # Backpropagate: PyTorch computes gradients automatically
            loss.backward()
            
            return loss

        for epoch in range(NUM_EPOCHS):
            # optimizer.step() takes the closure and runs the optimization
            loss = optimizer.step(closure)
            print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Loss: {loss.item():.6f}")

    
    print("\nOptimization finished!")
    
    # Get the final results (detaching from grad computation)
    M_star = unpack_symmetric_matrix_fixed_diag_torch(m_vec_offdiag_torch.detach(), T, device)
    
    # Move final results to CPU/NumPy for printing
    M_star_np = M_star.cpu().numpy()
    A_np = A_torch.cpu().numpy()
    
    print(np.round(A_np, 4))
        
    print(f"Final loss: {loss.item():.6f}")
    print("\nOptimal Matrix M*:")
    print(np.round(M_star_np, 4))
    
    print("\nChecking constraints:")
    print("diag(M*):")
    print(np.diag(M_star_np))
    
    eigenvalues = np.linalg.eigvalsh(M_star_np)
    print("\nEigenvalues of M* (may not be positive):")
    print(eigenvalues)
    
    if np.all(eigenvalues > 1e-8):
        print("Note: Resulting matrix is positive definite.")
    else:
        print("Note: Resulting matrix is NOT positive definite.")

    print("\n--- Cholesky Decomposition (C* such that C*.T @ C* = M*) ---")
    try:
        # We use L @ L.T, so C* = L.T
        #L = np.linalg.cholesky(M_star_np)
        #C_star_np = L.T
        L =  cholesky_ut_l(M_star_np)
        C_star_np = L
        print("C* (L.T) found:")
        print(np.round(C_star_np, 4))
        
        # Verify
        M_recon = C_star_np.T @ C_star_np
        print(f"\nVerification (C*.T @ C* == M*): {np.allclose(M_recon, M_star_np)}")

        print("\n--- Requested Calculation ---")
        try:
            C_star_pinv_np = np.linalg.pinv(C_star_np)
            
            # --- Writing to disk (compressed) ---
            # Use np.savez_compressed to save in a binary, compressed .npz file
            #filename = f"C_star_pinv_n{n}_T{T}_p{p}_Tgossip{T_gossip}_beta1{beta1}_LAMBDA.npz"
            filename = f"C_star_pinv_n{n}_T{T}_p{p}_Tgossip{T_gossip}_beta1{beta1}_new.npz"
            np.savez_compressed(filename, C_star_pinv=C_star_pinv_np)
            print(f"\nSaved compressed C*_pinv to '{filename}'")
            
            
            P = A_np @ C_star_pinv_np
            # Frobenius norm squared is sum of squares of all elements
            norm_sq = np.linalg.norm(P, 'fro')**2
            print(f"Frobenius norm squared of (A @ pinv(C*)): {norm_sq}")
            
            Peye = A_np @ np.eye(T)
            norm_sq_eye = np.linalg.norm(Peye, 'fro')**2
            print(f"Frobenius norm squared of (A @ pinv(eye(T))): {norm_sq_eye}")
            
            print("\nOptimal Cinv:")
            print(np.round(C_star_pinv_np[:5, :5], 3), "... (truncated)")
            
            print(A_np)
            
            print("epsilon scaling compared to i.i.d case: ",np.sqrt(norm_sq_eye/norm_sq))
            print("DP noise std. deviation scaling compared to i.i.d case: ",np.sqrt(norm_sq/norm_sq_eye))
            print(f"Error Ratio (MF/SGD): {norm_sq/norm_sq_eye}")
    
        except np.linalg.LinAlgError:
            print("Calculation failed (e.g., pseudoinverse failed).")

    except np.linalg.LinAlgError:
        print("Cholesky decomposition failed. M* is not positive definite.")
        
    end_time = time.time()
    
    print(f"num_graph_avg: {num_graph_avg}.")
    print(f"MAX_ITER: {MAX_ITER}.")
    print(f"LEARNING_RATE: {LEARNING_RATE}.")
    print(f"NUM_EPOCHS: {NUM_EPOCHS}.")
    print(f"T_gossip: {T_gossip}.")
    
    print(f"Execution time: {end_time - start_time:.4f} seconds.")