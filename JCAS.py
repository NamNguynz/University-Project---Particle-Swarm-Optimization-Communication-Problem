import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.linalg import pinv, norm
from PSO import Particle, PSO
from APSO import Particle, APSO
from CFPSO import Particle, CFPSO

def steering_vector(theta_angle, M):
    """Generate steering vector for given angle and array size"""
    d_vec = np.arange(M)
    theta_radian = np.pi / 180 * theta_angle
    phase = -np.pi * d_vec * np.sin(theta_radian)
    a = np.exp(1j * phase)
    return a.reshape(-1, 1)

def generate_steering_vector(theta, M, lambda_val):
    """Generate steering vector matrix for multiple angles"""
    V_pattern = np.zeros((M, len(theta)), dtype=complex)
    x = lambda_val / 2  # Half-wavelength spacing
    
    for i in range(M):
        V_pattern[i, :] = np.exp(1j * 2 * np.pi / lambda_val * x * i * np.sin(theta))
    
    return V_pattern

def generate_quantized_arr_response(M, eq_dir):
    """Generate quantized array response"""
    Aq = np.zeros((M, len(eq_dir)), dtype=complex)
    
    for m in range(M):
        for q in range(len(eq_dir)):
            Aq[m, q] = np.exp(1j * np.pi * m * eq_dir[q])
    
    return Aq

def find_nulls(P, nr_of_nulls=2):
    """Find null indices in pattern"""
    loc, _ = find_peaks(-P)  # find_peaks returns (peaks, properties)
    idx_max = np.argmax(P)
    
    # Sort by distance from maximum
    distances = np.abs(idx_max - loc)
    sorted_indices = np.argsort(distances)
    
    null_idcs = np.sort(loc[sorted_indices[:nr_of_nulls]])
    return null_idcs

def generate_des_pattern(theta, main_lobe_angle, V_pattern):
    """Generate desired pattern using Capon's method"""
    # Find closest angle to main lobe direction
    main_lobe_dir_idx = np.argmin(np.abs(theta - main_lobe_angle))
    
    # Capon's beamforming initialization
    Ruu = (V_pattern[:, main_lobe_dir_idx:main_lobe_dir_idx+1] @ 
           V_pattern[:, main_lobe_dir_idx:main_lobe_dir_idx+1].conj().T +
           (np.random.rand(1)[0] / 1000)**2 * np.eye(V_pattern.shape[0]))
    
    v_ml = V_pattern[:, main_lobe_dir_idx:main_lobe_dir_idx+1]
    W0 = (np.linalg.inv(Ruu) @ v_ml) / (v_ml.conj().T @ np.linalg.inv(Ruu) @ v_ml)
    
    # Reference pattern
    P_ref_gen = np.abs(W0.conj().T @ V_pattern).flatten()
    
    # Desired pattern (remove sidelobes)
    null_idcs = find_nulls(P_ref_gen)
    PdM = P_ref_gen.copy()
    PdM[:null_idcs[0]] = 0
    PdM[null_idcs[1]:] = 0
    
    return PdM, P_ref_gen, W0

def two_step_ILS(iter_nr, alpha, V_pattern, W0, PM, PdM):
    """Two-step Iterative Least-Squares optimization"""
    for i in range(iter_nr):
        V = V_pattern[:, alpha]
        
        # Check convergence
        K = np.where(np.abs(PM[alpha] - PdM[alpha]) > 1e-3)[0]
        diff_sum = np.sum(np.abs(PM[alpha] - PdM[alpha]))
        print(f"Iteration {i}, Total difference is {diff_sum:.6f}")
        
        if len(K) == 0:
            break
        
        # Iterative Least-Squares
        while True:
            PdP = W0.conj().T @ V @ pinv(np.diag(PdM[alpha]))
            PdP0 = PdP / np.max(np.abs(PdP))
            W1 = np.linalg.inv(V @ V.conj().T) @ V @ np.diag(PdM[alpha]) @ PdP0.conj().T
            
            if norm(W1 - W0)**2 < 1e-4:
                break
            else:
                W0 = W1
        
        W0 = W1
        PM = np.abs(W0.conj().T @ V_pattern).flatten()
    
    return W0

def fitness_W(x, V_pattern):
    # x: real vector of length 2M
    W_real = x[:M]
    W_imag = x[M:]
    W = W_real + 1j * W_imag
    W = W.reshape(-1, 1)

    PM = np.abs(W.conj().T @ V_pattern).flatten()
    error = np.linalg.norm(PM[alpha] - PdM[alpha])**2
    return error

def displace_pattern(W, delta, M):
    """Generate BF settings for displaced pattern"""
    D_delta = np.diag(np.exp(1j * np.pi * np.arange(1, M+1) * delta))
    W_dd = D_delta @ W
    return W_dd

def creat_codebook(phi, b_1, b_2):
    """Create quantization codebook"""
    delta_1 = 2 * np.pi * 2**(-b_1)
    delta_2 = 2 * np.pi * 2**(-b_2)
    
    B_1 = np.array([i * delta_1 for i in range(2**b_1)])
    B_2 = np.array([phi + i * delta_2 for i in range(2**b_2)])
    
    c = []
    for i in range(len(B_1)):
        for j in range(len(B_2)):
            c_new = np.exp(1j * B_1[i]) + np.exp(1j * B_2[j])
            
            # Clean up near-zero values
            if np.abs(np.real(c_new)) <= 1e-7:
                c_new = 1j * np.imag(c_new)
            if np.abs(np.imag(c_new)) <= 1e-7:
                c_new = np.real(c_new)
            
            c.append(c_new)
    
    c_unique = np.unique(np.array(c))
    c_unique = c_unique[c_unique != 0]
    return c_unique

def opt_phi_H(rho, H, w_c, w_s):
    """Optimize phi using channel matrix H"""
    a_1 = np.abs(w_c.conj().T @ H.conj().T @ H @ w_s)
    a_2 = np.abs(w_c.conj().T @ w_s)
    alpha_1 = np.angle(w_c.conj().T @ H.conj().T @ H @ w_s)
    alpha_2 = np.angle(w_c.conj().T @ w_s)
    
    P = np.sqrt(rho * (1 - rho))
    L = -4 * P**2 * np.abs(a_1) * np.abs(a_2) * np.sin(alpha_1 - alpha_2)
    
    X_1 = (-2 * P * np.abs(a_1) * np.cos(alpha_1) + 
           2 * P * np.abs(a_2) * (rho * norm(H @ w_c)**2 + 
           (1 - rho) * norm(H @ w_s)**2) * np.cos(alpha_2))
    
    X_2 = (-2 * P * np.abs(a_1) * np.sin(alpha_1) + 
           2 * P * np.abs(a_2) * (rho * norm(H @ w_c)**2 + 
           (1 - rho) * norm(H @ w_s)**2) * np.sin(alpha_2))
    
    mu_0 = np.arcsin(L / np.sqrt(X_1**2 + X_2**2))
    upsilon = np.arctan2(X_2, X_1)
    
    l = np.arange(-3, 4)
    
    if X_1 >= 0:
        phi = (np.pi + mu_0 - upsilon) + 2 * l * np.pi
    else:
        phi = (mu_0 - upsilon) + 2 * l * np.pi
    
    phi_opt = phi[(phi >= -np.pi) & (phi < np.pi)]
    return phi_opt

def opt_phi_AoD(rho, a, w_c, w_s):
    """Optimize phi using AoD"""
    a_1 = np.abs(w_c.conj().T @ w_s)
    a_2 = np.abs(w_c.conj().T @ np.conj(a))
    a_3 = np.abs(a.T @ w_s)
    alpha_1 = np.angle(w_c.conj().T @ w_s)
    alpha_2 = np.angle(w_c.conj().T @ np.conj(a))
    alpha_3 = np.angle(a.T @ w_s)
    
    P = np.sqrt(rho * (1 - rho))
    L = -4 * P**2 * a_1 * a_2 * a_3 * np.sin(alpha_2 + alpha_3 - alpha_1)
    
    X_1 = (-2 * P * a_2 * a_3 * np.cos(alpha_2 + alpha_3) + 
           2 * P * a_1 * (rho * a_2**2 + (1 - rho) * a_3**2) * np.cos(alpha_1))
    
    X_2 = (-2 * P * a_2 * a_3 * np.sin(alpha_2 + alpha_3) + 
           2 * P * a_1 * (rho * a_2**2 + (1 - rho) * a_3**2) * np.sin(alpha_1))
    
    mu_0 = np.arcsin(L / np.sqrt(X_1**2 + X_2**2))
    upsilon = np.arctan2(X_2, X_1)
    
    l = np.arange(-3, 4)
    
    if X_1 > 0:
        phi = (np.pi + mu_0 - upsilon) + 2 * l * np.pi
    elif X_1 < 0:
        phi = (mu_0 - upsilon) + 2 * l * np.pi
    else:
        phi = np.array([mu_0 - upsilon])
    
    phi_opt = phi[(phi >= -np.pi) & (phi < np.pi)]
    return phi_opt

# Main execution
if __name__ == "__main__":
    # Variable initialization
    theta = np.arange(-90, 90, 0.1) * np.pi / 180
    lambda_val = 1
    M = 12
    
    # Generate steering vectors
    A = generate_steering_vector(theta, M, lambda_val)
    des_dirs_c = 0.0
    
    # Equivalent directions
    Q = 160
    phi = 1
    eq_dir = np.arange(-1, 1, phi / Q)
    Aq = generate_quantized_arr_response(M, eq_dir)
    
    # Generate reference pattern
    PdM, P_ref_gen, W0 = generate_des_pattern(eq_dir, np.sin(des_dirs_c), Aq)
    P_init = np.ones(len(eq_dir))
    PM = P_init
    
    # Select directions to approximate
    indices_1 = np.arange(0, len(eq_dir), 4)
    indices_2 = np.where(PdM > 0)[0]
    alpha = np.sort(np.unique(np.concatenate([indices_1, indices_2])))
    
    # Optimize
    W_ref = two_step_ILS(50, alpha, Aq, W0, PM, PdM)
    def fitness_W(x):
    # x: real vector of length 2M
        x = np.array(x)
        W_real = x[:M]
        W_imag = x[M:]
        W = W_real + 1j * W_imag
        W = W.reshape(-1, 1)

        PM = np.abs(W.conj().T @ Aq).flatten()
        error = np.linalg.norm(PM[alpha] - PdM[alpha])**2
        return error

    bestPos, bestVal = PSO(fitness=fitness_W, maxIter=100, size=1000, dim=2*M, minx=-1, maxx=1, w=0.8, c1=1.2, c2=1.2)

    W_real = bestPos[:M]
    W_imag = bestPos[M:]
    W_ref_PSO = np.array(W_real) + 1j*np.array(W_imag)
    
    bestPosA, bestValA = APSO(fitness=fitness_W, maxIter=100, size=1000, dim=2*M, minx=-1, maxx=1, w_min=0.4, w_max=0.9, c1_init=2.5, c1_final=0.5, c2_init=0.5, c2_final=2.5)

    W_realA = bestPosA[:M]
    W_imagA = bestPosA[M:]
    W_ref_APSO = np.array(W_realA) + 1j*np.array(W_imagA)

    bestPosCF, bestValCF = CFPSO(fitness=fitness_W, maxIter=100, size=1000, dim=2*M, minx=-1, maxx=1, c1=2.5, c2=2.5)

    W_realCF = bestPosCF[:M]
    W_imagCF = bestPosCF[M:]
    W_ref_CFPSO = np.array(W_realCF) + 1j*np.array(W_imagCF)

    # Plot optimized beam
    plt.figure(figsize=(10, 6))
    plt.plot(eq_dir, np.zeros(len(eq_dir)), label='Initial')
    plt.plot(eq_dir, 10*np.log10(PdM/np.max(PdM)), 'm-*', label='Desired')
    plt.plot(eq_dir, 10*np.log10(P_ref_gen/np.max(P_ref_gen)), '--', 
             color='black', label='Conventional 12-element ULA')
    plt.plot(eq_dir, 10*np.log10(np.abs(W_ref.conj().T @ Aq).flatten()/
             np.max(np.abs(W_ref.conj().T @ Aq))), 'r', label='Optimized')
    # plt.plot(eq_dir, 10*np.log10(np.abs(W_ref_PSO.conj().T @ Aq).flatten()/np.max(np.abs(W_ref_PSO.conj().T @ Aq))), 'g', label='PSO Solution')
    # plt.plot(eq_dir, 10*np.log10(np.abs(W_ref_APSO.conj().T @ Aq).flatten()/np.max(np.abs(W_ref_APSO.conj().T @ Aq))), 'm', label='APSO Solution')
    plt.plot(eq_dir, 10*np.log10(np.abs(W_ref_CFPSO.conj().T @ Aq).flatten()/np.max(np.abs(W_ref_CFPSO.conj().T @ Aq))), 'b', label='CFPSO Solution')
    plt.xlabel("Equivalent directions")
    plt.ylabel("|A|, dB")
    plt.xlim([-1, 1])
    plt.ylim([-35, 1])
    plt.legend(loc='upper center', ncol=4)
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    print("\nBeamforming optimization complete!")
    print(f"Array size: {M} elements")
    print(f"Reference beam optimized successfully")