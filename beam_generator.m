function candidate = beam_generator(M_t, N_t, U, T)

    % Communication beams: [U × M_t × N_t]
    F_comm_real = rand(U, M_t, N_t);
    F_comm_imag = rand(U, M_t, N_t);
    F_comm = F_comm_real + 1j*F_comm_imag;
    F_comm = F_comm ./ abs(F_comm);
    
    
    % Sensing beams: [T × M_t × N_t]
    F_sens_real = randn(T, M_t, N_t);
    F_sens_imag = randn(T, M_t, N_t);
    F_sens = F_sens_real + 1j * F_sens_imag;
    F_sens = F_sens ./ abs(F_sens);
    
    candidate = cat(1, F_comm, F_sens);
end