function [F_comm_best, F_sens_best] = beam_DE(H_comm, P_sensing, P_comm, sensing_beamsteering, params)

    % Parameters
    NP  = params.DE_pop;
    G   = params.DE_gen;
    F  = params.DE_F;
    CR  = params.DE_CR;
    penalty_ratio = params.penalty_ratio;
    target_SINR = params.target_SINR;
    M_t = params.M_t;
    N_t = params.N_t;
    U = params.U;
    T = params.T;

    % Starter population
    gen = zeros(NP, U+T, M_t, N_t);
    for i = 1:NP
        gen(i,:,:,:) = beam_generator(M_t, N_t, U, T);
    end

    % Starter fitness
    fitness = zeros(NP,1);
    for i = 1:NP
        F_comm = sqrt(P_comm)*beam_normalization(reshape(gen(i,1:U,:,:),U, M_t, N_t),'UE');
        F_sensing = sqrt(P_sensing)*beam_normalization(reshape(gen(i,U+1:U+T,:,:), T, M_t, N_t),'UE');
        SINR = compute_SINR(H_comm, F_comm, F_sensing, params.sigmasq_ue);
        SNR = compute_sensing_SNR(params.sigmasq_radar_rcs, sensing_beamsteering, F_comm, F_sensing);
        if any((SINR - target_SINR) < 0)
            fitness(i) = 0;
        else
            fitness(i) = abs(SNR - penalty_ratio * mean(abs(SINR - target_SINR)));
        end
        % fitness(i) = SNR + mean(SINR);
    end
    % DE
    for i = 1:G % Each generation
        for j = 1:NP % Each candidate
        % x, v1, v2, v3
            v_org = gen(j,:,:,:);
            a = randi(NP);
            while (a == j)
                a = randi(NP);
            end
            v1 = gen(a,:,:,:);
            b = randi(NP);
            while (b == j) && (b == a)
                b = randi(NP);
            end
            v2 = gen(b,:,:,:);
            c = randi(NP);
            while (c == j) && (c == a) && (c == b)
                c = randi(NP);
            end
            v3 = gen(c,:,:,:);
            % Crossing
            R = randi(U+T);
            trial = zeros(1,U+T,M_t,N_t);

            for k = 1:U+T
                if (rand() < CR) || (k == R)
                    trial(1,k,:,:) = v1(1,k,:,:) + F*(v2(1,k,:,:) - v3(1,k,:,:));
                else
                    trial(1,k,:,:) = v_org(1,k,:,:);
                end
            end

            trial = squeeze(trial);
            trial = trial ./ abs(trial);
            
            F_comm = sqrt(P_comm)*beam_normalization(reshape(trial(1:U,:,:), U, M_t, N_t),'UE');
            F_sensing = sqrt(P_sensing)*beam_normalization(reshape(trial(U+1:U+T,:,:), T, M_t, N_t),'UE');
            
            SNR = compute_sensing_SNR(params.sigmasq_radar_rcs, sensing_beamsteering, F_comm, F_sensing);
            SINR = compute_SINR(H_comm, F_comm, F_sensing, params.sigmasq_ue);

            if any((SINR - target_SINR) < 0)
                test_fitness = 0;
            else
                test_fitness = abs(SNR - penalty_ratio * mean(abs(SINR - target_SINR)));
            end
            % test_fitness = SNR + mean(SINR);
            % Filter with original candidate
            if (fitness(j) < test_fitness)
                fitness(j) = test_fitness;
                gen(j,:,:,:) = trial;
            end
        end
    end
    best_fitness = -inf;
    F_comm_best = zeros(U, M_t, N_t);
    F_sens_best = zeros(T, M_t, N_t);
    % Return the best beams
    for i = 1:NP
        if (best_fitness < fitness(i))
            best_fitness = fitness(i);
            F_comm_best = reshape(gen(i,1:U,:,:), U, M_t, N_t);
            F_sens_best = reshape(gen(i,U+1:U+T,:,:), T, M_t, N_t);
            disp(F_comm_best);
        end
    end
end

% function [F_comm_best, F_sens_best] = beam_DE(H_comm, P_sensing, P_comm, ...
%                                                sensing_beamsteering, params)
%     gen = zeros(NP, U+T, M_t, N_t);
%     for i = 1:NP
%         gen(i,:,:,:) = beam_generator(M_t, N_t, U, T);
%     end
% 
%     %% Evaluate Initial Population
%     fitness = zeros(NP, 1);
%     for i = 1:NP
%         candidate = squeeze(gen(i,:,:,:));
%         fitness(i) = evaluate_fitness(candidate, H_comm, P_comm, P_sensing, ...
%                                      sensing_beamsteering, params, U, T);
%     end
% 
%     %% DE Loop
%     for g = 1:G
%         for j = 1:NP
%             % ... (mutation/crossover code) ...
% 
%             % Normalize trial to unit magnitude
%             trial_mag = abs(trial);
%             trial_mag(trial_mag < 1e-10) = 1e-10;
%             trial = trial ./ trial_mag;
% 
%             % Evaluate
%             trial_fitness = evaluate_fitness(trial, H_comm, P_comm, P_sensing, ...
%                                             sensing_beamsteering, params, U, T);
% 
%             % Selection
%             if trial_fitness > fitness(j)
%                 fitness(j) = trial_fitness;
%                 gen(j,:,:,:) = trial;
%             end
%         end
%     end
% 
%     %% Extract Best
%     [~, best_idx] = max(fitness);
%     best_candidate = squeeze(gen(best_idx,:,:,:));
% 
%     % IMPORTANT: Apply normalization consistently
%     F_comm_best = best_candidate(1:U,:,:);
%     F_sens_best = best_candidate(U+1:U+T,:,:);
% 
%     F_comm_best = beam_normalization(F_comm_best, 'UE') * sqrt(P_comm);
%     F_sens_best = beam_normalization(F_sens_best, 'UE') * sqrt(P_sensing);
% end
% 
% function fitness = evaluate_fitness(candidate, H_comm, P_comm, P_sensing, ...
%                                    sensing_beamsteering, params, U, T)
% 
%     % Extract beams
%     F_comm_raw = candidate(1:U,:,:);
%     F_sens_raw = candidate(U+1:U+T,:,:);
% 
%     % Apply normalization and scaling CONSISTENTLY
%     F_comm = beam_normalization(F_comm_raw, 'UE') * sqrt(P_comm);
%     F_sens = beam_normalization(F_sens_raw, 'UE') * sqrt(P_sensing);
% 
%     % Compute metrics with properly scaled beams
%     SINR = compute_SINR(H_comm, F_comm, F_sens, params.sigmasq_ue);
%     SNR = compute_sensing_SNR(params.sigmasq_radar_rcs, sensing_beamsteering, ...
%                               F_comm, F_sens);
% 
%     min_SINR = min(SINR);
% 
%     % HARD CONSTRAINT on minimum SINR
%     if min_SINR < params.target_SINR * 0.5  % Must be at least 50% of target
%         fitness = -1000 + min_SINR;
%         return;
%     end
% 
%     % Fitness: Maximize SNR, minimize SINR deviation
%     % Use MIN instead of MEAN to ensure all UEs are good
%     SINR_penalty = max(0, params.target_SINR - min_SINR);
% 
%     fitness = SNR - params.penalty_ratio * SINR_penalty;
% end