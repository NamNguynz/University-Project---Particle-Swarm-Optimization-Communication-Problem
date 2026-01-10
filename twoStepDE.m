function W0 = twoStepDE(iter_nr, alpha, V_pattern, W0, PM, PdM, varargin)
% DE optimization on PHASE ONLY (correct formulation)

    p = inputParser;
    addParameter(p, 'PopSize', 20);
    addParameter(p, 'F', 0.8);
    addParameter(p, 'CR', 0.9);
    addParameter(p, 'Display', true);
    parse(p, varargin{:});

    PopSize = p.Results.PopSize;
    F = p.Results.F;
    CR = p.Results.CR;
    Display = p.Results.Display;

    V = V_pattern(:, alpha);
    PdM_alpha = PdM(:, alpha);

    M = size(V,1);
    K = length(alpha);

    % ===== Initialize phase population =====
    pop = -pi + 2*pi*rand(K, PopSize);
    fit = zeros(PopSize,1);

    for i = 1:PopSize
        fit(i) = phaseFitness(pop(:,i), V, PdM_alpha);
    end

    [bestFit, idx] = min(fit);
    bestPhi = pop(:,idx);

    % ===== DE loop =====
    for iter = 1:iter_nr
        for i = 1:PopSize
            idxs = setdiff(1:PopSize, i);
            r = idxs(randperm(length(idxs),3));

            % Mutation
            mutant = pop(:,r(1)) + F*(pop(:,r(2)) - pop(:,r(3)));
            mutant = wrapToPi(mutant);

            % Crossover
            trial = pop(:,i);
            jrand = randi(K);
            for j = 1:K
                if rand < CR || j == jrand
                    trial(j) = mutant(j);
                end
            end

            % Selection
            ftrial = phaseFitness(trial, V, PdM_alpha);
            if ftrial < fit(i)
                pop(:,i) = trial;
                fit(i) = ftrial;
                if ftrial < bestFit
                    bestFit = ftrial;
                    bestPhi = trial;
                end
            end
        end

        if Display && mod(iter,10)==0
            fprintf('DE-Phase iter %d, best fitness = %.4e\n', iter, bestFit);
        end
    end

    % ===== Reconstruct beamformer =====
    p_opt = exp(1j*bestPhi);
    W0 = (V*V') \ (V * diag(PdM_alpha) * p_opt);
end
function f = phaseFitness(phi, V, PdM_alpha)
    p = exp(1j*phi);
    w = (V*V') \ (V * diag(PdM_alpha) * p);
    PM = abs(w' * V);
    f = sum((PM - PdM_alpha).^2);
end
