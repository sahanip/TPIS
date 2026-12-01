function [out, optStepSize, optNumSteps,optMassVec] = PT_HMC_2Dentropic_tune(x0,x0var, pa, pb, pc, pvar, minloc, peps, pd, py, ptau2, Nkeep, d, beta)
% Parallel tempering for the arbitrary dimension Gaussian mixture 
% Uses MATLAB's hmcSampler for local moves within each temperature
%
% Output:
%   out.samplesCold      - samples from the beta = 1 chain
%   out.replicaStates    - all replica states over time
%   out.betaLadder       - inverse temperatures
%   out.swapAcceptRate   - swap acceptance rate for each adjacent pair
%   out.localAcceptRate  - local HMC acceptance rate by replica


    rng(1);

    % ---------------------------
    % User settings
    % ---------------------------
    %d = 20;


    % Inverse temperatures beta in (0,1], cold chain first
    nRep = numel(beta);

    % Total PT iterations
    nIter = 6000;  %no. of HMC transitions 

    % Burn-in after PT begins
    burnin = 1000;

    % Number of HMC proposals per replica between swap attempts
    nLocalPerIter = 1;

    %initial condition X supplied by user is X. 
    % Optional slight jitter by temperature level
    X = repmat(x0,1,nRep) + x0var*randn(d,nRep);
    
    % ---------------------------
    % Build and tune one HMC sampler per replica
    % ---------------------------
    samplers = cell(nRep,1);

    % Storage
    optStepSize  = zeros(nRep,1);
    optNumSteps  = zeros(nRep,1);
    optMassVec   = cell(nRep,1);

    for r = 1:nRep
        logpdf_r = @(z) tempered_logpdf(z, beta(r), pa, pb, pc, pvar, minloc, peps, pd, py, ptau2);
        samplers{r} = hmcSampler(logpdf_r, X(:,r), 'StepSize', 0.08, 'NumSteps', 25);

        % Tune each temperature separately.
        % MATLAB tunes StepSize / NumSteps / MassVector through tuneSampler.
        samplers{r} = tuneSampler(samplers{r}, ...
            'StartPoint', X(:,r), ...
            'MassVectorTuningMethod', 'iterative-sampling', ...
            'StepSizeTuningMethod', 'dual-averaging', ...
            'TargetAcceptanceRatio', 0.70, ...
            'NumStepSizeTuningIterations', 100, ...
            'NumStepsLimit', 200, ...
            'VerbosityLevel', 0);

        % --- Extract tuned parameters ---
        optStepSize(r) = samplers{r}.StepSize;
        optNumSteps(r) = samplers{r}.NumSteps;
        optMassVec{r}  = samplers{r}.MassVector;
    end

    % ---------------------------
    % Storage
    % ---------------------------
    replicaStates = zeros(nIter, d, nRep);
    localAccepted = zeros(nIter, nRep);

    nPairs = nRep - 1;
    swapAccepted = zeros(nIter, nPairs);
    swapTried = zeros(nIter, nPairs);

    % ---------------------------
    % Main parallel tempering loop
    % ---------------------------
    for t = 1:nIter

        % Local HMC moves inside each replica
        for r = 1:nRep
            xcur = X(:,r);

            for k = 1:nLocalPerIter
                [draw, endpoint, accratio] = drawSamples( ...
                    samplers{r}, ...
                    'Start', xcur, ...
                    'Burnin', 0, ...
                    'NumSamples', 1, ...
                    'VerbosityLevel', 0);

                xcur = endpoint(:);
                localAccepted(t,r) = localAccepted(t,r) + accratio;
            end

            localAccepted(t,r) = localAccepted(t,r) / nLocalPerIter;
            X(:,r) = xcur;
        end

        % Swap pattern alternates: (1,2),(3,4),... then (2,3),(4,5),...
        if mod(t,2) == 1
            pairStarts = 1:2:(nRep-1);
        else
            pairStarts = 2:2:(nRep-1);
        end

        for i = pairStarts
            j = i + 1;

            xi = X(:,i);
            xj = X(:,j);

              %[~, logpi_i] = gradVonly_2Dentropic(xi', pa, pb, pc, pvar, minloc, peps, pd, py, ptau2);
              logpi_i = tempered_logpdf(xi, 1, pa, pb, pc, pvar, minloc, peps, pd, py, ptau2);
            Vi = -logpi_i';
            
             %  [~, logpi_j] = gradVonly_2Dentropic(xj', pa, pb, pc, pvar, minloc, peps, pd, py, ptau2);
              logpi_j = tempered_logpdf(xj, 1, pa, pb, pc, pvar, minloc, peps, pd, py, ptau2);
            Vj = -logpi_j';

            % Swap acceptance for tempered targets exp(-beta V)
            logAlpha = (beta(i) - beta(j)) * (Vi - Vj);

            swapTried(t,i) = 1;
            if log(rand) < logAlpha
                X(:,[i j]) = X(:,[j i]);
                swapAccepted(t,i) = 1;
            end
        end

        for r = 1:nRep
            replicaStates(t,:,r) = X(:,r).';
        end
    end

    % ---------------------------
    % Extract cold-chain sample
    % ---------------------------
    cold = squeeze(replicaStates(:,:,1));
    samplesCold = cold((burnin+1):end,:);

    % Thin down to Nkeep if desired
    nKeep = min(Nkeep, size(samplesCold,1));
    idx = round(linspace(1, size(samplesCold,1), nKeep));
    sample500 = samplesCold(idx,:);

    % Acceptance summaries
    swapAcceptRate = zeros(1,nPairs);
    for i = 1:nPairs
        tried = sum(swapTried(:,i));
        if tried > 0
            swapAcceptRate(i) = sum(swapAccepted(:,i)) / tried;
        else
            swapAcceptRate(i) = NaN;
        end
    end

    localAcceptRate = mean(localAccepted,1);


    fprintf('\nLocal HMC acceptance by replica:\n');
    disp(localAcceptRate)

    fprintf('Swap acceptance by adjacent pair:\n');
    for i = 1:nPairs
        fprintf('  beta %.2f <-> %.2f : %.3f\n', beta(i), beta(i+1), swapAcceptRate(i));
    end

    out.samplesCold = samplesCold;
    out.sample500 = sample500;
    out.replicaStates = replicaStates;
    out.betaLadder = beta;
    out.swapAcceptRate = swapAcceptRate;
    out.localAcceptRate = localAcceptRate;
end

% =========================================================
% Tempered log density and gradient
% =========================================================
function [logpi] = tempered_logpdf(z, beta, pa, pb, pc, pvar, minloc, peps, pd, py, ptau2)

      % Ensure column vectors
    pd = pd(:);
    py = py(:);

    nogates = numel(py);
    z =z';

    X1 = z(:,1);
    X2 = z(:,2);

    N = size(X,1);

    % Shared exponential in x1
    A = exp(-(X1.^2) ./ (2*pvar));

    %% ------------------------------------------------------------
    % Potential terms
    %% ------------------------------------------------------------

    V_quartic = pa * (X1.^2 - minloc^2).^2;
    V_yquad   = pb * X2.^2;
    V_bump    = pc * A;

    sumterm    = zeros(N,1);
    newsumterm = zeros(N,1);

  
    %% ------------------------------------------------------------
    % sumterm and newsumterm contributions
    %% ------------------------------------------------------------

    for j = 1:nogates

        c = X2 - py(j);

        B = exp(-(c.^2) ./ (2*ptau2));

        AB = A .* B;

        sumterm = sumterm - pd(j)*AB;

        newsumterm = newsumterm + B;

    end

    %% ------------------------------------------------------------
    % Combine outputs
    %% ------------------------------------------------------------

    V = V_quartic + V_yquad + sumterm + V_bump + peps*newsumterm;

    logpi = -beta*V;


end

