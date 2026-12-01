%this script runs 20D Gaussian mixture over 30 random
%initialisations for ULA, annealed SMC, parallel tempering, and 2 versions
%of the proposed method. All methods are run separately. 

clear all
close all


d = 20;
m = 3;

w1 = 0.45;
w2 = 0.45;
w3 = 1 - w1 - w2;   % = 0.10

% original 2D mixture
mu1_2D = [-4; 0];
mu2_2D = [ 4; 0];
mu3_2D = [ 0; 3];

Sigma1_2D = [0.6 0; 0 0.4];
Sigma2_2D = [0.6 0; 0 0.4];
Sigma3_2D = [2.0 0; 0 0.5];

d_extra = d - 2;

% structured alternating pattern (like original)
delta = zeros(d_extra,1);
for i = 1:d_extra
    delta(i) = ((-1)^i) * (2 / sqrt(i));    %to prevent explosion of order O(\sqrt(d))
end

mu1 = [mu1_2D; zeros(d_extra,1)]';
mu2 = [mu2_2D; zeros(d_extra,1)]';
mu3 = [mu3_2D; zeros(d_extra,1)]';

scale = 2;   % increase from current ~O(1)

mu1(3:end) =  scale * delta;
mu2(3:end) = -scale * delta;
mu3(3:end) =  0.5 * scale * delta;

Sigma1 = blkdiag(Sigma1_2D, 0.8*eye(d_extra));
Sigma2 = blkdiag(Sigma2_2D, 0.8*eye(d_extra));
Sigma3 = blkdiag(Sigma3_2D, 0.8*eye(d_extra));

eps = 0.05;

for k = 1:3
    A = randn(d);
    Sigma = eval(['Sigma' num2str(k)]);
    Sigma = Sigma + eps*(A*A')/d;
    Sigma = (Sigma + Sigma')/2;
    eval(['Sigma' num2str(k) ' = Sigma;']);
end

%XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

P1 = inv(Sigma1);
P2 = inv(Sigma2);
P3 = inv(Sigma3);

Pmat = NaN*ones(d,d,m);
Pmat(:,:,1) = P1;
Pmat(:,:,2) = P2;
Pmat(:,:,3) = P3;

wvec = [w1, w2, w3];
muvec = [mu1; mu2; mu3]; 

det1 = det(Sigma1);
det2 = det(Sigma2);
det3 = det(Sigma3);

detvec = [det1, det2, det3]; 

covmats = NaN*ones(d, d, m);
covmats(:,:,1) = Sigma1;
covmats(:,:,2) = Sigma2;
covmats(:,:,3) = Sigma3;

%OTHER USER INPUTS
N = 1000;
Nrep = 30;

%% Generate high quality sample and plot 
% 
% %If run for first time:
% Xgt = sampleGaussmixncomp(N, wvec, muvec', covmats);
% save('GT_20D_3C_GM.mat', 'Xgt')
% figure
% for i = 1:d
%     clf
%     histogram(Xgt(:,i))
%     title(['i = ', num2str(i)])
%     pause
% end


load  GT_20D_3C_GM.mat


%% Generate 30 independent initial conditions 
% 
% %For the first time:
% X0all = NaN*ones(N, d, Nrep);
% Y0all = NaN*ones(d, N, Nrep);
% 
% %define mean away from main support: 
% d_extra2 = d - 10;
% 
% extra = zeros(1, d_extra2);
% for i = 1:d_extra2
%     extra(i) = ((-1)^i) * (3 + 0.2*i);
% end
% 
% x0_10 = [6, -4, -6, -2 -3 4 5 3 6 0];
% x0init = [x0_10, extra];
% 
% for j = 1:Nrep 
%     X0all(:,:,j) = mvnrnd(x0init', 0.5*eye(d), N);
% 
%     Y0 = randn(d, N);
%     norms = sqrt(sum(Y0.^2,1));
%     Y0all(:,:,j) = Y0 ./ norms;
% end
% save('Init_20D_3C_GM.mat', 'X0all', 'Y0all')

load Init_20D_3C_GM.mat
% 
% figure
%  for i = 1:d
%     clf
%     histogram(Xgt(:,i))
%     hold on 
%     histogram(X0all(:,i,1))
%     title(['i = ', num2str(i)])
%     pause
% end

%% Define high level parameters for all methods. 

dt = 0.01; 
dt2 = 2*dt;
T = 2000; 
TULA = 5000;

beta = 0.1;
kstop = 300;  %based on manual inspection of histograms in a few runs. 
alphtemp = 1;  %must be 1.


savedlist = who;

%% Run ULA 

ULAtime = NaN*ones(TULA, Nrep);
ULAW1 = NaN*ones(TULA, Nrep);
ULAsliceW1 = ULAW1;

%tmp = NaN*ones(T, d);
%figure
for i = 1:Nrep
    i
    ULAS = squeeze(X0all(:,:,i));

    for k = 1:TULA
        if k < kstop
            betaULA = beta;
        else
            betaULA = 1;
        end
        tic
            gout = gradVonly_nDgaussmix_stable(ULAS, wvec, muvec, Pmat, detvec, m, N, d);
            ULAS = ULAS - dt*gout + sqrt(2*dt/betaULA)*normrnd(0, 1, [N, d]);
             ULAtime(k,i) = toc; 

        %Compute W1:
        ULAW1(k,i) = W1dist(Xgt, ULAS);  %does not capture joint structure.
        ULAsliceW1(k,i) = SliceW1dist(Xgt, ULAS, 30);

    end
end

%save('ULA_20D_3C_GM_runs.mat', 'ULAW1', 'ULAtime', 'ULAsliceW1')%, 'ULAsampsave')


%% Run annealed SMC with adaptive resampling

clearvars('-except', 'savedlist', savedlist{:})

TASMC = 500;

% Fixed annealing schedule:
% beta = 0 corresponds to q0;
% beta = 1 corresponds to the target mixture.
betaASMCvec = linspace(0, 1, TASMC + 1);

% MALA tuning parameters.
dtASMC = 0.01;
nMALAmoves = 10;  %1;

% Resample when ESS falls below this fraction of N.
ESSthreshold = 0.5;


d_extra2 = d - 10;

extra = zeros(1, d_extra2);
for ell = 1:d_extra2
    extra(ell) = ((-1)^ell) * (3 + 0.2*ell);
end

x0_10 = [6, -4, -6, -2, -3, 4, 5, 3, 6, 0];
x0init = [x0_10, extra];

q0var = 0.5;

% Storage

% Per-stage computational time.
ASMCtime = NaN*ones(TASMC, Nrep);

% Wasserstein diagnostics.
ASMCW1 = NaN*ones(TASMC, Nrep);
ASMCsliceW1 = NaN*ones(TASMC, Nrep);

% Additional diagnostics.
ASMCESS = NaN*ones(TASMC, Nrep);
ASMCaccept = NaN*ones(TASMC, Nrep);
ASMCresampled = false(TASMC, Nrep);

% Optional final equally weighted samples.
ASMCsampsave = NaN*ones(N, d, Nrep);

% Run annealed SMC

for i = 1:Nrep

    fprintf('ASMC repetition %d of %d\n', i, Nrep);

    % Initial particles are exact draws from q0.
    ASMCS = squeeze(X0all(:,:,i));

    % Initially all particles have equal weight.
    logwASMC = -log(N)*ones(N,1);

    for k = 1:TASMC

        betaOld = betaASMCvec(k);
        betaNew = betaASMCvec(k+1);
        deltaBeta = betaNew - betaOld;

        tic

        % 1. Incremental weighting

        [~, logpiCurrent] = gradVonly_nDgaussmix_stable( ...
            ASMCS, wvec, muvec, Pmat, detvec, m, N, d);

        Xdiff0 = ASMCS - x0init;

        logq0Current = ...
            -0.5*sum(Xdiff0.^2,2)/q0var ...
            -0.5*d*log(2*pi*q0var);

        % Incremental weight:
        %
        % pi_beta(x) proportional to
        % q0(x)^(1-beta) pi(x)^beta.
        logIncrement = ...
            deltaBeta*(logpiCurrent - logq0Current);

        logwASMC = logwASMC + logIncrement;

        % Stable normalisation.
        logwASMC = logwASMC - max(logwASMC);

        weightsASMC = exp(logwASMC);
        weightsASMC = weightsASMC/sum(weightsASMC);

        logwASMC = log(weightsASMC);

        % 2. Compute ESS and resample if necessary

        ASMCESS(k,i) = 1/sum(weightsASMC.^2);

        if ASMCESS(k,i) < ESSthreshold*N

            idx = stratified_resampling(weightsASMC');

            ASMCS = ASMCS(idx,:);

            % Reset weights after resampling.
            weightsASMC = ones(N,1)/N;
            logwASMC = -log(N)*ones(N,1);

            ASMCresampled(k,i) = true;
        end

        % 3. MALA mutation targeting the new intermediate density

        nAccepted = zeros(N,1);

        for move = 1:nMALAmoves

            % Current-state log density and gradient.
            [gradVCurrent, logpiCurrent] = ...
                gradVonly_nDgaussmix_stable( ...
                ASMCS, wvec, muvec, Pmat, detvec, m, N, d);

            Xdiff0 = ASMCS - x0init;

            logq0Current = ...
                -0.5*sum(Xdiff0.^2,2)/q0var ...
                -0.5*d*log(2*pi*q0var);

            logTargetCurrent = ...
                (1-betaNew)*logq0Current ...
                + betaNew*logpiCurrent;

            % Gradient of the negative log initial density.
            gradV0Current = Xdiff0/q0var;

            % Gradient of the negative log intermediate density.
            gradVIntermediate = ...
                (1-betaNew)*gradV0Current ...
                + betaNew*gradVCurrent;

            % MALA proposal.
            ASMCproposal = ...
                ASMCS ...
                - dtASMC*gradVIntermediate ...
                + sqrt(2*dtASMC)*randn(N,d);

            % Proposed-state log density and gradient.
            [gradVProposal, logpiProposal] = ...
                gradVonly_nDgaussmix_stable( ...
                ASMCproposal, wvec, muvec, ...
                Pmat, detvec, m, N, d);

            Xdiff0Proposal = ASMCproposal - x0init;

            logq0Proposal = ...
                -0.5*sum(Xdiff0Proposal.^2,2)/q0var ...
                -0.5*d*log(2*pi*q0var);

            logTargetProposal = ...
                (1-betaNew)*logq0Proposal ...
                + betaNew*logpiProposal;

            gradV0Proposal = Xdiff0Proposal/q0var;

            gradVIntermediateProposal = ...
                (1-betaNew)*gradV0Proposal ...
                + betaNew*gradVProposal;

            % MALA acceptance probability

            forwardResidual = ...
                ASMCproposal - ASMCS ...
                + dtASMC*gradVIntermediate;

            reverseResidual = ...
                ASMCS - ASMCproposal ...
                + dtASMC*gradVIntermediateProposal;

            forwardSquared = sum(forwardResidual.^2,2);
            reverseSquared = sum(reverseResidual.^2,2);

            logAcceptRatio = ...
                logTargetProposal ...
                - logTargetCurrent ...
                + (forwardSquared - reverseSquared)/(4*dtASMC);

            accept = log(rand(N,1)) < min(0, logAcceptRatio);

            ASMCS(accept,:) = ASMCproposal(accept,:);
            nAccepted = nAccepted + accept;
        end

        ASMCaccept(k,i) = mean(nAccepted/nMALAmoves);

        % Save algorithm runtime only.
        ASMCtime(k,i) = toc;

        % 4. Construct an equally weighted sample for W1 diagnostics

        if ASMCresampled(k,i)

            % Population is already equally weighted.
            ASMCdiagnosticSamps = ASMCS;

        else

            % Resample a copy only for computing W1.
            idxDiagnostic = stratified_resampling(weightsASMC');
            ASMCdiagnosticSamps = ASMCS(idxDiagnostic,:);
        end

        % Wasserstein calculations are outside the timing block,
        % as in the ULA code.
        ASMCW1(k,i) = W1dist(Xgt, ASMCdiagnosticSamps);

        ASMCsliceW1(k,i) = ...
            SliceW1dist(Xgt, ASMCdiagnosticSamps, 30);
    end

    % Store final equally weighted population

    shiftedLogWeights = logwASMC - max(logwASMC);

    finalWeights = exp(shiftedLogWeights);
    finalWeights = finalWeights/sum(finalWeights);

    idxFinal = stratified_resampling(finalWeights');

    ASMCsampsave(:,:,i) = ASMCS(idxFinal,:);
end

save('ASMC_20D_3C_GM_v2_runs.mat', ...
    'ASMCW1', ...
    'ASMCsliceW1', ...
    'ASMCtime', ...
    'ASMCESS', ...
    'ASMCaccept', ...
    'ASMCresampled', ...
    'ASMCsampsave', ...
    'betaASMCvec', ...
    'dtASMC', ...
    'TASMC', ...
    'nMALAmoves', ...
    'ESSthreshold');

%%  Run proposed method - Feynman Kac version 
clearvars('-except', 'savedlist', savedlist{:})

PROPFKtime = NaN*ones(T, Nrep);
PROPFKW1 = NaN*ones(T, Nrep);
PROPFKsliceW1 = PROPFKW1;

%tmp = NaN*ones(T, d);
%figure
for i = 1:Nrep
    i
    XS = squeeze(X0all(:,:,i));
    YS = squeeze(Y0all(:,:,i));

    for k = 1:T 
        if k < kstop
            betaPROP = beta;
            
            tic
            % 
            %VERSION 2: WITH HESSIAN-VECTOR PRODUCT 

            wy1 = sqrt(sum(YS.*YS)); % 1 x N
            idx = stratified_resampling(wy1.^alphtemp);  %resampling, new positions 
            XS = XS(idx,:);
            YS = YS(:, idx);
            %Normalisation:
            newwy = sqrt(sum(YS.*YS));
            YS = YS./repmat(newwy, [d 1]);

            [gout, HV] = gradVHessvec_nDgaussmix_stable(XS, YS', wvec, muvec, Pmat, detvec, m, N, d);
            XS = XS - dt*gout + sqrt(2*dt/betaPROP)*normrnd(0, 1, [N, d]);
            YS = YS - dt * HV';   % transpose back if YS is d x N
    
            PROPFKtime(k,i) = toc;
        else
            %Back to pure langevin 
            betaPROP = 1;
            tic
            %Using new more efficient version of gradient calc: 
            gout = gradVonly_nDgaussmix_stable(XS, wvec, muvec, Pmat, detvec, m, N, d);
            XS = XS - dt*gout + sqrt(2*dt/betaPROP)*normrnd(0, 1, [N, d]);
            PROPFKtime(k,i) = toc;
        end
        
        PROPFKW1(k,i) = W1dist(Xgt, XS); 
        PROPFKsliceW1(k,i) = SliceW1dist(Xgt, XS, 30);
    end
    % if i == 1
    %     PROPFKsampsave = XS;
    % end
end

save('PROPFK_20D_3C_GM_runs.mat', 'PROPFKW1', 'PROPFKtime', 'PROPFKsliceW1')


%% Run proposed method - Exponential weight version 

%clearvars('-except', 'savedlist', savedlist{:})

PROPEXPtime = NaN*ones(T, Nrep);
PROPEXPW1 = NaN*ones(T, Nrep);
PROPEXPsliceW1 = PROPEXPW1;

%figure
for i = 1:Nrep
    i
    XS = squeeze(X0all(:,:,i));
    YS = squeeze(Y0all(:,:,i));

      [~, ~, Hmat] = gradVandH_nDgaussmix_stable(XS, wvec, muvec, Pmat, detvec, m, N, d);
         

    for k = 1:T 
 
        if k < kstop
            betaPROP = beta;
            
            tic

            HV = squeeze(sum(Hmat .* reshape(YS, 1, size(YS,1), []), 2)); 
            YS = YS - dt * HV;   
            %normalise:
            norms = sqrt(sum(YS.*YS));
            YS = YS./repmat(norms, [d 1]);
            HVY = squeeze(sum(Hmat .* reshape(YS, 1, size(YS,1), []), 2));
            wy = exp(-dt2* sum(YS .* HVY, 1));
            idx = stratified_resampling(wy);  %resampling, new positions 
            XS = XS(idx,:);
            YS = YS(:, idx);
            [gout, ~, Hmat] = gradVandH_nDgaussmix_stable(XS, wvec, muvec, Pmat, detvec, m, N, d);
            XS = XS - dt*gout + sqrt(2*dt/betaPROP)*normrnd(0, 1, [N, d]);
            
            PROPEXPtime(k,i) = toc;
        else
            %Back to pure langevin 
            betaPROP = 1;
            tic
            %Using new more efficient version of gradient calc: 
            gout = gradVonly_nDgaussmix_stable(XS, wvec, muvec, Pmat, detvec, m, N, d);
            XS = XS - dt*gout + sqrt(2*dt/betaPROP)*normrnd(0, 1, [N, d]);
            PROPEXPtime(k,i) = toc;
        end
        
        PROPEXPW1(k,i) = W1dist(Xgt, XS);
        PROPEXPsliceW1(k,i) = SliceW1dist(Xgt, XS, 30);
     
    end
end

save('PROPEXP_20D_3C_GM_runs.mat', 'PROPEXPW1', 'PROPEXPtime', 'PROPEXPsliceW1')%, 'PROPEXPsampsave')


%% Run parallel tempering

clearvars('-except', 'savedlist', savedlist{:})

x0var = 1;

%Geometric temperature ladder:
% User inputs
R = 6;          % number of temperatures / replicas
bmax = 1.0;     % largest inverse temperature
bmin = 0.1;     % smallest inverse temperature

% Geometric ladder, decreasing from bmax to bmin
betavec = bmax * (bmin/bmax).^((0:R-1)/(R-1));

%First obtain tuned parameters, just pick one starting point:
x0 = squeeze(X0all(1,:,1))';
[~, optStepSize, optNumSteps,optMassVec] = PT_HMC_genDGM_tune(x0,x0var, muvec, Pmat, wvec,detvec, m, N, d, betavec);

%now run parallel tempering with optimised parameters + consider a variety
%of Niter lengths (no. of PT iterations which is crucial for mixing)
Burnin = 1000;
itervec = [100 500 1000 2000 3000] + Burnin + N;
PTW1 = NaN*ones(length(itervec), Nrep);
PTtime = PTW1;
PTW1slice = PTW1;

for j = 1:Nrep
    j
    x0 = squeeze(X0all(1,:,j))';
    for k = 1:length(itervec)
        nIter = itervec(k);
        tic
        out = PT_HMC_genDGM(x0,x0var, muvec, Pmat, wvec,detvec, m, N, d,optStepSize,optNumSteps,optMassVec, nIter,Burnin, betavec);
        PTsamps = out.sample500;
        PTtime(k,j) = toc; 
        PTW1(k,j) = W1dist(Xgt, PTsamps);
        PTW1slice(k,j) = SliceW1dist(Xgt, PTsamps, 30);

        % if and(k==1, j==1)
        %     PTsampsave = PTsamps;
        % end
    end
end


save('PT_20D_3C_GM_v2_runs.mat', 'PTW1', 'PTtime', 'PTW1slice', 'itervec')

