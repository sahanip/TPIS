%this script runs a 2D Gaussian mixture with 4 components over 30 random
%initialisations for ULA, ASMC, parallel tempering, and 2 versions of the
%proposed method. All methods
%are run separately. 

clear all
close all

x1vec = linspace(-2,14,500);
x2vec = linspace(-2,14,500);

[X1,X2] = meshgrid(x1vec, x2vec);

d = 2;
m = 4; % number of components

% weights (1 x m)
w1 = 1/3; 
w2 = 1/6; 
w3 = 1/3;
w4 = 1/6;

% means (m x 2)
mu1 = [3 3];
mu2 = [9 10];
mu3 = [2 2];
mu4 = [10 4];

% covariance matrices (2 x 2 x m)
Sigma1 = 0.7*[1 -0.8377; -0.8377 1];
Sigma2 = 0.7*[1 0.8377; 0.8377 1];
Sigma3 = Sigma1;
Sigma4 = 2*[1 -0.6701; -0.6701 1];

%XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

P1 = inv(Sigma1);
P2 = inv(Sigma2);
P3 = inv(Sigma3);
P4 = inv(Sigma4);

Pmat = NaN*ones(d,d,m);
Pmat(:,:,1) = P1;
Pmat(:,:,2) = P2;
Pmat(:,:,3) = P3;
Pmat(:,:,4) = P4;

wvec = [w1, w2,w3,w4];
muvec = [mu1; mu2; mu3; mu4]; 

det1 = det(Sigma1);
det2 = det(Sigma2);
det3 = det(Sigma3);
det4 = det(Sigma4);

detvec = [det1, det2, det3, det4]; 

covmats = NaN*ones(d, d, m);
covmats(:,:,1) = Sigma1;
covmats(:,:,2) = Sigma2;
covmats(:,:,3) = Sigma3;
covmats(:,:,4) = Sigma4;

%OTHER USER INPUTS
N = 1000;
Nrep = 30;

%% Generate high quality sample and plot 

% %If run for first time:
%Xgt = sampleGaussmixncomp(N, wvec, muvec', covmats);
%save('GT_2D_4C_GM.mat', 'Xgt')

load  GT_2D_4C_GM.mat

%PLOTTING 
% %plot bivariate contours
% figure
% plot(Xgt(:,1), Xgt(:,2), 'o')
% xlabel('x1')
% ylabel('x2')
% xlims = xlim;
% ylims = ylim;
% 
% 
% %EXTRA PLOTTING
% Vplot = NaN*ones(size(X1));
% for i = 1:length(x1vec)
%     for j = 1:length(x2vec)
%         %[~,  Vplot(i,j)] = gradV_nDgaussmix_stable([X1(i,j), X2(i,j)], wvec, muvec ,Pmat, detvec, m, 1, d);
%         [~, Vplot(i,j)] = gradVonly_nDgaussmix_stable([X1(i,j), X2(i,j)], wvec, muvec, Pmat, detvec, m, 1, d);
%     end
% end
% 
% figure
% subplot(1,2,1)
% contour(X1,X2,Vplot,75)
% colorbar
% 
% subplot(1,2,2)
% surf(X1, X2, -Vplot, 'EdgeColor', 'none');

%% Generate 30 independent initial conditions 

%For the first time:

% X0all = NaN*ones(N, d, Nrep);
% Y0all = NaN*ones(d, N, Nrep);
% 
% for j = 1:Nrep 
%     X0all(:,:,j) = mvnrnd([-6, -2]', 0.5*eye(d), N);
% 
%     Y0 = randn(d, N);
%     norms = sqrt(sum(Y0.^2,1));
%     Y0all(:,:,j) = Y0 ./ norms;
% end
% save('Init_2D_4C_GM.mat', 'X0all', 'Y0all')

load Init_2D_4C_GM.mat

%% Define high level parameters for all methods. 

dt = 0.001; 
dt2 = 1.2*dt;
T = 7000; 
TULA = 14000;

beta = 0.2;
kstop = 2500;  %based on manual inspection of histograms in a few runs. 
alphtemp = 1;  %must be 1.


savedlist = who;

%% Run ULA 

ULAtime = NaN*ones(TULA, Nrep);
ULAW1 = NaN*ones(TULA, Nrep);
ULAsliceW1 =ULAW1; 

%tmp = NaN*ones(T, d);
%figure
for i = 1:Nrep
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
    if i == 1
        ULAsampsave = ULAS;
    end
end

%save('ULA_2D_4C_GM_runs.mat', 'ULAW1', 'ULAtime', 'ULAsliceW1', 'ULAsampsave')


%% Run annealed SMC with adaptive resampling

clearvars('-except', 'savedlist', savedlist{:})

% Number of intermediate annealing distributions.
TASMC = 800;

% Fixed annealing schedule. beta = 0 corresponds to q0 and beta = 1
% corresponds to the four-component Gaussian-mixture target.
betaASMCvec = linspace(0, 1, TASMC + 1);

% MALA mutation parameters. MALA is Metropolis corrected, so a larger step
% than the ULA step can be used, but the acceptance rates below should be
% checked when tuning this value.
dtASMC = 0.01;
nMALAmoves = 10;

% Resample when the effective sample size is below this fraction of N.
ESSthreshold = 0.5;

x0init = [-6, -2];
q0var = 0.5;

% Storage.
ASMCtime = NaN*ones(TASMC, Nrep);
ASMCW1 = NaN*ones(TASMC, Nrep);
ASMCsliceW1 = NaN*ones(TASMC, Nrep);
ASMCESS = NaN*ones(TASMC, Nrep);
ASMCaccept = NaN*ones(TASMC, Nrep);
ASMCresampled = false(TASMC, Nrep);
ASMCsampsave = NaN*ones(N, d, Nrep);

for i = 1:Nrep

    fprintf('ASMC repetition %d of %d\n', i, Nrep);

    % Use exactly the same initial population as the other particle methods.
    ASMCS = squeeze(X0all(:,:,i));

    % Initially all particles have equal weight.
    logwASMC = -log(N)*ones(N,1);

    for k = 1:TASMC

        betaOld = betaASMCvec(k);
        betaNew = betaASMCvec(k+1);
        deltaBeta = betaNew - betaOld;

        tic

        % 1. Incremental weighting for the geometric annealing path
        %
        % pi_beta(x) proportional to q0(x)^(1-beta) pi(x)^beta.
        [~, logpiCurrent] = gradVonly_nDgaussmix_stable( ...
            ASMCS, wvec, muvec, Pmat, detvec, m, N, d);

        Xdiff0 = ASMCS - x0init;
        logq0Current = ...
            -0.5*sum(Xdiff0.^2,2)/q0var ...
            -0.5*d*log(2*pi*q0var);

        logIncrement = ...
            deltaBeta*(logpiCurrent - logq0Current);

        logwASMC = logwASMC + logIncrement;

        % Stable normalization of the particle weights.
        logwASMC = logwASMC - max(logwASMC);
        weightsASMC = exp(logwASMC);
        weightsASMC = weightsASMC/sum(weightsASMC);
        logwASMC = log(weightsASMC);

        % 2. Compute ESS and resample when necessary.
        ASMCESS(k,i) = 1/sum(weightsASMC.^2);

        if ASMCESS(k,i) < ESSthreshold*N

            idx = stratified_resampling(weightsASMC');
            ASMCS = ASMCS(idx,:);

            % Resampling produces an equally weighted population.
            weightsASMC = ones(N,1)/N;
            logwASMC = -log(N)*ones(N,1);
            ASMCresampled(k,i) = true;
        end

        % 3. MALA mutation targeting the new intermediate distribution.
        nAccepted = zeros(N,1);

        for move = 1:nMALAmoves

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

            % Gradient of -log q0(x).
            gradV0Current = Xdiff0/q0var;

            % Gradient of the negative log intermediate density.
            gradVIntermediate = ...
                (1-betaNew)*gradV0Current ...
                + betaNew*gradVCurrent;

            % MALA proposal with covariance 2*dtASMC*I_d.
            ASMCproposal = ...
                ASMCS ...
                - dtASMC*gradVIntermediate ...
                + sqrt(2*dtASMC)*randn(N,d);

            [gradVProposal, logpiProposal] = ...
                gradVonly_nDgaussmix_stable( ...
                ASMCproposal, wvec, muvec, Pmat, detvec, m, N, d);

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

            % Forward and reverse Gaussian proposal residuals.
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
        ASMCtime(k,i) = toc;

        % 4. Form an equally weighted copy for the W1 diagnostics.
        if ASMCresampled(k,i)
            ASMCdiagnosticSamps = ASMCS;
        else
            idxDiagnostic = stratified_resampling(weightsASMC');
            ASMCdiagnosticSamps = ASMCS(idxDiagnostic,:);
        end

        ASMCW1(k,i) = W1dist(Xgt, ASMCdiagnosticSamps);
        ASMCsliceW1(k,i) = ...
            SliceW1dist(Xgt, ASMCdiagnosticSamps, 30);
    end

    % Save a final equally weighted sample for each independent run.
    shiftedLogWeights = logwASMC - max(logwASMC);
    finalWeights = exp(shiftedLogWeights);
    finalWeights = finalWeights/sum(finalWeights);

    idxFinal = stratified_resampling(finalWeights');
    ASMCsampsave(:,:,i) = ASMCS(idxFinal,:);
end

save('ASMC_2D_4C_GM_runs.mat', ...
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



%% Run proposed method - Feynman Kac version 

clearvars('-except', 'savedlist', savedlist{:})

PROPFKtime = NaN*ones(TULA, Nrep);
PROPFKW1 = NaN*ones(TULA, Nrep);
PROPKFsliceW1 = NaN*ones(TULA, Nrep);

%tmp = NaN*ones(T, d);
%figure
for i = 1:Nrep
    i
    XS = squeeze(X0all(:,:,i));
    YS = squeeze(Y0all(:,:,i));

    for k = 1:TULA 
        if k < kstop
            betaPROP = beta;
            
            tic
            % 
            %VERSION 2: WITH HESSIAN-VECTOR PRODUCT 
            
            [gout, HV] = gradVHessvec_nDgaussmix_stable(XS, YS', wvec, muvec, Pmat, detvec, m, N, d);
            XS = XS - dt*gout + sqrt(2*dt/betaPROP)*normrnd(0, 1, [N, d]);
            YS = YS - dt * HV';   % transpose back if YS is d x N

            wy1 = sqrt(sum(YS.*YS)); % 1 x N
            idx = stratified_resampling(wy1.^alphtemp);  %resampling, new positions 
            XS = XS(idx,:);
            YS = YS(:, idx);
            %Normalisation:
            newwy = sqrt(sum(YS.*YS));
            YS = YS./repmat(newwy, [d 1]);
    
           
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
        PROPKFsliceW1(k,i) = SliceW1dist(Xgt, XS, 30);
    end

    if i == 1
        PROPFKsampsave = XS;
    end
end

%save('PROPFK_2D_4C_GM_runs.mat', 'PROPFKW1', 'PROPFKtime', 'PROPKFsliceW1', 'PROPFKsampsave')


%% Run proposed method - Exponential weight version 

clearvars('-except', 'savedlist', savedlist{:})

PROPEXPtime = NaN*ones(T, Nrep);
PROPEXPW1 = NaN*ones(T, Nrep);
PROPEXPsliceW1 = PROPEXPW1;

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
            YS = YS./[norms; norms];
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

    if i == 1
        PROPEXPsampsave = XS;
    end
end


%save('PROPEXP_2D_4C_GM_runs.mat', 'PROPEXPW1', 'PROPEXPtime', 'PROPEXPsliceW1', 'PROPEXPsampsave')

figure
subplot(1,2,1)
for i = 1:Nrep
    hold on 
    plot([1:T]*dt, PROPEXPW1(:,i)')
end
xlabel('model time')
ylabel('W1')
set(gca, 'FontSize', 14)

subplot(1,2,2)
for i = 1:Nrep
    hold on 
    plot(cumsum(PROPEXPtime(:,i)), PROPEXPW1(:,i)')
end
xlabel('run time')
ylabel('W1')
set(gca, 'FontSize', 14)

%% Run parallel tempering

clearvars('-except', 'savedlist', savedlist{:})

x0var = 1;
%temperature ladder
betavec = [1 0.6 0.2];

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

        if and(k==2, j==1)
            PTsampsave = PTsamps;
        end
    end
    
end


%save('PT_2D_4C_GM_runs.mat', 'PTW1', 'PTtime', 'PTW1slice', 'itervec', 'PTsampsave')





