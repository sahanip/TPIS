%this script runs 2D entropic barrier over 30 random
%initialisations for ULA, annealed SMC, parallel tempering, and 2 versions
%of the proposed method. All methods are run separately. 

clear all
close all

x1vec = linspace(-5,5,500);
x2vec = linspace(-2,2,500);
[X1,X2] = meshgrid(x1vec, x2vec);

d = 2;
minloc = 2;
pa    = 6 / minloc^4;
pb    = 1;
pc    = 18;
pvar  = (0.42 * minloc)^2;
py    = [-1.2, -0.4, 0.4, 1.2];
ptau2 = 0.01;
peps  = 8;
yy = linspace(-2, 2, 50001)';
Hside = exp(-((yy - py).^2) / (2 * ptau2));   % 50001 x 4
Vside = pb * yy.^2 + peps * sum(Hside, 2);
[Eside, idx] = min(Vside);
yside_min = yy(idx);
% Choose chanheight so central minima near x=0, y=py(j)
% have approximately the same V-value as the side minima
chanheight = Eside - peps;
% Channel strengths
pd0 = pa * minloc^4 + pc - chanheight;
pd  = pd0 + pb * py.^2;
nogates = 4;

sumterm = zeros(size(X1));
for j = 1:nogates
    sumterm = sumterm - exp(-(X1.^2)/(2*pvar))*pd(j).*exp(-((X2 - py(j)).^2)/(2*ptau2));
end
 
newsumterm = zeros(size(X1));
for j = 1:nogates
    newsumterm = newsumterm + exp(-((X2 - py(j)).^2)/(2*ptau2));
end

Vpot = pa*(X1.^2 - minloc^2).^2 + pb*X2.^2 + sumterm + pc*exp(-(X1.^2)/(2*pvar)) + peps*newsumterm;


%OTHER USER INPUTS
N = 1000;
Nrep = 30;

%% Generate high quality sample from ULA with good initialisation 
% 
% dt = 0.001;  %0.001;
% NU = 10000;
% T = 5000;
% 
% beta = 1;
% 
% XULA = [normrnd(0,1, [NU,1]), normrnd(0, 1, [NU,1])];
% 
% for k = 2:T
%     k
%     [gout1, gout2] = four_channel_grad_hess_v2(XULA(:,1), XULA(:,2),pa, pb, pc, pvar, py,  ptau2, pd0,peps, minloc);
%     XULA = XULA - dt*[gout1, gout2] + sqrt(2*dt/beta)*normrnd(0, 1, [NU, 2]);
% end
% 
% %generate random sample of size N:
% indse = randsample(NU, N);
% Xgt = XULA(indse, :);
% 
% figure
% subplot(1,2,1)
% contour(X1,X2,V,75)
% hold on 
% plot(XULA(:,1), XULA(:,2), 'o')
% colorbar
% 
% subplot(1,2,2)
% contour(X1,X2,V,75)
% hold on 
% plot(Xgt(:,1), Xgt(:,2), 'o')
% 
% clear XULA 
% 
% save('GT_2D_entropic.mat', 'Xgt')

load GT_2D_entropic.mat

%% Generate 30 independent initial conditions 

%For the first time:

% X0all = NaN*ones(N, d, Nrep);
% Y0all = NaN*ones(d, N, Nrep);
% 
% for j = 1:Nrep 
%     X0all(:,:,j) =[normrnd(-3,0.5, [N,1]), normrnd(0, 0.5, [N,1])];
% 
%     theta = 2*pi*rand(N,1);
%     Y0 = [cos(theta)'; sin(theta)'];
%     norms = sqrt(sum(Y0.^2,1));
%     Y0all(:,:,j) = Y0 ./ norms;
% end
% save('Init_2D_entropic.mat', 'X0all', 'Y0all')

load Init_2D_entropic.mat

%% Define high level parameters for all methods. 

dt = 0.001; 
dt2 = 0.5*dt;
T = 1000;  %total no. steps
TULA = 3*T; 

beta = 0.1;
kstop = 300;  %based on manual inspection of histograms in a few runs. 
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
            gout = gradVonly_2Dentropic(ULAS, pa, pb, pc, pvar, minloc, peps, pd, py, ptau2);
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

%save('ULA_2D_entropic_runs.mat', 'ULAW1', 'ULAtime', 'ULAsliceW1', 'ULAsampsave')

figure
subplot(1,2,1)
for i = 1:Nrep
    hold on 
    plot([1:TULA]*dt, ULAW1(:,i)')
end
xlabel('model time')
ylabel('W1')
set(gca, 'FontSize', 14)

subplot(1,2,2)
for i = 1:Nrep
    hold on 
    plot(cumsum(ULAtime(:,i)), ULAW1(:,i)')
end
xlabel('run time')
ylabel('W1')
set(gca, 'FontSize', 14)

%% Run annealed SMC with adaptive resampling

clearvars('-except', 'savedlist', savedlist{:})

x0init = [-3, 0];
q0var = 0.5^2;

% The geometric path is pi_b(x) proportional to
% q0(x)^(1-b) exp(-b V(x)), from b = 0 to b = 1.
TASMC = 1000;
betaASMCvec = linspace(0, 1, TASMC + 1);

% MALA mutation parameters for the intermediate distributions.  The
% entropic-barrier potential has narrow features in its second coordinate;
% tune dtASMC using ASMCaccept if the acceptance rate is very low.
dtASMC = 5e-4;
nMALAmoves = 10;
ESSthreshold = 0.5;

ASMCtime = NaN*ones(TASMC, Nrep);
ASMCW1 = NaN*ones(TASMC, Nrep);
ASMCsliceW1 = NaN*ones(TASMC, Nrep);
ASMCESS = NaN*ones(TASMC, Nrep);
ASMCaccept = NaN*ones(TASMC, Nrep);
ASMCresampled = false(TASMC, Nrep);
ASMCsampsave = NaN*ones(N, d, Nrep);

for i = 1:Nrep

    fprintf('ASMC repetition %d of %d\n', i, Nrep);

    ASMCS = squeeze(X0all(:,:,i));
    logwASMC = -log(N)*ones(N,1);

    for k = 1:TASMC

        betaOld = betaASMCvec(k);
        betaNew = betaASMCvec(k+1);
        deltaBeta = betaNew - betaOld;

        tic

        % Incremental weighting for pi_b(x) proportional to
        % q0(x)^(1-b) exp(-b V(x)).
        logpiCurrent = logpi_2Dentropic( ...
            ASMCS, pa, pb, pc, pvar, minloc, peps, pd, py, ptau2);

        Xdiff0 = ASMCS - x0init;
        logq0Current = ...
            -0.5*sum(Xdiff0.^2,2)/q0var ...
            -0.5*d*log(2*pi*q0var);

        logwASMC = logwASMC + ...
            deltaBeta*(logpiCurrent - logq0Current);

        % Stable weight normalisation.
        logwASMC = logwASMC - max(logwASMC);
        weightsASMC = exp(logwASMC);
        weightsASMC = weightsASMC/sum(weightsASMC);
        logwASMC = log(weightsASMC);

        ASMCESS(k,i) = 1/sum(weightsASMC.^2);

        if ASMCESS(k,i) < ESSthreshold*N
            idx = stratified_resampling(weightsASMC');
            ASMCS = ASMCS(idx,:);

            weightsASMC = ones(N,1)/N;
            logwASMC = -log(N)*ones(N,1);
            ASMCresampled(k,i) = true;
        end

        % MALA mutation targeting the new intermediate distribution.
        nAccepted = zeros(N,1);

        for move = 1:nMALAmoves

            gradVCurrent = gradVonly_2Dentropic( ...
                ASMCS, pa, pb, pc, pvar, minloc, peps, pd, py, ptau2);
            logpiCurrent = logpi_2Dentropic( ...
                ASMCS, pa, pb, pc, pvar, minloc, peps, pd, py, ptau2);

            Xdiff0 = ASMCS - x0init;
            logq0Current = ...
                -0.5*sum(Xdiff0.^2,2)/q0var ...
                -0.5*d*log(2*pi*q0var);

            logTargetCurrent = ...
                (1-betaNew)*logq0Current + betaNew*logpiCurrent;
            gradV0Current = Xdiff0/q0var;
            gradVIntermediate = ...
                (1-betaNew)*gradV0Current + betaNew*gradVCurrent;

            ASMCproposal = ASMCS ...
                - dtASMC*gradVIntermediate ...
                + sqrt(2*dtASMC)*randn(N,d);

            gradVProposal = gradVonly_2Dentropic( ...
                ASMCproposal, pa, pb, pc, pvar, minloc, peps, pd, py, ptau2);
            logpiProposal = logpi_2Dentropic( ...
                ASMCproposal, pa, pb, pc, pvar, minloc, peps, pd, py, ptau2);

            Xdiff0Proposal = ASMCproposal - x0init;
            logq0Proposal = ...
                -0.5*sum(Xdiff0Proposal.^2,2)/q0var ...
                -0.5*d*log(2*pi*q0var);

            logTargetProposal = ...
                (1-betaNew)*logq0Proposal + betaNew*logpiProposal;
            gradV0Proposal = Xdiff0Proposal/q0var;
            gradVIntermediateProposal = ...
                (1-betaNew)*gradV0Proposal + betaNew*gradVProposal;

            forwardResidual = ASMCproposal - ASMCS ...
                + dtASMC*gradVIntermediate;
            reverseResidual = ASMCS - ASMCproposal ...
                + dtASMC*gradVIntermediateProposal;

            forwardSquared = sum(forwardResidual.^2,2);
            reverseSquared = sum(reverseResidual.^2,2);

            logAcceptRatio = logTargetProposal - logTargetCurrent ...
                + (forwardSquared - reverseSquared)/(4*dtASMC);
            accept = log(rand(N,1)) < min(0, logAcceptRatio);

            ASMCS(accept,:) = ASMCproposal(accept,:);
            nAccepted = nAccepted + accept;
        end

        ASMCaccept(k,i) = mean(nAccepted/nMALAmoves);
        ASMCtime(k,i) = toc;

        % The diagnostics require an equally weighted particle cloud.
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

    shiftedLogWeights = logwASMC - max(logwASMC);
    finalWeights = exp(shiftedLogWeights);
    finalWeights = finalWeights/sum(finalWeights);
    idxFinal = stratified_resampling(finalWeights');
    ASMCsampsave(:,:,i) = ASMCS(idxFinal,:);
end

% save('ASMC_2D_entropic_runs.mat', ...
%     'ASMCW1', 'ASMCsliceW1', 'ASMCtime', 'ASMCESS', ...
%     'ASMCaccept', 'ASMCresampled', 'ASMCsampsave', ...
%     'betaASMCvec', 'dtASMC', 'TASMC', 'nMALAmoves', ...
%     'ESSthreshold', 'x0init', 'q0var');


%% Run proposed method - Feynman Kac version 

clearvars('-except', 'savedlist', savedlist{:})

PROPFKtime = NaN*ones(TULA, Nrep);
PROPFKW1 = NaN*ones(TULA, Nrep);
PROPKFsliceW1 = NaN*ones(TULA, Nrep);

%tmp = NaN*ones(T, d);
%figure
for i = 1:Nrep
    XS = squeeze(X0all(:,:,i));
    YS = squeeze(Y0all(:,:,i));

    for k = 1:TULA 
        if k < kstop
            betaPROP = beta;
            
            tic
            % 
            %WITH HESSIAN-VECTOR PRODUCT 
            
            [gout, ~, HV] = gradVHessvec_2Dentropic(XS, YS', pa, pb, pc, pvar, minloc, peps, pd, py, ptau2);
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
            gout = gradVonly_2Dentropic(XS, pa, pb, pc, pvar, minloc, peps, pd, py, ptau2);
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

%save('PROPFK_2D_entropic_runs.mat', 'PROPFKW1', 'PROPFKtime', 'PROPKFsliceW1', 'PROPFKsampsave')


%% Run proposed method - Exponential weight version 

clearvars('-except', 'savedlist', savedlist{:})

PROPEXPtime = NaN*ones(T, Nrep);
PROPEXPW1 = NaN*ones(T, Nrep);
PROPEXPsliceW1 = PROPEXPW1;

%figure
for i = 1:Nrep
    i
    XS = squeeze(X0all(:,:,i));
    YS = squeeze(Y0all(:,:,i));
    
    [~, ~, HV,H11, H12, H22] = gradVHessvec_2Dentropic(XS, YS', pa, pb, pc, pvar, minloc, peps, pd, py, ptau2);
        
    for k = 1:T 

        if k < kstop
            betaPROP = beta;
            
            tic
            YS = YS - dt * HV';   % transpose back if YS is d x N
            %normalise:
            norms = sqrt(sum(YS.*YS));
            YS = YS./[norms; norms];
            
            Y1 = YS(1,:)';
            Y2 = YS(2,:)';
            HVY1 = H11.*Y1 + H12.*Y2;
            HVY2 = H12.*Y1 + H22.*Y2;
            HVY = [HVY1, HVY2];
            wy = exp(-dt2* sum(YS .* HVY', 1));
            idx = stratified_resampling(wy);  %resampling, new positions 
            XS = XS(idx,:);
            YS = YS(:, idx);
            [gout, ~, HV,H11, H12, H22] = gradVHessvec_2Dentropic(XS, YS', pa, pb, pc, pvar, minloc, peps, pd, py, ptau2);
            XS = XS - dt*gout + sqrt(2*dt/betaPROP)*normrnd(0, 1, [N, d]);
            PROPEXPtime(k,i) = toc;
        else
            %Back to pure langevin 
            betaPROP = 1;
            tic
            %Using new more efficient version of gradient calc: 
            gout = gradVonly_2Dentropic(XS, pa, pb, pc, pvar, minloc, peps, pd, py, ptau2);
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

%save('PROPEXP_2D_entropic_runs.mat', 'PROPEXPW1', 'PROPEXPtime', 'PROPEXPsliceW1', 'PROPEXPsampsave')


%% Run parallel tempering

clearvars('-except', 'savedlist', savedlist{:})

x0var = 1;

%define temperature ladder
betavec = [1 0.6 0.2];

%First obtain tuned parameters, just pick one starting point:
x0 = squeeze(X0all(1,:,1))';
[~, optStepSize, optNumSteps,optMassVec] = PT_HMC_2Dentropic_tune(x0,x0var, pa, pb, pc, pvar, minloc, peps, pd, py, ptau2, N, d, betavec);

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
        out = PT_HMC_2Dentropic(x0,x0var, pa, pb, pc, pvar, minloc, peps, pd, py, ptau2, N, d,optStepSize,optNumSteps,optMassVec,nIter,Burnin, betavec);
        PTsamps = out.sample500;
        PTtime(k,j) = toc; 
        PTW1(k,j) = W1dist(Xgt, PTsamps);
        PTW1slice(k,j) = SliceW1dist(Xgt, PTsamps, 30);
       
        if and(k==1, j==1)
            PTsampsave = PTsamps;
        end
    end

end

[mean(PTW1,2), mean(PTW1slice, 2), mean(PTtime,2)]

%save('PT_2D_entropic_runs.mat', 'PTW1', 'PTtime', 'PTW1slice', 'itervec', 'PTsampsave')








