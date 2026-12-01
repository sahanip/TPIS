% This script runs a 50D Gaussian mixture with 3 components over 30 random
% initialisations for ULA, two versions of the proposed TPIS method, and
% PT-HMC. All methods are run separately.
%

clear all
close all


%% Define the 50D target

%
% All 50 coordinates are active:
%   - coordinates 1 and 2 retain the original three-mode geometry;
%   - coordinates 3,...,50 have component-dependent means;
%   - the 1/sqrt(i) decay prevents the separation from exploding with d.

d = 50;
m = 3;

% Fix the target across repeated executions.
rng(2026, 'twister');

% Mixture weights

w1 = 0.45;
w2 = 0.45;
w3 = 1 - w1 - w2;       % 0.10

wvec = [w1, w2, w3];

% Original two-dimensional mixture geometry

mu1_2D = [-4; 0];
mu2_2D = [ 4; 0];
mu3_2D = [ 0; 3];

Sigma1_2D = [0.6 0; 0 0.4];
Sigma2_2D = [0.6 0; 0 0.4];
Sigma3_2D = [2.0 0; 0 0.5];

% Extend the component means through all remaining dimensions

d_extra = d - 2;

delta = zeros(d_extra,1);

for ell = 1:d_extra
    delta(ell) = ((-1)^ell)*(2/sqrt(ell));
end

scale = 2;

% Every coordinate is now component-dependent.
mu1 = [mu1_2D;  scale*delta]';
mu2 = [mu2_2D; -scale*delta]';
mu3 = [mu3_2D;  0.5*scale*delta]';

muvec = [mu1; mu2; mu3];

% Component covariance matrices

% Retain the original covariance structure:
% different two-dimensional covariances, with variance 0.8 in the
% remaining coordinates.
Sigma1 = blkdiag( ...
    Sigma1_2D, ...
    0.8*eye(d_extra));

Sigma2 = blkdiag( ...
    Sigma2_2D, ...
    0.8*eye(d_extra));

Sigma3 = blkdiag( ...
    Sigma3_2D, ...
    0.8*eye(d_extra));

% Add component-specific full-dimensional covariance perturbations
%
% Dividing by d keeps the perturbation on approximately the same scale
% as dimension increases.

epsCov = 0.05;

A = randn(d);
Sigma1 = Sigma1 + epsCov*(A*A')/d;
Sigma1 = (Sigma1 + Sigma1')/2;

A = randn(d);
Sigma2 = Sigma2 + epsCov*(A*A')/d;
Sigma2 = (Sigma2 + Sigma2')/2;

A = randn(d);
Sigma3 = Sigma3 + epsCov*(A*A')/d;
Sigma3 = (Sigma3 + Sigma3')/2;

% Store covariance matrices

covmats = NaN(d,d,m);

covmats(:,:,1) = Sigma1;
covmats(:,:,2) = Sigma2;
covmats(:,:,3) = Sigma3;

% Precision matrices

Pmat = NaN(d,d,m);

% Using the backslash operator is preferable to explicitly calling inv.
Pmat(:,:,1) = Sigma1\eye(d);
Pmat(:,:,2) = Sigma2\eye(d);
Pmat(:,:,3) = Sigma3\eye(d);

% Determinants

% Cholesky-based determinant calculation is numerically more stable than
% calling det directly.

R1 = chol(Sigma1);
R2 = chol(Sigma2);
R3 = chol(Sigma3);

det1 = prod(diag(R1))^2;
det2 = prod(diag(R2))^2;
det3 = prod(diag(R3))^2;

detvec = [det1, det2, det3];

% OTHER USER INPUTS.
N = 1000;
Nrep = 30;
nSlices = 100;


%% Generate high-quality 50D sample and load it

%Run this block once to generate the ground-truth sample. Keep the target seed above fixed whenever loading the saved file in later runs.

 % %If run for first time:
 % Xgt = sampleGaussmixncomp(N, wvec, muvec', covmats);
 % save('GT_50D_3C_GM.mat', 'Xgt')

% figure
% for i = 1:d
%     clf
%     histogram(Xgt(:,i))
%     title(['i = ', num2str(i)])
%     pause
% end

load GT_50D_3C_GM.mat


%% Generate 30 independent 50D initial conditions and load them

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
% save('Init_50D_3C_GM.mat', 'X0all', 'Y0all')

load Init_50D_3C_GM.mat


%% Define high-level parameters for all methods

dt = 0.05;
dt2 = 1.2*dt;
T = 2000;
TULA = 5000;

beta = 0.1;
kstop = 400;  
alphtemp = 1; % Must be 1.

savedlist = who;


%% Run ULA

ULAtime = NaN*ones(TULA, Nrep);
ULAW1 = NaN*ones(TULA, Nrep);
ULAsliceW1 = NaN*ones(TULA, Nrep);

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
        gout = gradVonly_nDgaussmix_stable( ...
            ULAS, wvec, muvec, Pmat, detvec, m, N, d);
        ULAS = ULAS - dt*gout ...
            + sqrt(2*dt/betaULA)*normrnd(0, 1, [N, d]);
        ULAtime(k,i) = toc;

        % Compute full-space and active-space diagnostics.
        ULAW1(k,i) = W1dist(Xgt, ULAS);
        ULAsliceW1(k,i) = SliceW1dist(Xgt, ULAS, nSlices);
    end

     [i, ULAsliceW1(end,i)] 

    % if i == 1
    %     ULAsampsave = ULAS;
    % end
end

save('ULA_50D_3C_GM_v5_runs.mat', ...
    'ULAW1', 'ULAtime', 'ULAsliceW1')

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
    plot(cumsum(ULAtime(:,i)), ULAsliceW1(:,i)')
end
xlabel('run time')
ylabel('sliced W1')
set(gca, 'FontSize', 14)


%% Run proposed method - Feynman-Kac version

clearvars('-except', 'savedlist', savedlist{:})

PROPFKtime = NaN*ones(T, Nrep);
PROPFKW1 = NaN*ones(T, Nrep);
PROPFKsliceW1 = NaN*ones(T, Nrep);

for i = 1:Nrep
    i
    XS = squeeze(X0all(:,:,i));
    YS = squeeze(Y0all(:,:,i));

    for k = 1:T
        if k < kstop
            betaPROP = beta;

            tic

            % Resampling according to the tangent-vector norm.
            wy1 = sqrt(sum(YS.*YS));
            idx = stratified_resampling(wy1.^alphtemp);
            XS = XS(idx,:);
            YS = YS(:,idx);

            % Normalisation.
            newwy = sqrt(sum(YS.*YS));
            YS = YS./repmat(newwy, [d 1]);

            [gout, HV] = gradVHessvec_nDgaussmix_stable( ...
                XS, YS', wvec, muvec, Pmat, detvec, m, N, d);

            XS = XS - dt*gout ...
                + sqrt(2*dt/betaPROP)*normrnd(0, 1, [N, d]);
            YS = YS - dt*HV';

            PROPFKtime(k,i) = toc;
        else
            % Back to pure Langevin dynamics.
            betaPROP = 1;

            tic
            gout = gradVonly_nDgaussmix_stable( ...
                XS, wvec, muvec, Pmat, detvec, m, N, d);
            XS = XS - dt*gout ...
                + sqrt(2*dt/betaPROP)*normrnd(0, 1, [N, d]);
            PROPFKtime(k,i) = toc;
        end

        PROPFKW1(k,i) = W1dist(Xgt, XS);
        PROPFKsliceW1(k,i) = SliceW1dist(Xgt, XS, nSlices);
    end

    % if i == 1
    %     PROPFKsampsave = XS;
    % end
end

save('PROPFK_50D_3C_GM_v5_runs.mat', ...
    'PROPFKW1', 'PROPFKtime', ...
    'PROPFKsliceW1')

figure
subplot(1,2,1)
for i = 1:Nrep
    hold on
    plot([1:T]*dt, PROPFKW1(:,i)')
end
xlabel('model time')
ylabel('W1')
set(gca, 'FontSize', 14)

subplot(1,2,2)
for i = 1:Nrep
    hold on
    plot(cumsum(PROPFKtime(:,i)), PROPFKsliceW1(:,i)')
end
xlabel('run time')
ylabel('sliced W1')
set(gca, 'FontSize', 14)


%% Run proposed method - Exponential-weight version

% clearvars('-except', 'savedlist', savedlist{:})

PROPEXPtime = NaN*ones(T, Nrep);
PROPEXPW1 = NaN*ones(T, Nrep);
PROPEXPsliceW1 = NaN*ones(T, Nrep);

for i = 1:Nrep
    i
    XS = squeeze(X0all(:,:,i));
    YS = squeeze(Y0all(:,:,i));

    for k = 1:T
        if k < kstop
            betaPROP = beta;

            tic

            % Memory-efficient TPIS-E implementation using Hessian-vector
            % products rather than storing N full d-by-d Hessians.

            % Direction step at the current positions.
            [~, HV] = gradVHessvec_nDgaussmix_stable( ...
                XS, YS', wvec, muvec, Pmat, detvec, m, N, d);

            YS = YS - dt*HV';

            % Normalise directions.
            norms = sqrt(sum(YS.*YS,1));
            YS = YS./repmat(norms, [d 1]);

            % Re-evaluate H*Y after the direction update and form the
            % directional curvature Y' H Y.
            [~, HVY] = gradVHessvec_nDgaussmix_stable( ...
                XS, YS', wvec, muvec, Pmat, detvec, m, N, d);

            directionalCurvature = sum(YS.*HVY',1);
            wy = exp(-dt2*directionalCurvature);

            idx = stratified_resampling(wy);
            XS = XS(idx,:);
            YS = YS(:,idx);

            % Langevin step after resampling.
            gout = gradVonly_nDgaussmix_stable( ...
                XS, wvec, muvec, Pmat, detvec, m, N, d);

            XS = XS - dt*gout ...
                + sqrt(2*dt/betaPROP)*normrnd(0, 1, [N, d]);

            PROPEXPtime(k,i) = toc;
        else
            % Back to pure Langevin dynamics.
            betaPROP = 1;

            tic
            gout = gradVonly_nDgaussmix_stable( ...
                XS, wvec, muvec, Pmat, detvec, m, N, d);
            XS = XS - dt*gout ...
                + sqrt(2*dt/betaPROP)*normrnd(0, 1, [N, d]);
            PROPEXPtime(k,i) = toc;
        end

        PROPEXPW1(k,i) = W1dist(Xgt, XS);
        PROPEXPsliceW1(k,i) = SliceW1dist(Xgt, XS, nSlices);
    end
    [i, PROPEXPsliceW1(end,i)] 
    % if i == 1
    %     PROPEXPsampsave = XS;
    % end
end

save('PROPEXP_50D_3C_GM_v5_runs.mat', ...
    'PROPEXPW1', 'PROPEXPtime', ...
    'PROPEXPsliceW1')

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
    plot(cumsum(PROPEXPtime(:,i)), PROPEXPsliceW1(:,i)')
end
xlabel('run time')
ylabel('sliced W1')
set(gca, 'FontSize', 14)


%% Run parallel tempering

clearvars('-except', 'savedlist', savedlist{:})

x0var = 1;

%define temperature ladder
betavec = [1.00, 0.80, 0.60, 0.45, 0.30, 0.20];

% Obtain tuned HMC parameters for the 50D target.
x0 = squeeze(X0all(1,:,1))';
[~, optStepSize, optNumSteps, optMassVec] = ...
    PT_HMC_genDGM_tune(x0, x0var, muvec, Pmat, wvec, detvec, m, N, d, betavec);

% Run parallel tempering with optimised parameters and several iteration
% lengths.
Burnin = 1000;
itervec = [100 500 1000 2000 3000] + Burnin + N;

PTW1 = NaN*ones(length(itervec), Nrep);
PTtime = NaN*ones(length(itervec), Nrep);
PTW1slice = NaN*ones(length(itervec), Nrep);
PTW1sliceActive = NaN*ones(length(itervec), Nrep);

for j = 1:Nrep
    j
    x0 = squeeze(X0all(1,:,j))';

    for k = 1:length(itervec)
        nIter = itervec(k);

        tic
        out = PT_HMC_genDGM(x0, x0var, muvec, Pmat, wvec, detvec, ...
            m, N, d, optStepSize, optNumSteps, optMassVec, ...
            nIter, Burnin, betavec);
        PTsamps = out.sample500;
        PTtime(k,j) = toc;

        PTW1(k,j) = W1dist(Xgt, PTsamps);
        PTW1slice(k,j) = SliceW1dist(Xgt, PTsamps, nSlices);
     
    end
end

[mean(PTW1,2), mean(PTW1slice,2), mean(PTtime,2)]

save('PT_50D_3C_GM_v5_runs.mat', ...
    'PTW1', 'PTtime', 'PTW1slice', 'itervec')
