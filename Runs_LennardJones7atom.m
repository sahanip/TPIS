%this script runs Lennard jones 
%initialisations for ULA, and 2 versions of proposed method. All methods
%are run separately. 

clear all
close all

%%%%%%%%%%%%%%%%%%%% USER INPUTS %%%%%%%%%%%%%%%%%%%%%%%%
%MODEL 1: N=3, d= case
d = 2; %i.e. 2 or 3
Na = 7;  %no. atoms  
paeps = 1;  %consistent with previous works 
sigm = 1;

%known minima:
r0 = 2^(1/6);
globmin = [
    0, 0,...
    r0, 0,...
    r0/2,  sqrt(3)/2 * r0,...
   -r0/2,  sqrt(3)/2 * r0,...
   -r0, 0,...
   -r0/2, -sqrt(3)/2 * r0,...
    r0/2, -sqrt(3)/2 * r0
];


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%OTHER USER INPUTS
N = 1000;
Nrep = 30;

%% Generate 30 independent initial conditions 

% For first time: 
% X0p = globminreduc + 0.5*rand(1,d*Na-3);
% x0var = 0.001;
% 
% %For the first time:
% 
% X0all = NaN*ones(N, d*Na-3, Nrep);  %working in reduced space 
% Y0all = NaN*ones(d*Na-3, N, Nrep);
% 
% for j = 1:Nrep 
%     X0all(:,:,j) = mvnrnd(X0p', x0var*eye(d*Na-3), N);
%     Y0all(:,:,j) = rand(d*Na-3, N); %uniform on square. 
% end
% save('Init_LJ7.mat', 'X0all', 'Y0all')

load Init_LJ7.mat

%% Define high level parameters for all methods. 

dnew = d*Na-3;
dt = 10^-3;  %0.001;
dt2 = 1*dt;
T = 5000;  %total no. steps
TULA = T;

beta = 3;
betafinal = 20;
kstop = 300;  %based on manual inspection of histograms in a few runs. 
alphtemp = 1;  %must be 1.

savedlist = who;

%% Run ULA 

ULAtime = NaN*ones(TULA, Nrep);
ULAVres = NaN*ones(N, Nrep);

%tmp = NaN*ones(T, d);
%figure
for i = 1:Nrep
    i
    ULAS = squeeze(X0all(:,:,i));

    for k = 1:TULA
        if k < kstop
            betaULA = beta;
        else
            betaULA = betafinal;
        end
        tic
            [VULA, gout] = gradVonly_lj7_reduced_batch(ULAS, paeps, sigm);
            ULAS = ULAS - dt*gout + sqrt(2*dt/betaULA)*normrnd(0, 1, [N, dnew]);
            %enforce conditions on US here (positivity)
            ULAS(find(ULAS(:,1) <= 0),1) = 0.01;
            ULAS(find(ULAS(:,3) <= 0),3) = 0.01;
            ULAtime(k,i) = toc; 

    end
    %evaluate energy of generated samples: 
    ULAVres(:,i) = gradVonly_lj7_reduced_batch_nocheck(ULAS, paeps, sigm,1); %set temp to 1 here since just want to eval V
end

ZULA = [zeros(N, 2), ULAS(:,1), zeros(N,1), ULAS(:,2:end)];



%% Run TPIS - Feynman Kac version 

clearvars('-except', 'savedlist', savedlist{:})

PROPFKtime = NaN*ones(T, Nrep);
PROPFKVres = NaN*ones(N, Nrep);

%tmp = NaN*ones(T, d);
figure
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
            
            [VPROP, gout, HV] = gradVHessvec_lj7_reduced_batch(XS, YS, paeps, sigm);
            XS = XS - dt*gout + sqrt(2*dt/betaPROP)*normrnd(0, 1, [N, dnew]);
            YS = YS - dt * HV;
            %enforce conditions on US here (positivity)
            XS(find(XS(:,1) <= 0),1) = 0.01;
            XS(find(XS(:,3) <= 0),3) = 0.01;

            wy1 = sqrt(sum(YS.*YS)); % 1 x N
            idx = stratified_resampling(wy1.^alphtemp);  %resampling, new positions 
            XS = XS(idx,:);
            YS = YS(:, idx);
            %Normalisation:
            newwy = sqrt(sum(YS.*YS));
            YS = YS./repmat(newwy, [dnew 1]);
    
            PROPFKtime(k,i) = toc;
        else
            %Back to pure langevin 
            betaPROP = betafinal;
            tic
            %Using new more efficient version of gradient calc: 
            [VPROP, gout] = gradVonly_lj7_reduced_batch(XS, paeps, sigm);
            XS = XS - dt*gout + sqrt(2*dt/betaPROP)*normrnd(0, 1, [N, dnew]);
            %enforce conditions on US here (positivity)
            XS(find(XS(:,1) <= 0),1) = 0.01;
            XS(find(XS(:,3) <= 0),3) = 0.01;
            PROPFKtime(k,i) = toc;
        end
        

    end

    %evaluate energy of generated samples: 
    PROPFKVres(:,i) = gradVonly_lj7_reduced_batch_nocheck(XS, paeps, sigm,1);
end

ZPROPFK = [zeros(N, 2), XS(:,1), zeros(N,1), XS(:,2:end)];

%% Run TPIS - Exponential weight version 

clearvars('-except', 'savedlist', savedlist{:})

PROPEXPtime = NaN*ones(T, Nrep);
VPROPEXP = NaN*ones(N, Nrep);
GPROPEXP = VPROPEXP;
HMINPROPEXP = VPROPEXP;

PROPEXPVres = NaN*ones(N, Nrep);

figure
for i = 1:Nrep
    i
   XS = squeeze(X0all(:,:,i));
   YS = squeeze(Y0all(:,:,i));

    [~, ~, Hmat] = gradVandH_lj7_reduced_batch(XS,paeps, sigm);

    for k = 1:T 

        if k < kstop
            betaPROP = beta;
            
            tic
                    
            HVY = squeeze(pagemtimes(Hmat, reshape(YS, size(YS,1), 1, [])));  %form H *Y 
            wy = exp(-dt2* sum(YS .* HVY, 1));
            idx = stratified_resampling(wy);  %resampling, new positions 
            XS = XS(idx,:);
            YS = YS(:, idx);
            [VPROP, gout, Hmat] = gradVandH_lj7_reduced_batch(XS,paeps, sigm); 
            %I think above could be improved by calculating lower
            %triangular matrix for the hessian.
            XS = XS - dt*gout + sqrt(2*dt/betaPROP)*normrnd(0, 1, [N, dnew]);
            HV = squeeze(pagemtimes(Hmat, reshape(YS, size(YS,1), 1, [])));
            YS = YS - dt * HV;
            %enforce conditions on US here (positivity)
            XS(find(XS(:,1) <= 0),1) = 0.01;
            XS(find(XS(:,3) <= 0),3) = 0.01;
            %normalise:
            norms = sqrt(sum(YS.*YS));
            YS = YS./repmat(norms, [dnew 1]);
            PROPEXPtime(k,i) = toc;
        else
            %Back to pure langevin 
            betaPROP = betafinal;
            tic
            %Using new more efficient version of gradient calc: 
            [VPROP, gout, ZPROP] = gradVonly_lj7_reduced_batch(XS, paeps, sigm);
            XS = XS - dt*gout + sqrt(2*dt/betaPROP)*normrnd(0, 1, [N, dnew]);
            %enforce conditions on US here (positivity)
            XS(find(XS(:,1) <= 0),1) = 0.01;
            XS(find(XS(:,3) <= 0),3) = 0.01;
            PROPEXPtime(k,i) = toc;
        end
        
    end
    %evaluate energy of generated samples: 
    PROPEXPVres(:,i) = gradVonly_lj7_reduced_batch_nocheck(XS, paeps, sigm,1);

    %save final potentials and gradient magnitudes:
    ZPROP = [zeros(N, 2), XS(:,1), zeros(N,1), XS(:,2:end)];
     [gout, Hout, logpi] = gradHessV_lennardjones(ZPROP, paeps, sigm, d, N, Na);
    VPROPEXP(:,i) = -logpi;
    for hi = 1:N
        HMINPROPEXP(hi,i) = min(eig(Hout(:,:,hi)));
    end
    GPROPEXP(:,i) = sum(gout.^2,2);  %magnitude of gradient. 

    
end

PROPEXPtimefinal=sum(PROPEXPtime);
ZPROPEXP = ZPROP;


%% Run parallel tempering

clearvars('-except', 'savedlist', savedlist{:})


x0var = 0.001;
x0tmp = squeeze(X0all(1,:,1))';
%x0 = [0;0;x0tmp(1);0; x0tmp(2:end)];  %only if want to work in regular coordinates
x0 = x0tmp;

betavec = [20 10 3 1 0.5 0.2]/betafinal;  %final temperatures that are stable 

%First obtain tuned parameters, just pick one starting point:
[~, optStepSize, optNumSteps,optMassVec] = PT_HMC_lj7_tune(x0,x0var, paeps, sigm, N, dnew, betavec,betafinal);

%now run parallel tempering with optimised parameters + consider a variety
%of Niter lengths (no. of PT iterations which is crucial for mixing)
Burnin = 1000;
itervec = [100 500 1000 2000] + Burnin + N;
PTtime =  NaN*ones(length(itervec), 1);
PTVres = NaN*ones(N, length(itervec));

%for j = 1:Nrep
    j = 1;
    x0 = squeeze(X0all(1,:,j))';
    for k = 1:length(itervec)
        nIter = itervec(k);
        tic
         out = PT_HMC_lj7(x0,x0var, paeps, sigm, N, dnew, optStepSize,optNumSteps,optMassVec,nIter,Burnin, betavec,betafinal);
        PTsamps = out.sample500;
        PTtime(k,j) = toc; 

        %evaluate energy of generated samples: 
        PTVres(:,k) = gradVonly_lj7_reduced_batch_nocheck(PTsamps, paeps, sigm,1);

    end
%end

ZPT = [zeros(N, 2), PTsamps(:,1), zeros(N,1), PTsamps(:,2:end)];
%[gout, logpi] = gradV_lennardjones(ZPROP, paeps, sigm, d, N, Na);
[gout, Hout, logpi] = gradHessV_lennardjones(ZPT, paeps, sigm, d, N, Na);
VPT = -logpi;
HMINPT = NaN*ones(1, N);
for hi = 1:N
    HMINPT(hi) = min(eig(Hout(:,:,hi)));
end
GPT = sum(gout.^2,2);  %magnitude of gradient. 
figure
plot(VPT, GPT, 'ro')





