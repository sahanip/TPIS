function [gout, logpi] = gradVonly_nDgaussmix_stable(x, wvec, muvec, Pmat, detvec, m, N, d)

% x:  N x d
% Y:  N x d   (vectors to multiply Hessian with)
% OUTPUT:
% gout: N x d

% ---------- 1. Precompute ----------
cvec = zeros(1,m);
A = zeros(N,m);
B = zeros(N,m);
scoremat = zeros(N,d,m);

for k = 1:m
    cvec(k) = sqrt(detvec(k) * (2*pi)^d);
    
    xdiff = x - muvec(k,:);                % N x d
    Px = xdiff * Pmat(:,:,k);              % N x d
    
    B(:,k) = -0.5 * sum(Px .* xdiff, 2) - log(cvec(k));
    A(:,k) = B(:,k) + log(wvec(k));
    
    scoremat(:,:,k) = -Px;                 % score = -P(x-mu)
end

% ---------- 2. log pi ----------
mvec = max(A,[],2);
logpi = mvec + log(sum(exp(A - mvec),2));

% ---------- 3. responsibilities ----------
rmat = exp(A - logpi);   % NOTE: use A (includes weights)

% ---------- 4. gradient ----------
out = zeros(N,d);
for k = 1:m
    out = out + rmat(:,k) .* scoremat(:,:,k);
end
gout = -out;
