function [gout, HV, logpi] = gradVHessvec_nDgaussmix_stable(x, Y, wvec, muvec, Pmat, detvec, m, N, d)

% x:  N x d
% Y:  N x d   (vectors to multiply Hessian with)
% OUTPUT:
% gout: N x d
% HV:   N x d   where HV(j,:) = H(x_j) * Y(j,:)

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

% ---------- 5. Hessian-vector product ----------
HV = zeros(N,d);

for k = 1:m
    Pk = Pmat(:,:,k);
    sk = scoremat(:,:,k);      % N x d
    
    % (1) P_k * y_j term
    Py = Y * Pk';              % N x d  (since row-wise)
    
    % (2) s_k^T y term (scalar per particle)
    s_dot_y = sum(sk .* Y, 2); % N x 1
    
    % accumulate: r_k * ( Pk*y - s_k * (s_k^T y) )
    HV = HV + rmat(:,k) .* (Py - sk .* s_dot_y);
end

% final term: + (out * out^T) * y
% which becomes: (out · y) * out  (per particle)

out_dot_y = sum(out .* Y, 2);   % N x 1
HV = HV + out .* out_dot_y;