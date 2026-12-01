function [gout, logpi, H] = gradVandH_nDgaussmix_stable(x, wvec, muvec, Pmat, detvec, m, N, d)

%THIS DOES NOT COMPUTE THE HESSIAN VECTOR PRODUCT

% x:  N x d
% Y:  N x d   (vectors to multiply Hessian with)
% OUTPUT:
% gout: N x d
% logpi: N x 1
% H:    d x d x N, Hessian of V at each x_j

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

% % ---------- 5. Hessian-vector product ----------
% HV = zeros(N,d);
% 
% for k = 1:m
%     Pk = Pmat(:,:,k);
%     sk = scoremat(:,:,k);      % N x d
% 
%     % (1) P_k * y_j term
%     Py = Y * Pk';              % N x d  (since row-wise)
% 
%     % (2) s_k^T y term (scalar per particle)
%     s_dot_y = sum(sk .* Y, 2); % N x 1
% 
%     % accumulate: r_k * ( Pk*y - s_k * (s_k^T y) )
%     HV = HV + rmat(:,k) .* (Py - sk .* s_dot_y);
% end
% 
% % final term: + (out * out^T) * y
% % which becomes: (out · y) * out  (per particle)
% out_dot_y = sum(out .* Y, 2);   % N x 1
% HV = HV + out .* out_dot_y;

% ---------- 6. Full Hessian (of V) ----------
% H(:,:,j) = sum_k r_jk [ Pk - sk*sk' ] + out_j*out_j'
H = zeros(d,d,N);

% add mixture terms component-by-component
for k = 1:m
    rk = reshape(rmat(:,k), 1, 1, N);   % 1 x 1 x N
    Pk = Pmat(:,:,k);
    sk = scoremat(:,:,k);              % N x d
    
    % Pk contribution, broadcast to every page
    H = H + Pk .* rk;
    
    % subtract sk*sk' pagewise
    S1 = permute(sk, [2 3 1]);         % d x 1 x N
    S2 = permute(sk, [3 2 1]);         % 1 x d x N
    H = H - pagemtimes(S1, S2) .* rk;
end

% add outer product of the mixture score
O1 = permute(out, [2 3 1]);            % d x 1 x N
O2 = permute(out, [3 2 1]);            % 1 x d x N
H = H + pagemtimes(O1, O2);

end
