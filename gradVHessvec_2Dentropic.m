
function [gradV, logpi, HVY, H11, H12, H22] = gradVHessvec_2Dentropic(X, Y, pa, pb, pc, pvar, minloc, peps, pd, py, ptau2)
%FOUR_CHANNEL_GRAD_LOGPI_HVP
%
% Computes grad V(X), log pi(X), and Hessian-vector product H_V(X) Y
% for the potential
%
% V = pa*(X1.^2 - minloc^2).^2 ...
%     + pb*X2.^2 ...
%     + sumterm ...
%     + pc*exp(-(X1.^2)/(2*pvar)) ...
%     + peps*newsumterm
%
% where
%
% sumterm = - sum_j pd(j) exp(-X1^2/(2*pvar))
%                         exp(-(X2-py(j))^2/(2*ptau2))
%
% newsumterm = sum_j exp(-(X2-py(j))^2/(2*ptau2))
%
% INPUTS:
%   X      : N x 2 matrix of evaluation points
%   Y      : N x 2 matrix of vectors for Hessian-vector product
%   pa,pb,pc,pvar,minloc,peps,pd,py,ptau2 : model parameters
%
% OUTPUTS:
%   gradV  : N x 2 matrix, grad V evaluated at X
%   logpi  : N x 1 vector, unnormalised log density = -V
%   HVY    : N x 2 matrix, Hessian-vector product H_V(X) Y

    % Ensure column vectors
    pd = pd(:);
    py = py(:);

    nogates = numel(py);

    X1 = X(:,1);
    X2 = X(:,2);

    Y1 = Y(:,1);
    Y2 = Y(:,2);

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
    % Gradient initialisation
    %% ------------------------------------------------------------

    grad1 = zeros(N,1);
    grad2 = zeros(N,1);

    % Quartic term: pa*(x1^2 - minloc^2)^2
    grad1 = grad1 + 4*pa*X1.*(X1.^2 - minloc^2);

    % Quadratic y term: pb*x2^2
    grad2 = grad2 + 2*pb*X2;

    % Gaussian bump: pc*exp(-x1^2/(2*pvar))
    grad1 = grad1 - pc*(X1./pvar).*A;

    %% ------------------------------------------------------------
    % Hessian entries initialisation
    %% ------------------------------------------------------------

    H11 = zeros(N,1);
    H12 = zeros(N,1);
    H22 = zeros(N,1);

    % Quartic Hessian
    H11 = H11 + 12*pa*X1.^2 - 4*pa*minloc^2;

    % Quadratic y Hessian
    H22 = H22 + 2*pb;

    % Gaussian bump Hessian
    H11 = H11 + pc*A.*((X1.^2)./(pvar^2) - 1/pvar);

    %% ------------------------------------------------------------
    % sumterm and newsumterm contributions
    %% ------------------------------------------------------------

    for j = 1:nogates

        c = X2 - py(j);

        B = exp(-(c.^2) ./ (2*ptau2));

        AB = A .* B;

        %% -------------------------------
        % sumterm_j = -pd(j)*A*B
        %% -------------------------------

        sumterm = sumterm - pd(j)*AB;

        % Gradient of sumterm_j
        grad1 = grad1 + pd(j)*AB.*(X1./pvar);
        grad2 = grad2 + pd(j)*AB.*(c./ptau2);

        % Hessian of sumterm_j
        H11 = H11 + pd(j)*AB.*(1/pvar - (X1.^2)./(pvar^2));

        H22 = H22 + pd(j)*AB.*(1/ptau2 - (c.^2)./(ptau2^2));

        H12 = H12 - pd(j)*AB.*(X1.*c)./(pvar*ptau2);

        %% -------------------------------
        % newsumterm_j = B
        %% -------------------------------

        newsumterm = newsumterm + B;

        % Gradient of peps*newsumterm_j
        grad2 = grad2 - peps*B.*(c./ptau2);

        % Hessian of peps*newsumterm_j
        H22 = H22 + peps*B.*((c.^2)./(ptau2^2) - 1/ptau2);

    end

    %% ------------------------------------------------------------
    % Combine outputs
    %% ------------------------------------------------------------

    V = V_quartic + V_yquad + sumterm + V_bump + peps*newsumterm;

    gradV = [grad1, grad2];

    logpi = -V;

    % Hessian-vector product:
    %
    % [H11 H12] [Y1]
    % [H12 H22] [Y2]
    %
    HVY1 = H11.*Y1 + H12.*Y2;
    HVY2 = H12.*Y1 + H22.*Y2;

    HVY = [HVY1, HVY2];

end

