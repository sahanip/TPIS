function [out, Wvec] = SliceW1dist(X, Y, nProj)
% Computes sliced Wasserstein-1 distance between two empirical samples
%
% INPUTS:
% X = N x d matrix
% Y = N x d matrix
% nProj = number of random projections (e.g. 50–200)
%
% OUTPUTS:
% out  = average sliced W1 distance
% Wvec = W1 distances for each projection

if nargin < 3
    nProj = 100; % default
end

[N, d] = size(X);

if size(Y,1) ~= N
    error('X and Y must have the same number of samples');
end

Wvec = zeros(nProj,1);

for k = 1:nProj
    % Sample random direction on unit sphere
    theta = randn(d,1);
    theta = theta / norm(theta);
    
    % Project samples
    x_proj = X * theta;
    y_proj = Y * theta;
    
    % Sort projections
    x_sorted = sort(x_proj);
    y_sorted = sort(y_proj);
    
    % 1D Wasserstein distance
    Wvec(k) = mean(abs(x_sorted - y_sorted));
end

out = mean(Wvec);
end