function [out, Wvec] = W1dist(X,Y)

%function computes W1 distance (based on ecdf) along each dimension for 2
%multivariate samples 

%INPUTS:
%X = N x d matrix for first sample
%Y = N x d matrix for second sample 

Wvec = NaN*ones(1, size(X,2));
for i = 1:size(X,2)
    x = X(:, i);
    y = Y(:, i);
    
    % Sort empirical samples
    x_sorted = sort(x);
    y_sorted = sort(y);
    
    % Empirical 1D Wasserstein-1 distance
    Wvec(i) = mean(abs(x_sorted - y_sorted));
end

out = mean(Wvec);

