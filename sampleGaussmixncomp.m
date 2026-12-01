function X = sampleGaussmixncomp(N, weights, means, covariances)

%generates a sample from an arbitrary dimension gaussian mixture with
%arbitrary number of coefficients. 

% Inputs:
%   N            - number of samples to generate
%   weights      - 1 x K vector of mixture weights (sum to 1)
%   means        - D x K matrix (each column is a mean vector)
%   covariances  - D x D x K array of covariance matrices
%
% Output:
%   X            - N x D matrix of generated samples

    K = length(weights);
    D = size(means, 1);

    % Sanity check
    if abs(sum(weights) - 1) > 1e-8
        error('Weights must sum to 1');
    end

    % Step 1: sample component indices
    edges = [0, cumsum(weights)];
    edges(end) = 1; % ensure numerical stability
    u = rand(N, 1);
    component_idx = discretize(u, edges);

    % Step 2: sample from each component
    X = zeros(N, D);

    for k = 1:K
        idx = (component_idx == k);
        nk = sum(idx);

        if nk > 0
            X(idx, :) = mvnrnd(means(:, k)', covariances(:, :, k), nk);
        end
    end
end