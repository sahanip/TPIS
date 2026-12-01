
function idx = stratified_resampling(w)
% STRATIFIED_RESAMPLING  Return indices after stratified resampling
%
%   idx = stratified_resampling(w)
%
% Input:
%   w  : [1 x N] or [N x 1] vector of normalized weights (sum(w) = 1)
%
% Output:
%   idx : [1 x N] indices of selected particles

    N = length(w);
    w = w(:)';                         % ensure row vector
    w = w / sum(w);                    % normalize (just in case)
    edges = [0, cumsum(w)];            % cumulative sum, length N+1

    % Step 1: generate stratified uniforms
    u0 = rand(1) / N;                  % random offset in [0, 1/N)
    u = u0 + (0:(N-1)) / N;            % N stratified points in [0,1)

    % Step 2: find which interval each u falls into
    idx = zeros(1, N);
    i = 1;
    for j = 1:N
        while u(j) > edges(i+1)
            i = i + 1;
        end
        idx(j) = i;
    end
end
