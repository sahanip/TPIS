function [V, G, z] = gradVonly_lj7_reduced_batch_nocheck(X, epsilon, sigma, betaV)
%same as gradVonly_lj7_reduced_batch except doesn't produce error for the
%conditions on X1 and X3.  ALSO IMPORTANT: IT TAKES IN betaV WHICH IS THE
%beta in \pi = e^{-beta V}, i.e. it's not necessarily assumed that the
%target is beta =1.

% LJ7_REDUCED_BATCH
% Batched reduced 2D Lennard-Jones potential for 7 atoms, with direct
% Hessian-vector products.
%
% Coordinates for each row of X:
%   q = [rho, xi3, eta3, xi4, eta4, xi5, eta5, xi6, eta6, xi7, eta7]
%
% Gauge:
%   z1 = (0, 0)
%   z2 = (rho, 0)
%   z3 = (xi3, eta3), ..., z7 = (xi7, eta7)
%
% Inputs:
%   X       : N x 11 matrix of reduced coordinates
%   epsilon : LJ well-depth parameter, optional, default 1
%   sigma   : LJ length-scale parameter, optional, default 1
%
% Outputs:
%   V  : N x 1 vector of potentials
%   G  : N x 11 matrix of gradients, one row per point
%   z  : N x 7 x 2 array of reconstructed atom coordinates
%

    if nargin < 3 || isempty(epsilon)
        epsilon = 1.0;
    end
    if nargin < 4 || isempty(sigma)
        sigma = 1.0;
    end

    if size(X,2) ~= 11
        error('X must be an N x 11 matrix.');
    end

    N = size(X,1);

    % if any(X(:,1) <= 0)
    %     error('Invalid chart point: all rho values X(:,1) must be > 0.');
    % end
    % 
    % if any(X(:,3) <= 0)
    %     error('Invalid chart point: all eta3 values X(:,3) must be > 0 to fix reflection.');
    % end

    natoms = 7;
    d = 11;

    % q-coordinate map for atom coordinates. A zero entry means that
    % coordinate is gauge-fixed and has no reduced coordinate.
    qx = [0, 1, 2, 4, 6, 8, 10];
    qy = [0, 0, 3, 5, 7, 9, 11];

    % Reconstruct atom coordinates as N x 7 arrays.
    Zx = zeros(N, natoms);
    Zy = zeros(N, natoms);

    Zx(:,2) = X(:,1);
    for atom = 3:natoms
        Zx(:,atom) = X(:, qx(atom));
        Zy(:,atom) = X(:, qy(atom));
    end


    V = zeros(N,1);
    G = zeros(N,d);

    sig2 = sigma^2;

    % Pairwise Lennard-Jones contributions.
    for i = 1:natoms-1
        for j = i+1:natoms

            dx = Zx(:,i) - Zx(:,j);
            dy = Zy(:,i) - Zy(:,j);
            r2 = dx.^2 + dy.^2;

            if any(r2 <= 0)
                error('Collision detected: at least one pair distance is zero.');
            end

            sr2 = sig2 ./ r2;
            sr6 = sr2.^3;
            sr12 = sr6.^2;

            % Pair potential phi(r) = 4 epsilon [(sigma/r)^12 - (sigma/r)^6]
            phi = 4.0 * epsilon * (sr12 - sr6);
            V = V + phi;

            % Gradient coefficient g = phi'(r)/r.
            % Equivalent to 24 epsilon (sr6 - 2 sr12) / r^2.
            g = 24.0 * epsilon * (sr6 - 2.0*sr12) ./ r2;

            gx = g .* dx;
            gy = g .* dy;

            % Add B'*(g*Delta) to the reduced-coordinate gradient.
            if qx(i) > 0
                G(:, qx(i)) = G(:, qx(i)) + gx;
            end
            if qy(i) > 0
                G(:, qy(i)) = G(:, qy(i)) + gy;
            end
            if qx(j) > 0
                G(:, qx(j)) = G(:, qx(j)) - gx;
            end
            if qy(j) > 0
                G(:, qy(j)) = G(:, qy(j)) - gy;
            end

        end
    end


    if nargout >= 4
        z = zeros(N, natoms, 2);
        z(:,:,1) = Zx;
        z(:,:,2) = Zy;
    end

    V = betaV*V;
    G = betaV*G;
