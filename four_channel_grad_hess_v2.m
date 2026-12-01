%same as four_channel_grad_hess but it includes an additional input
%parameter for more flexibility. Model is same however. 

function [dVdx, dVdy, dVxx, dVxy, dVyy] = four_channel_grad_hess_v2(x, y, pa, pb, pc, pvar, py, ptau2, pd0, peps, minloc)

    % Ensure column vectors
    x = x(:);
    y = y(:);

    % Channel strengths
    Dj = pd0 + pb * py.^2;

    % -------------------------
    % Precompute common terms
    % -------------------------

    % R(x)
    R = exp(-x.^2/(2*pvar));              
    Rx = (-x/pvar) .* R;                  
    Rxx = ((x.^2/pvar^2) - (1/pvar)) .* R;

    % % Expand y to N x K
    % Y = y - py;                           
    % 
    % H = exp(-(Y.^2)/(2*ptau2));           
    % 
    % Hy  = -(Y/ptau2) .* H;                
    % Hyy = ((Y.^2/ptau2^2) - (1/ptau2)) .* H;
    % 
    % % -------------------------
    % % Sums (original)
    % % -------------------------
    % 
    % S0 = sum(Dj .* H, 2);
    % S1 = sum(Dj .* Hy, 2);
    % S2 = sum(Dj .* Hyy, 2);
    % 
    % % -------------------------
    % % NEW: epsilon sums
    % % -------------------------
    % 
    % Se0 = sum(H, 2);
    % Se1 = sum(Hy, 2);
    % Se2 = sum(Hyy, 2);
    % Expand y
    Y = y - py;
    
    % log H
    A = -(Y.^2)/(2*ptau2);
    
    % log-sum-exp stabilization
    m = max(A, [], 2);
    E = exp(A - m);
    
    % First derivative factors
    G  = -(Y/ptau2);
    G2 = (Y.^2/ptau2^2) - (1/ptau2);
    
    % Stable sums
    Se0 = exp(m) .* sum(E, 2);
    S0  = exp(m) .* sum(Dj .* E, 2);
    
    Se1 = exp(m) .* sum(E .* G, 2);
    S1  = exp(m) .* sum(Dj .* E .* G, 2);
    
    Se2 = exp(m) .* sum(E .* G2, 2);
    S2  = exp(m) .* sum(Dj .* E .* G2, 2);

    % -------------------------
    % Gradient
    % -------------------------

    % dV/dx (unchanged)
    dVdx = 4*pa*x.*(x.^2 - minloc^2) + Rx .* (pc - S0);

    % dV/dy (ADD epsilon term)
    dVdy = 2*pb*y - R .* S1 + peps * Se1;

    % -------------------------
    % Hessian
    % -------------------------

    % d2V/dx2 (unchanged)
    dVxx = 4*pa*(3*x.^2 - minloc^2) + Rxx .* (pc - S0);

    % d2V/dy2 (ADD epsilon term)
    dVyy = 2*pb - R .* S2 + peps * Se2;

    % mixed derivative (unchanged)
    dVxy = -Rx .* S1;

end