function logpi = logpi_2Dentropic(X, pa, pb, pc, pvar, minloc, peps, pd, py, ptau2)
%LOGPI_2DENTROPIC Unnormalised log-density for the entropic-barrier target.
% The potential here is identical to Vpot defined at the top of this script.

x1 = X(:,1);
x2 = X(:,2);
xBarrier = exp(-(x1.^2)/(2*pvar));

V = pa*(x1.^2 - minloc^2).^2 + pb*x2.^2 + pc*xBarrier;
for j = 1:numel(py)
    yGate = exp(-((x2 - py(j)).^2)/(2*ptau2));
    V = V - xBarrier.*pd(j).*yGate + peps*yGate;
end

logpi = -V;
end
