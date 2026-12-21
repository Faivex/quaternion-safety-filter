%% synthesis_revised.m
% Revised synthesis (Theorem 3 of the revised manuscript) in CVX/MOSEK,
% for cross-checking the Python results (python/design_gyro.json).
% Requires CVX with MOSEK and loadSystemParameters.m (this folder).
%
% Differences from the original quadrotor_example_0X.m synthesis:
%   * gyroscopic term  g = -J^{-1}(w x Jw)  is certified by a 2nd sector bound
%     ||g|| <= gamma_g ||w||,  gamma_g = (j_max-j_min)/(2 j_min) * omega_max
%     -> NO feedforward gyro compensation in the simulations any more
%   * reciprocal multipliers mu = 1/tau are decision variables, so for fixed
%     lambda the problem is jointly convex in (Q, Y, mu_phi, mu_g)
%   * only lambda is searched (log grid + golden section)
clc; clear;
params = loadSystemParameters();
J = diag([params.Ixx, params.Iyy, params.Izz]); Ji = inv(J);
A = [zeros(3), 0.5*eye(3); zeros(3), zeros(3)];
B = [zeros(3); Ji];
d_max = 1e-5;  Ebar = [zeros(3); d_max*Ji];
u_max = 1e-4;
theta_max = 60*pi/180; qbar = sin(theta_max/2); omega_max = 5;
gam   = sqrt(0.5*(1 - sqrt(1 - qbar^2)));
jj    = eig(J);
gam_g = (max(jj) - min(jj))/(2*min(jj)) * omega_max;
Bphi = [eye(3); zeros(3)]; Bg = [zeros(3); eye(3)]; Es = [zeros(3), eye(3)];
C1 = [eye(3), zeros(3)]; C2 = [zeros(3), eye(3)];
n = 6; m = 3;

solve = @(lam) solve_fixed_lambda(lam, A, B, Ebar, Bphi, Bg, Es, C1, C2, gam, gam_g, qbar, omega_max, u_max, n, m);

lams = logspace(-2, 2, 17); vals = -inf(size(lams));
for k = 1:numel(lams)
    r = solve(lams(k)); if r.ok, vals(k) = r.logdetQ; end
    fprintf('lambda = %8.4f   logdetQ = %8.4f\n', lams(k), vals(k));
end
[~, kb] = max(vals);
lo = log10(lams(max(kb-1,1))); hi = log10(lams(min(kb+1,numel(lams))));
g = (sqrt(5)-1)/2; f = @(l) getfield(solve(10^l), 'logdetQ');
c = hi - g*(hi-lo); d = lo + g*(hi-lo); fc = f(c); fd = f(d);
for it = 1:12
    if fc > fd, hi = d; d = c; fd = fc; c = hi - g*(hi-lo); fc = f(c);
    else,       lo = c; c = d; fc = fd; d = lo + g*(hi-lo); fd = f(d); end
end
best = solve(10^((lo+hi)/2));
fprintf('\nlambda* = %.4f, logdetQ* = %.4f, mu_phi = %.4f, mu_g = %.4f\n', ...
        best.lam, best.logdetQ, best.mu_phi, best.mu_g);
P = inv(best.Q), K = best.Y / best.Q

function r = solve_fixed_lambda(lam, A, B, Ebar, Bphi, Bg, Es, C1, C2, gam, gam_g, qbar, omega_max, u_max, n, m)
    cvx_begin sdp quiet
        cvx_solver mosek
        variable Q(n,n) symmetric
        variable Y(m,n)
        variables mu_phi mu_g
        Psi = A*Q + Q*A' + B*Y + Y'*B' + lam*Q + mu_phi*(Bphi*Bphi') + mu_g*(Bg*Bg');
        M = [Psi,          Ebar,          gam*Q*Es',      gam_g*Q*Es';
             Ebar',        -lam*eye(3),   zeros(3),       zeros(3);
             gam*Es*Q,     zeros(3),      -mu_phi*eye(3), zeros(3);
             gam_g*Es*Q,   zeros(3),      zeros(3),       -mu_g*eye(3)];
        M <= 0;
        mu_phi >= 1e-8; mu_g >= 1e-8;
        for i = 1:m
            [Q, Y(i,:)'; Y(i,:), u_max^2] >= 0;
        end
        C1*Q*C1' <= qbar^2*eye(3);
        C2*Q*C2' <= omega_max^2*eye(3);
        maximize(log_det(Q))
    cvx_end
    r.ok = any(strcmp(cvx_status, {'Solved', 'Inaccurate/Solved'}));
    r.lam = lam; r.Q = Q; r.Y = Y; r.mu_phi = mu_phi; r.mu_g = mu_g;
    if r.ok, r.logdetQ = log(det(Q)); else, r.logdetQ = -inf; end
end
