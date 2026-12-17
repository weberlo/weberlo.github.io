export const MUS = Object.freeze([0.344, 0.387, 0.430, 0.473, 0.516]);
export const COLORS = Object.freeze(['#13766b', '#326fae', '#7954a7', '#9d530f', '#ad466c']);

// The same endpoint task and 0.005 RK4 step used by the numerical pilot.
export function integrate(mu, x0, v0, horizon = 5, step = 0.005) {
  if (![mu, x0, v0, horizon, step].every(Number.isFinite) || horizon <= 0 || step <= 0) {
    throw new Error('Finite states and positive horizon/step required.');
  }
  const n = Math.ceil(horizon / step), h = horizon / n;
  const x = new Float64Array(n + 1), v = new Float64Array(n + 1);
  x[0] = x0; v[0] = v0;
  const acceleration = (a, b) => -a + mu * (1 - a * a) * b;
  for (let k = 0; k < n; k++) {
    const a = x[k], b = v[k];
    const k1x = b, k1v = acceleration(a, b);
    const k2x = b + h * k1v / 2, k2v = acceleration(a + h * k1x / 2, b + h * k1v / 2);
    const k3x = b + h * k2v / 2, k3v = acceleration(a + h * k2x / 2, b + h * k2v / 2);
    const k4x = b + h * k3v, k4v = acceleration(a + h * k3x, b + h * k3v);
    x[k + 1] = a + h * (k1x + 2 * k2x + 2 * k3x + k4x) / 6;
    v[k + 1] = b + h * (k1v + 2 * k2v + 2 * k3v + k4v) / 6;
    if (!Number.isFinite(x[k + 1]) || !Number.isFinite(v[k + 1])) throw new Error('Nonfinite trajectory.');
  }
  return {mu, x, v, h, horizon, n};
}

export function sample(trajectory, t) {
  const q = Math.max(0, Math.min(trajectory.n, t / trajectory.h));
  const i = Math.min(trajectory.n - 1, Math.floor(q)), u = q - i;
  return [trajectory.x[i] * (1 - u) + trajectory.x[i + 1] * u,
          trajectory.v[i] * (1 - u) + trajectory.v[i + 1] * u];
}
