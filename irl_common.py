import json
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym

THETA_TRUE = np.array([10.0, 1.0, 1.0, 1.0, 1.0])
FEATURES = ["dropoff", "pickup", "neg_dist_pass", "neg_dist_dest", "action_cost"]
PER_STEP = [2, 3, 4]             
GAMMA = 0.99                     
N_DEMOS = 200
MAIN_DEMO_SEED = 0                
DEMO_SEEDS = [100, 101, 102, 103, 104]   
NOISE_LEVELS = [0.0, 0.05, 0.10] 
N_ITER = 1000                    
BASE_LR = 0.5                    
d = len(FEATURES)
FEATURE_COLORS = {f: f"C{i}" for i, f in enumerate(FEATURES)}


def inits():
    return {
        "zero": np.zeros(d),
        "theta*": THETA_TRUE.copy(),
        "random": np.random.default_rng(3).normal(size=d) * 3,
    }


def make_taxi():
    for name in ("Taxi-v3", "Taxi-v4"):  
        try:
            return gym.make(name).unwrapped, name
        except Exception:
            continue
    raise RuntimeError("Could not create Taxi-v3 or Taxi-v4")


env, ENV_NAME = make_taxi()
nS, nA = env.observation_space.n, env.action_space.n
LOCS = env.locs
NEXT = np.zeros((nS, nA), dtype=int)
DONE = np.zeros((nS, nA), dtype=bool)
for _s in range(nS):
    for _a in range(nA):
        (_p, _s2, _r, _d), = env.P[_s][_a]
        NEXT[_s, _a], DONE[_s, _a] = _s2, _d


def decode(s):
    return tuple(env.decode(s))


INIT = np.array([s for s in range(nS) if decode(s)[2] < 4 and decode(s)[2] != decode(s)[3]])
_reach, _frontier = set(INIT.tolist()), list(INIT)
while _frontier:
    _s = _frontier.pop()
    for _a in range(nA):
        if not DONE[_s, _a] and NEXT[_s, _a] not in _reach:
            _reach.add(NEXT[_s, _a]); _frontier.append(NEXT[_s, _a])
REACH = np.array(sorted(_reach))

def _cell_of(s):
    r, c, *_ = decode(s)
    return (r, c)


_cells = [(r, c) for r in range(5) for c in range(5)]
_nbrs = {cell: set() for cell in _cells}
for _s in range(nS):
    for _a in range(4):
        _nbrs[_cell_of(_s)].add(_cell_of(NEXT[_s, _a]))


def _bfs(src):
    dist, q = {src: 0}, [src]
    for cur in q:
        for nb in _nbrs[cur]:
            if nb not in dist:
                dist[nb] = dist[cur] + 1; q.append(nb)
    return dist


DIST = {c: _bfs(c) for c in _cells}
DMAX = max(max(v.values()) for v in DIST.values())

PHI = np.zeros((nS, nA, d))
for _s in range(nS):
    _r0, _c0, _p0, _dst = decode(_s)
    for _a in range(nA):
        _s2 = NEXT[_s, _a]
        _r, _c, _p, _ = decode(_s2)
        PHI[_s, _a, 0] = float(DONE[_s, _a])
        PHI[_s, _a, 1] = float(_p0 < 4 and _p == 4)
        if not DONE[_s, _a]:
            if _p < 4:
                PHI[_s, _a, 2] = -DIST[(_r, _c)][LOCS[_p]] / DMAX
            else:
                PHI[_s, _a, 3] = -DIST[(_r, _c)][LOCS[_dst]] / DMAX
        PHI[_s, _a, 4] = -1.0

def value_iteration(R, gamma=GAMMA, tol=1e-10, max_iter=10_000):
    V = np.zeros(nS)
    for _ in range(max_iter):
        Q = R + gamma * np.where(DONE, 0.0, V[NEXT])
        V_new = Q.max(1)
        if np.max(np.abs(V_new - V)) < tol:
            break
        V = V_new
    return Q


def greedy(Q):
    return Q.argmax(1)


def rollout(policy, s0, max_steps=200, eps=0.0, rng=None):
    traj, s = [], s0
    for _ in range(max_steps):
        a = policy[s]
        if eps > 0 and rng.random() < eps:
            a = int(rng.integers(nA))
        traj.append((s, a))
        if DONE[s, a]:
            return traj, True
        s = NEXT[s, a]
    return traj, False


Q_TRUE = value_iteration(PHI @ THETA_TRUE)
PI_EXPERT = greedy(Q_TRUE)


def generate_demos(n=N_DEMOS, seed=MAIN_DEMO_SEED, eps=0.0, policy=None):
    policy = PI_EXPERT if policy is None else policy
    starts = np.random.default_rng(seed).choice(INIT, size=n, replace=True)
    noise_rng = np.random.default_rng([seed, int(round(eps * 1000))])
    demos = [rollout(policy, s0, eps=eps, rng=noise_rng)[0] for s0 in starts]
    return demos


def horizon(demos):
    return max(len(t) for t in demos) + 5

def logsumexp(x, axis):
    m = x.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


class MaxEntIRL:
    def __init__(self, demos, H=None):
        self.demos = demos
        self.H = horizon(demos) if H is None else H
        self.f_emp = np.mean([sum(PHI[s, a] for s, a in t) for t in demos], axis=0)
        self.p0 = np.bincount([t[0][0] for t in demos], minlength=nS) / len(demos)
        self.idx = np.array([(k, s, a) for t in demos for k, (s, a) in enumerate(t)])
        assert self.idx[:, 0].max() < self.H, "horizon shorter than a demonstration"

    def backward(self, theta):
        R = PHI @ theta
        logpi = np.zeros((self.H, nS, nA))
        V_next = np.zeros(nS)
        for t in reversed(range(self.H)):
            Q = R + np.where(DONE, 0.0, V_next[NEXT])
            V = logsumexp(Q, 1)
            logpi[t] = Q - V[:, None]
            V_next = V
        return logpi

    def forward(self, logpi):
        pi = np.exp(logpi)
        D, f_exp = self.p0.copy(), np.zeros(d)
        for t in range(self.H):
            sa = D[:, None] * pi[t]
            f_exp += np.einsum("sa,sak->k", sa, PHI)
            D = np.bincount(NEXT.ravel(), weights=(sa * ~DONE).ravel(), minlength=nS)
        return f_exp

    def step(self, theta):
        logpi = self.backward(theta)
        f_exp = self.forward(logpi)
        k, s, a = self.idx.T
        ll = logpi[k, s, a].sum() / len(self.demos)
        return self.f_emp - f_exp, ll

    def loglik(self, theta):
        k, s, a = self.idx.T
        return self.backward(theta)[k, s, a].sum() / len(self.demos)


def hessian(irl, theta, l2=0.0, eps=1e-4):
    Hm = np.zeros((d, d))
    for i in range(d):
        e = np.zeros(d); e[i] = eps
        Hm[:, i] = (irl.step(theta + e)[0] - irl.step(theta - e)[0]) / (2 * eps)
    return (Hm + Hm.T) / 2 - l2 * np.eye(d)

def lr_at(k, lr, decay=None):
    if decay is None:
        return lr
    kind, p = decay
    if kind == "inv":
        return lr / (1 + k / p)
    if kind == "exp":
        return lr * p ** k
    if kind == "sqrt":
        return lr / np.sqrt(1 + k / p)
    raise ValueError(decay)


def train(irl, lr=BASE_LR, n_iter=N_ITER, theta0=None, l2=0.0, decay=None,
          momentum=0.0, nesterov=False, tol=None):
    theta = np.zeros(d) if theta0 is None else np.asarray(theta0, dtype=float).copy()
    v = np.zeros(d)
    hist = {k: [] for k in ["theta", "ll", "obj", "grad_norm", "cos", "cos_step", "lr"]}
    for k in range(n_iter):
        lr_k = lr_at(k, lr, decay)
        look = theta + lr_k * momentum * v if (nesterov and momentum > 0) else theta
        g_ll, ll = irl.step(look)
        g = g_ll - l2 * look
        if look is not theta:                      
            g_ll_t, ll = irl.step(theta)
            g_t = g_ll_t - l2 * theta
        else:
            g_t = g
        hist["theta"].append(theta.copy()); hist["ll"].append(ll)
        hist["obj"].append(ll - 0.5 * l2 * theta @ theta)
        hist["grad_norm"].append(np.linalg.norm(g_t))
        hist["cos"].append(cosine(theta, THETA_TRUE))
        hist["cos_step"].append(cosine(theta[PER_STEP], THETA_TRUE[PER_STEP]))
        hist["lr"].append(lr_k)
        if tol is not None and hist["grad_norm"][-1] < tol:
            break
        if not np.isfinite(hist["grad_norm"][-1]) or np.linalg.norm(theta) > 1e4:
            break                                  
        v = momentum * v + g
        theta = theta + lr_k * v
    return theta, {k: np.array(val) for k, val in hist.items()}

def cosine(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


def true_return(traj):
    return sum(GAMMA ** k * (PHI[s, a] @ THETA_TRUE) for k, (s, a) in enumerate(traj))


EXPERT_RETURN = float(np.mean([true_return(rollout(PI_EXPERT, s0)[0]) for s0 in INIT]))


def evaluate(theta):
    pi = greedy(value_iteration(PHI @ theta))
    outs = [rollout(pi, s0) for s0 in INIT]
    return {
        "cosine": cosine(theta, THETA_TRUE),
        "cosine_per_step": cosine(theta[PER_STEP], THETA_TRUE[PER_STEP]),
        "norm": float(np.linalg.norm(theta)),
        "policy_agreement": float(np.mean(pi[REACH] == PI_EXPERT[REACH])),
        "optimal_action_rate": float(np.mean(np.isclose(Q_TRUE[REACH, pi[REACH]],
                                                        Q_TRUE[REACH].max(1)))),
        "success_rate": float(np.mean([ok for _, ok in outs])),
        "mean_length": float(np.mean([len(t) for t, _ in outs])),
        "mean_true_return": float(np.mean([true_return(t) for t, _ in outs])),
    }


def unit(theta):
    theta = np.atleast_2d(theta)
    return theta / (np.linalg.norm(theta, axis=1, keepdims=True) + 1e-12)


def init_spread(thetas):
    u = unit(np.asarray(thetas))
    n = len(u)
    if n < 2:
        return 0.0
    dists = [np.linalg.norm(u[i] - u[j]) for i in range(n) for j in range(i + 1, n)]
    return float(np.mean(dists))

def setup_dirs(root="."):
    for sub in ("figures", "results"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                         "font.size": 10})


def save_json(obj, path):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=conv)


def plot_weights(ax, hist, normalized=True, title=None, legend=True):
    th = unit(hist["theta"]) if normalized else hist["theta"]
    tru = THETA_TRUE / np.linalg.norm(THETA_TRUE) if normalized else THETA_TRUE
    it = np.arange(len(th))
    for i, f in enumerate(FEATURES):
        ax.plot(it[1:], th[1:, i], color=FEATURE_COLORS[f], label=f)
        ax.axhline(tru[i], color=FEATURE_COLORS[f], ls=":", lw=1)
    ax.set(xlabel="iteration", ylabel=r"$\theta_k/\|\theta_k\|$" if normalized else r"$\theta_k$")
    if title:
        ax.set_title(title)
    if legend:
        ax.legend(fontsize=7)


def describe():
    print(f"Gymnasium {gym.__version__} | env {ENV_NAME} | {nS} states, {nA} actions, "
          f"{len(INIT)} initial, {len(REACH)} reachable non-terminal | DMAX = {DMAX}")
    print(f"theta* = {THETA_TRUE} | gamma = {GAMMA} | N_DEMOS = {N_DEMOS} | "
          f"demo seeds {DEMO_SEEDS} | BASE_LR = {BASE_LR} | N_ITER = {N_ITER}")
