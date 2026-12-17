"""
World_Model_Based_Planning (08 Advanced World Models) with the trained action-conditioned world model (wm_acwm).

Task (Moving-FL36 dynamics, one agent glyph, no distractor): move the agent from a random start to a random goal
position (distance >= 20 px) on the 64 x 64 canvas within 25 steps; success = within 3 px of the goal.
Planner: model-predictive control with the cross-entropy method in the learned model: horizon 6, 64 action
sequences, 4 iterations, 8 elites; cost = pixel MSE between the predicted frame after each step and the goal frame
(rendered with the agent at the goal); the first action is executed in the true simulator, then re-plan.
References: random actions, and the same CEM with a "copy-last-frame" model (the world model replaced by identity).
Pass (S-run): success >= random + 0.2 on 50 episodes (seed 777).
"""

import argparse
import time

import numpy as np
import torch

import p2common as P
import wm_moving as W

S, G = W.S, W.G


def render(glyph, pos):
    f = np.zeros((S, S), np.float32)
    x, y = int(round(pos[0])), int(round(pos[1]))
    f[y:y + G, x:x + G] = glyph
    return f


def step_env(pos, a):
    return np.clip(pos + np.clip(a, -1, 1) * 3.0, 0, S - G)


@torch.no_grad()
def cem(model, prev, cur, goal, dev, hor=6, pop=64, iters=4, elite=8, identity=False):
    mu, sd = torch.zeros(hor, 2, device=dev), torch.ones(hor, 2, device=dev) * 0.7
    p0 = torch.from_numpy(prev).to(dev)[None, None].expand(pop, 1, S, S)
    c0 = torch.from_numpy(cur).to(dev)[None, None].expand(pop, 1, S, S)
    g = torch.from_numpy(goal).to(dev)[None, None]
    for _ in range(iters):
        acts = (mu + sd * torch.randn(pop, hor, 2, device=dev)).clamp(-1, 1)
        p, c, cost = p0, c0, torch.zeros(pop, device=dev)
        for t in range(hor):
            n = c if identity else torch.sigmoid(model(p, c, acts[:, t]))
            cost += ((n - g) ** 2).mean((1, 2, 3)) * (t + 1)
            p, c = c, n
        idx = cost.topk(elite, largest=False).indices
        mu, sd = acts[idx].mean(0), acts[idx].std(0) + 0.05
    return mu[0].cpu().numpy()


def episode(model, glyph, rng, dev, mode, max_steps=25):
    start = rng.uniform(0, S - G, 2)
    while True:
        goal_pos = rng.uniform(0, S - G, 2)
        if np.linalg.norm(goal_pos - start) >= 20:
            break
    goal = render(glyph, goal_pos)
    prev = cur = render(glyph, start)
    pos = start.copy()
    for _ in range(max_steps):
        if np.linalg.norm(pos - goal_pos) <= 3:
            return True
        if mode == "random":
            a = rng.uniform(-1, 1, 2)
        else:
            a = cem(model, prev, cur, goal, dev, identity=(mode == "identity"))
        pos = step_env(pos, a)
        prev, cur = cur, render(glyph, pos)
    return bool(np.linalg.norm(pos - goal_pos) <= 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--wm", default=None, help="ACWM checkpoint (default results/wm_acwm/model.pth)")
    ap.add_argument("--episodes", type=int, default=50)
    a = ap.parse_args()

    def body(job):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        path = a.wm or str(P.RESULTS / "wm_acwm" / "model.pth")
        model = W.ACWM().to(dev)
        model.load_state_dict(torch.load(path, map_location=dev))
        model.eval()
        bank = W.glyph_bank("test", 200)
        res = {}
        t0 = time.time()
        for mode in ("wm", "identity", "random"):
            rng = np.random.RandomState(P.SEED)
            ok = [episode(model, bank[rng.randint(len(bank))], rng, dev, mode) for _ in range(a.episodes)]
            res[mode] = float(np.mean(ok))
            print(mode, res[mode], f"{(time.time() - t0) / 60:.1f} min", flush=True)
        job.extra(item="World_Model_Based_Planning", world_model=path, success_identity_model=res["identity"],
                  success_random=res["random"], episodes=a.episodes,
                  planner="CEM MPC horizon 6, pop 64, 4 iters, 8 elites")
        job.res["criteria"]["metric_min"] = round(res["random"] + 0.2, 4)
        job.finish(res["wm"])

    P.run_guarded(lambda: P.Job(a.name, "WM", "S-run", "goal_success", baseline=None, criteria={}), body)


if __name__ == "__main__":
    main()
