"""Model predictive control on the race line. Uses the true pose and the map of the track.

Every control step, for all cars at once:
1. take the plan of the last step (states and controls for the next 0.75 s),
2. linearise the bicycle model along it (finite differences, one batched call),
3. write every future state as a linear function of the controls, which gives a small quadratic problem
   min 1/2 u'Hu + g'u  with limits on steering and acceleration, and solve it with ADMM,
4. drive the first control. The rest is the start for the next step ("real-time iteration").

Controls: steering [rad] and acceleration [m/s2]. The steering delay is part of the model: a steering command only acts one step later.
"""
import torch

from racing.drivers.bicycle import Follower


class Driver(Follower):
    def __init__(self, horizon=15, q_left=30.0, q_heading=2.0, q_speed=1.0, r_steer=5.0, r_steer_rate=60.0, r_accel=0.002, r_accel_rate=0.002,
                 solver_steps=25, safety=0.86, margin=0.25, top_speed=8.0):
        """horizon: steps of 50 ms. q_*: weights on distance from the line [1/m2], heading, speed error. r_*: weights on the controls and on their change."""
        self.horizon, self.solver_steps = horizon, solver_steps
        self.q, self.r, self.r_rate = (q_left, q_heading, q_speed), (r_steer, r_accel), (r_steer_rate, r_accel_rate)
        self.plan = dict(safety=safety, margin=margin, top_speed=top_speed)

    def start(self, sim):
        super().start(sim)
        n, h, t = sim.n, self.horizon, lambda a: torch.tensor(a, dtype=torch.float32, device=sim.device)
        self.u = torch.zeros(n, h, 2, device=sim.device)                             # planned controls
        self.x = torch.zeros(n, h + 1, 7, device=sim.device)                         # planned states
        self.last = torch.zeros(n, 2, device=sim.device)                             # controls of the step before
        self.fresh = True
        self.weight = t(self.q)
        self.high = t([self.car.max_steer, 6.5]).repeat(h)
        self.low = t([-self.car.max_steer, -7.5]).repeat(h)
        # cost of the change from step to step: |D u - first|^2
        change = torch.eye(2 * h, device=sim.device) - torch.diag(torch.ones(2 * h - 2, device=sim.device), -2)
        weight = t(self.r_rate).repeat(h)
        self.change = change.T * weight                                              # D' W
        self.fixed = self.change @ change + torch.diag(t(self.r).repeat(h))
        self.small = t([1e-2, 1e-3, 1e-3, 1e-2, 1e-3, 1e-2, 1e-3, 1e-3, 1e-1])       # finite-difference steps: 7 states, steering, acceleration

    def restart(self, cars):
        super().restart(cars)
        self.u[cars], self.last[cars], self.fresh = 0, 0, True

    def model(self, state, control):
        return self.car.step(state, control[..., 0], self.car.speed_for(state[..., 3], control[..., 1]))

    def active(self, u):
        """Controls that act in every step: the steering commands arrive self.car.delay steps late."""
        return torch.stack([torch.cat([self.past, u[..., 0]], 1)[:, :self.horizon], u[..., 1]], -1)

    def act(self, obs):
        h, d = self.horizon, self.car.delay
        now = self.now(obs)
        u = torch.cat([self.u[:, 1:], self.u[:, -1:]], 1)                            # last plan, one step later
        act = self.active(u)
        if self.fresh:                                                               # after a start: simulate the controls once
            x = [now]
            for k in range(h):
                x.append(self.model(x[-1], act[:, k]))
            x, self.fresh = torch.stack(x, 1), False
        else:
            x = torch.cat([self.x[:, 1:], self.model(self.x[:, -1], act[:, -1])[:, None]], 1)
            x[..., 0] += torch.round((now[:, :1] - x[:, :1, 0]) / self.line.length) * self.line.length      # passed the start line

        # 2. next = model(x, u) + A dx + B du
        point = torch.cat([x[:, :h], act], -1)
        moved = torch.cat([point[None], point + torch.diag(self.small)[:, None, None]])
        after = self.model(moved[..., :7], moved[..., 7:])
        slope = ((after[1:] - after[:1]) / self.small[:, None, None, None]).permute(1, 2, 3, 0)            # (N, h, 7, 9)

        # 3. state k = free[k] + S[k] du
        S, free, H, g = x.new_zeros(len(x), 7, 2 * h), now - x[:, 0], self.fixed.expand(len(x), -1, -1).clone(), 0
        road = self.line.at(x[:, 1:, 0])
        wanted = torch.stack([0 * road["v"], self.heading(road), road["v"]], -1)
        for k in range(h):
            S = slope[:, k, :, :7] @ S
            if k >= d:
                S[:, :, 2 * (k - d)] += slope[:, k, :, 7]
            S[:, :, 2 * k + 1] += slope[:, k, :, 8]
            free = (slope[:, k, :, :7] @ free[..., None])[..., 0] + after[0, :, k] - x[:, k + 1]
            part, miss = S[:, 1:4], (x[:, k + 1] + free)[:, 1:4] - wanted[:, k]      # distance, heading, speed
            H = H + part.mT @ (part * self.weight[:, None])
            g = g + (part.mT @ (miss * self.weight)[..., None])[..., 0]
        flat = u.reshape(len(u), -1)
        first = torch.zeros_like(flat)
        first[:, :2] = self.last
        g = g + flat @ self.fixed - first @ self.change.T
        # 4. keep the new plan
        new = flat + self.solve(H, g, self.low - flat, self.high - flat)
        self.u = new.view_as(u)
        self.x = self.simulate_linear(x, free_from=now, slope=slope, after=after[0], du=self.active(self.u) - act)
        self.last = self.u[:, 0]
        self.debug = {"plan": self.x[:, :, :2]}
        return self.send(self.u[:, 0, 0], self.careful(now, self.car.speed_for(now[:, 3], self.u[:, 0, 1])))

    def heading(self, road):
        """The car points into the corner, because the rear tyres slip: about 0.012 rad per m/s2."""
        return 0.012 * (road["v"] ** 2 * road["kappa"] + road["push"])

    def simulate_linear(self, x, free_from, slope, after, du):
        out, dx = [free_from], free_from - x[:, 0]
        for k in range(self.horizon):
            new = after[:, k] + (slope[:, k] @ torch.cat([dx, du[:, k]], 1)[..., None])[..., 0]
            dx = new - x[:, k + 1]
            out.append(new)
        return torch.stack(out, 1)

    def solve(self, H, g, low, high):
        """min 1/2 d'Hd + g'd with low <= d <= high, by ADMM: a linear solve and a clamp, repeated."""
        rho = H.diagonal(dim1=1, dim2=2)                                             # one step size per variable
        inverse = torch.linalg.inv(H + torch.diag_embed(rho))
        z, y = torch.zeros_like(g), torch.zeros_like(g)
        for _ in range(self.solver_steps):
            d = (inverse @ (rho * (z - y) - g)[..., None])[..., 0]
            z = torch.maximum(torch.minimum(d + y, high), low)
            y = y + d - z
        return z
