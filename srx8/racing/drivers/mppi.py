"""MPPI, model predictive path integral control (Williams et al. 2017). Uses the true pose and the map of the track.

Every control step, for every car: take the last plan (steering and acceleration for the next steps), make many noisy copies,
drive all of them with the bicycle model, and take the average, where copies with a low cost count more.
No linearisation and no solver, so the cost can be anything. Here: distance from the race line, speed error, and leaving the road.
The steering delay is part of the model: a steering command only acts one step later.
"""
import torch

from racing.drivers.bicycle import Follower


class Driver(Follower):
    def __init__(self, horizon=15, samples=512, temperature=0.03, noise_steer=0.07, noise_accel=2.0, q_left=30.0, q_speed=1.0, q_end=3.0, q_edge=300.0,
                 r_steer_rate=60.0, safety=0.86, margin=0.25, top_speed=8.0, seed=0):
        """horizon: steps of 50 ms. samples: noisy plans per car. temperature: small = only the best plans count. noise_*: spread [rad], [m/s2]. q_*, r_*: cost weights."""
        self.horizon, self.samples, self.temperature, self.noise = horizon, samples, temperature, (noise_steer, noise_accel)
        self.q_left, self.q_speed, self.q_end, self.q_edge, self.r_steer_rate, self.seed = q_left, q_speed, q_end, q_edge, r_steer_rate, seed
        self.plan = dict(safety=safety, margin=margin, top_speed=top_speed)

    def start(self, sim):
        super().start(sim)
        self.u = torch.zeros(sim.n, self.horizon, 2, device=sim.device)              # planned steering [rad] and acceleration [m/s2]
        self.random = torch.Generator(device=sim.device).manual_seed(self.seed)
        self.sigma = torch.tensor(self.noise, device=sim.device)
        self.edge = sim.line.width / 2 - 0.2
        # noise is drawn at every third step and joined by straight lines: smooth plans explore more than white noise
        knots = self.horizon // 3 + 2
        at = torch.arange(self.horizon, device=sim.device) / 3
        self.join = (1 - (at[:, None] - torch.arange(knots, device=sim.device)).abs()).clamp(min=0)

    def restart(self, cars):
        super().restart(cars)
        self.u[cars] = 0

    def act(self, obs):
        n, h, k = self.sim.n, self.horizon, self.samples
        now = self.now(obs)
        u = torch.cat([self.u[:, 1:], self.u[:, -1:]], 1)
        noise = torch.randn(n, k, self.join.shape[1], 2, device=u.device, generator=self.random)
        noise = torch.einsum("hj,nkjc->nkhc", self.join, noise) * self.sigma
        noise[:, 0] = 0                                                              # keep the old plan as one of the samples
        plans = u[:, None] + noise
        steer = plans[..., 0].clamp(-self.car.max_steer, self.car.max_steer)
        accel = plans[..., 1].clamp(-7.5, 6.5)
        active = torch.cat([self.past[:, None].expand(n, k, -1), steer], 2)

        state, cost = now[:, None].expand(n, k, 7), 0
        for i in range(h):
            state = self.car.step(state, active[..., i], self.car.speed_for(state[..., 3], accel[..., i]))
            road = self.line.at(state[..., 0])
            left, fast = state[..., 1], state[..., 3] - road["v"]
            now_cost = self.q_left * left ** 2 + self.q_speed * fast ** 2
            now_cost = now_cost + self.q_edge * ((road["offset"] + left).abs() > self.edge)
            cost = cost + now_cost * (self.q_end if i == h - 1 else 1)
        before = torch.cat([self.past[:, -1:, None].expand(n, k, 1), steer[..., :-1]], 2)
        cost = cost + self.r_steer_rate * (steer - before).square().sum(2)

        weight = torch.softmax(-(cost - cost.amin(1, keepdim=True)) / (self.temperature * h), 1)[..., None]
        self.u = torch.stack([(weight * steer).sum(1), (weight * accel).sum(1)], 2)
        speed = self.car.speed_for(now[:, 3], self.u[:, 0, 1])
        return self.send(self.u[:, 0, 0], self.careful(now, speed))
