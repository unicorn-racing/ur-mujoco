"""Overtake: a small lattice planner in track coordinates.

    python -m racing.compare ASSETS --race "bot?speed=1.8,offset=-0.15" overtake
    python -m racing.compare ASSETS --race "bot?speed=1.8" "overtake?rivals=lidar"          rivals from the 2D LiDAR (own pose still true)

Every control step (50 ms):
 1. Plans. A plan is a path and a pace. Paths: the race line and some constant distances to the centre line, the car moves over to them
    gradually. Paces: "go" as fast as the corners allow, "wait" behind the car in front, or "late": wait 0.8 s, then go.
 2. Predict the rivals for the next 2.5 s (racing/rivals/predict.py) and drive every plan on paper for the same time.
 3. Measure on the way: how close do the two body outlines come, is the path too tight, are we too fast for it?
 4. Price of a plan = lost metres + all of these + changing the path + leaving the race line. Take the cheapest plan.
There is no separate rule for giving up or for returning: without room every "go" costs a crash and a "wait" is cheaper,
and after the pass the race line is the cheapest path again. One rule stands above the plans: brake for a close car in our way.

Input: true pose of our own car. rivals="truth" or "lidar".
"""
from types import SimpleNamespace

import torch

from racing.drivers import follow
from racing.rivals.predict import DT, Habits, Recent, profile, sideways
from racing.rivals.road import CAR_LENGTH, CAR_WIDTH, TIGHTEST, steer_along


def waiting_speed(lead_speed, distance, own_speed):
    """Speed that keeps 0.2 m + 0.1 s behind the car in front. distance: between the two rear axles [m]."""
    return (lead_speed + 2.0 * (distance - CAR_LENGTH - 0.2 - 0.1 * own_speed)).clamp(min=0)


def bend_of(xy):
    """Curvature [1/m] of planned ways (..., H, 2) at their inner points (..., H - 2)."""
    piece = xy[..., 1:, :] - xy[..., :-1, :]
    a, b = piece[..., :-1, :], piece[..., 1:, :]
    turn = torch.atan2(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0], (a * b).sum(-1)).abs()
    return 2 * turn / (a.norm(dim=-1) + b.norm(dim=-1)).clamp(min=0.1)


class Driver(follow.Driver):
    def __init__(self, speed=5.0, grip=4.5, rivals="truth", side_gap=0.08, doubt=0.05, swerve=0.15, front_gap=0.25, edge_gap=0.03, paths=9, horizon=2.5, move=0.4):
        """side_gap, front_gap: free space to the other car that we want [m], less costs. doubt: more side_gap per second of prediction [m/s].
        swerve: more room for rivals that moved sideways lately, 0.3 = a third of the way they could go in the predicted time (at most 0.7 s).
        edge_gap: free space to the road edge [m].
        move: time scale of a lane change [s]; about 3 times this long until the car is on the new path."""
        super().__init__(speed, grip, rivals=rivals)
        self.side_gap, self.doubt, self.front_gap, self.edge_gap = side_gap, doubt, front_gap, edge_gap
        self.swerve = swerve
        self.count, self.horizon, self.move = paths, horizon, move

    def start(self, sim):
        super().start(sim)
        road, dev = self.road, sim.device
        self.room = road.width / 2 - CAR_WIDTH / 2 - self.edge_gap
        offsets = torch.linspace(-self.room, self.room, self.count, device=dev)
        self.paths = torch.cat([self.path[None], offsets[:, None].expand(-1, road.n)])                # (P, n), row 0 = race line
        self.limits = road.speed_limit(self.paths, self.speed, self.grip)
        self.too_tight = (road.path_curvature(self.paths).abs() > 0.95 * TIGHTEST).float()            # the steering can not do this
        # plans: every path with pace go, then every path with pace late, then wait
        self.plan_path = torch.arange(len(self.paths), device=dev).repeat(3)
        self.plan_wait = torch.tensor([0.0, 0.8, 99.0], device=dev).repeat_interleave(len(self.paths))         # s of waiting
        self.habits, self.restless = Habits(road, self.limits[0], sim.dt), Recent(sim.dt, forget=0.25)        # how the rivals drive
        self.chosen = torch.zeros(sim.n, dtype=torch.long, device=dev)                                # path of the last plan
        self.fresh = torch.ones(sim.n, dtype=torch.bool, device=dev)
        self.before = torch.zeros(4, sim.n, device=dev)                                               # s, lateral, slope, length of the last plan

    def restart(self, cars):
        super().restart(cars)
        self.chosen[cars] = 0
        self.fresh = self.fresh | cars
        self.habits.restart(cars)
        self.restless.restart(cars)

    def lateral_on(self, k, s, start, lateral, slope, length):
        """Lateral offset at s when the planned line leaves (start, lateral) with d lateral / d s = slope and moves over to path k."""
        road = self.road
        at, ahead = road.index(start), road.index(start + 0.1)
        miss = lateral - self.paths[k, at]
        turn = slope - (self.paths[k, ahead] - self.paths[k, at]) / 0.1
        x = ((s - start) / length).clamp(min=0)
        lateral = self.paths[k, road.index(s)] + (miss + (miss + turn * length) * x) * torch.exp(-x)  # smooth in position and direction
        return lateral.clamp(-self.room, self.room)

    def planned_place(self, obs):
        """Lateral offset and slope of the last plan at the place where the car is now. Planning on from there, and not from the measured
        place, lets the steering correct the error of the car. After a push or a restart the plan starts at the car again."""
        s, lateral = obs["s"], obs["lateral"]
        start, lat, slope, length = self.before
        s1 = start + self.road.ahead(start, s)
        a = self.lateral_on(self.chosen, s1, start, lat, slope, length)
        b = self.lateral_on(self.chosen, s1 + 0.1, start, lat, slope, length)
        lost = self.fresh | ((a - lateral).abs() > 0.15)
        self.fresh = torch.zeros_like(self.fresh)
        return torch.where(lost, lateral, a), torch.where(lost, torch.tan(obs["heading"].clamp(-0.5, 0.5)), (b - a) / 0.1)

    def others(self, obs):
        """The rivals (n, R): there (True for cars near us), gap along the road [m], speed [m/s], swerve = how fast they may come sideways
        [m/s], and for the next steps (n, R, H) their future_s and future_lateral. Plus the first car in front: distance [m], number."""
        rivals = self.seen(obs)
        there = rivals[:, :, 0].isfinite()
        rivals = torch.nan_to_num(rivals)
        gap = rivals[:, :, 5] - obs["progress"][:, None]
        gap = self.road.ahead(torch.zeros_like(gap), gap)
        there &= (gap > -1.5) & (gap < 12)
        s, yaw, speed, lateral = obs["s"][:, None] + gap, rivals[:, :, 3], rivals[:, :, 4], rivals[:, :, 6]
        usual, care = self.habits.update(s, speed)
        away = speed * torch.sin(yaw - self.road.yaw[self.road.index(s)])
        in_front = torch.where(there & (gap > 0), gap, torch.full_like(gap, 1e9))
        distance, first = in_front.min(1)
        return SimpleNamespace(there=there, gap=gap, speed=speed, swerve=self.swerve * self.restless.update((away * there).abs()),
                               future_s=profile(self.road, self.limits[0], s, lateral, speed, usual, care, self.horizon),
                               future_lateral=sideways(self.road, s, lateral, yaw, speed, self.horizon), distance=distance, first=first)

    def drive_on_paper(self, path, line, v, s, lead, lead_speed):
        """Place, speed (n, P, H) and lateral offset for every plan, and in how many steps the path is too tight for the steering."""
        S, V, tight = [], [], 0
        for h in range(lead.shape[1]):
            i = self.road.index(s + 0.15 * v)
            want = self.limits[path, i]
            wait = self.plan_wait > h * DT
            want = torch.where(wait, torch.minimum(want, waiting_speed(lead_speed, lead[:, h:h + 1] - s, v)), want)
            v = v + (want - v).clamp(-3 * DT * (h > 1), 3 * DT)                       # the brakes need 0.2 s to come
            s = s + v * DT / (1 - self.road.curvature[self.road.index(s)] * self.lateral_on(path, s, *line)).clamp(min=0.4)
            S.append(s)
            V.append(v)
            tight = tight + self.too_tight[path, i]
        S, V = torch.stack(S, 2), torch.stack(V, 2)
        return S, V, self.lateral_on(path[:, :, None], S, *[x[:, :, None] for x in line]), tight

    def clearance(self, r, S, V, D, time, soon):
        """Too close to a rival (0 .. 1) and crash (0 = none, more for a hard and long one) for every plan (n, P), and the free space at the
        side of every rival (n, P, R, H). Bodies are boxes in track coordinates."""
        along = (r.future_s[:, None] - S[:, :, None]).abs() - CAR_LENGTH                # free space
        bend = self.road.curvature[self.road.index(S)].abs()[:, :, None]
        aside = (r.future_lateral[:, None] - D[:, :, None]).abs() - CAR_WIDTH - 0.06 * bend            # noses stick out in corners
        surprise = r.swerve[:, None, :, None] * time.clamp(max=0.7)
        want = self.side_gap + self.doubt * time + surprise
        near = r.there[:, None, :, None] & (along < self.front_gap) & (aside < want)
        # a car that is already behind us keeps its distance itself
        near &= ~((r.gap[:, None, :, None] < -CAR_LENGTH) & (aside < 0) & (S[:, :, None] > r.future_s[:, None]))
        close = (near * ((want - aside) / want).clamp(0, 1) * soon).amax((2, 3))
        push = 0.3 + (V[:, :, None] - r.speed[:, None, :, None]).abs()                 # a hard hit is worse than a touch
        crash = ((near & (along < 0.1) & (aside < 0.02 + surprise)) * push * soon).amax(2)
        return close, crash.amax(2) + 0.5 * DT * crash.sum(2), aside                   # the worst moment, and how long it lasts

    def act(self, obs):
        road, n, me = self.road, self.sim.n, torch.arange(self.sim.n, device=self.sim.device)
        s0, v0 = obs["s"], obs["velocity"][:, 0].clamp(min=0)
        lateral0, slope0 = self.planned_place(obs)

        # 1. every plan starts where the last one is now. A move to the side that has begun keeps its length [m], so that it goes on as planned
        path = self.plan_path.expand(n, -1)
        going = (path == self.chosen[:, None]) & (self.before[3] > 0)[:, None]
        length = torch.where(going, torch.maximum(self.before[3], 0.7 * self.move * v0)[:, None], (self.move * (v0 + 1))[:, None])
        line = (s0[:, None], lateral0[:, None], slope0[:, None], length)

        # 2. the rivals and the plans on paper
        r = self.others(obs)
        lead = torch.where((r.distance < 1e8)[:, None], r.future_s[me, r.first], torch.full_like(r.future_s[:, 0], 1e9))      # car in front (n, H)
        lead_speed = r.speed[me, r.first]
        S, V, D, tight = self.drive_on_paper(path, line, v0[:, None].expand_as(path), s0[:, None].expand_as(path), lead, lead_speed[:, None])

        # 3. what is wrong with them
        time = DT * torch.arange(1, S.shape[2] + 1, device=s0.device)
        soon = torch.exp(-time)                                                        # what happens soon counts most
        close, crash, aside = self.clearance(r, S, V, D, time, soon)
        xy = road.to_xy(S, D)
        fastest2 = self.grip / bend_of(xy).clamp(min=1e-3)                             # changing the path bends our way more than the road does
        slide = ((V[:, :, 1:-1] ** 2 / fastest2 - 1).clamp(0, 1) * soon[1:-1]).amax(2)

        # 4. price in metres, and the cheapest plan
        driven = S[:, :, -1] - s0[:, None]
        ahead = road.index(s0 + 1.0)
        off_line = (self.paths[path, ahead[:, None]] - self.path[ahead][:, None]).abs()
        in_line = (self.plan_wait > 9) & (r.distance < 4)[:, None] & (aside[me, :, r.first, -1] < 0.02)      # better wait on the free side of the road
        price = (driven.amax(1, keepdim=True) - driven + 1.5 * close + 10 * crash + 0.5 * tight + slide + 0.6 * in_line
                 + 0.15 * (path != self.chosen[:, None]) + 0.4 * off_line + 0.1 * (path > 0))
        plan = torch.where(r.there.any(1), price.argmin(1), torch.zeros_like(self.chosen))      # nobody near: race line
        self.chosen = self.plan_path[plan]
        self.before = torch.stack([s0, lateral0, slope0, length[me, plan]])
        self.debug = {"path": xy[me, plan], "plan": plan, "lateral": lateral0}

        # 5. steering and speed
        steer = steer_along(road, obs, lambda s: self.lateral_on(self.chosen, s, *self.before))
        fastest2 = fastest2[me, plan]
        brake_in_time = torch.sqrt(fastest2 + 2 * 3.0 * (S[me, plan, 1:-1] - s0[:, None])).amin(1)            # with 3 m/s2
        tyres_busy = (v0 ** 2 / fastest2[:, :5].amin(1)).clamp(0, 1)                   # tyres that work sideways can not push as well
        speed = torch.minimum(self.limits[self.chosen, road.index(s0 + 0.15 * v0)], brake_in_time)
        speed = torch.minimum(speed, v0 + 1.5 - 1.2 * tyres_busy)
        speed = torch.where(self.plan_wait[plan] > 0, torch.minimum(speed, waiting_speed(lead_speed, r.distance, v0)), speed)
        return torch.stack([steer, self.emergency(r, D[me, plan], v0, speed, lead, lead_speed)], 1)

    def emergency(self, r, lateral, v0, speed, lead, lead_speed):
        """Whatever the plan says: brake when the car in front is still in our way 0.3 s from now, and there is only just enough road left
        to slow down to its speed (0.2 s delay, then 3 m/s2)."""
        me = torch.arange(len(v0), device=v0.device)
        in_way = (r.future_lateral[me, r.first, 2] - lateral[:, 2]).abs() < CAR_WIDTH + 0.02
        its_speed = torch.minimum(lead_speed, ((lead[:, 3] - lead[:, 1]) / (2 * DT)).clamp(min=0))
        closing = (v0 - its_speed).clamp(min=0)
        danger = in_way & (r.distance - CAR_LENGTH < 0.1 + 0.2 * closing + closing ** 2 / 6)
        return torch.where(danger, torch.minimum(speed, (its_speed - 0.5).clamp(min=0)), speed)
