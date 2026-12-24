"""Where will the other car be in the next two seconds?

    python -m racing.rivals.predict ASSETS [--track FOLDER]         error of both predictions against bots of different styles

Input: place on the road (s, lateral) and speed of the rival now, from the simulator or from detect.py, and the map of the track.
    constant   the rival keeps the speed of now along the road, and its lateral offset
    profile    the rival drives as fast as it did lately, but no faster than the race-line speed for the corners ahead (times
               the share of it that this rival used in the last corners), and it finishes the sideways move of now
"""
import argparse

import torch

from racing.rivals.road import Road

DT = 0.1                                   # s, step of the prediction


def progress_speed(road, s, lateral, speed):
    """Speed along the centre line: a car on the inside of a corner moves along faster than its own speed."""
    return speed / (1 - road.curvature[road.index(s)] * lateral).clamp(min=0.4)


def constant(road, s, lateral, speed, horizon=2.0):
    """s (..., H) at DT, 2 DT, ... horizon."""
    t = DT * torch.arange(1, int(round(horizon / DT)) + 1, device=s.device)
    return s[..., None] + progress_speed(road, s, lateral, speed)[..., None] * t


def profile(road, limit, s, lateral, speed, usual, care=1.0, horizon=2.0, accelerate=3.0, brake=4.0):
    """limit (n): race-line speed for every centre-line point. usual, care: how this rival drives (class Habits)."""
    out, v = [], speed
    for _ in range(int(round(horizon / DT))):
        want = torch.minimum(usual, care * limit[road.index(s + 0.2 * v)])
        v = v + (want - v).clamp(-brake * DT, accelerate * DT)
        s = s + progress_speed(road, s, lateral, v) * DT
        out.append(s)
    return torch.stack(out, -1)


def sideways(road, s, lateral, yaw, speed, horizon=2.0, fade=0.4):
    """Lateral offset (..., H): the sideways speed of now fades away with the time constant fade [s]. fade = 0: offset of now."""
    t = DT * torch.arange(1, int(round(horizon / DT)) + 1, device=s.device)
    away = speed * torch.sin((yaw - road.yaw[road.index(s)] + torch.pi) % (2 * torch.pi) - torch.pi)
    room = road.width / 2 - 0.139                                                     # half a car stays on the road
    return (lateral[..., None] + away[..., None] * fade * (1 - torch.exp(-t / max(fade, 1e-6)))).clamp(-room, room)


class Recent:
    """Largest value of the last seconds: jumps up at once, forgets slowly (forget per second)."""

    def __init__(self, dt, forget):
        self.step, self.value = dt * forget, None

    def update(self, x):
        x = torch.nan_to_num(x)
        self.value = x if self.value is None or self.value.shape != x.shape else torch.maximum(x, self.value - self.step)
        return self.value

    def restart(self, cars):
        if self.value is not None:
            self.value = self.value.clone()
            self.value[cars] = 0


class Habits:
    """Learns while driving behind a rival: usual = speed it reached lately [m/s], care = its corner speed / race-line speed there."""

    def __init__(self, road, limit, dt):
        self.road, self.limit, self.top, self.care = road, limit, Recent(dt, forget=0.3), None
        half = int(0.5 / road.ds)                                                     # a corner = slowest place within 0.5 m
        around = torch.cat([limit[-half:], limit, limit[:half]])[None, None]
        self.corner = limit <= 1.03 * -torch.nn.functional.max_pool1d(-around, 2 * half + 1, 1)[0, 0]

    def update(self, s, speed):
        speed = torch.nan_to_num(speed)
        usual, i = self.top.update(speed), self.road.index(torch.nan_to_num(s))
        if self.care is None or self.care.shape != speed.shape:
            self.care = torch.ones_like(speed)
        now = self.corner[i] & (self.limit[i] < 0.9 * usual) & (speed > 0.5)          # in a corner that slows it down
        self.care = torch.where(now, self.care + 0.3 * ((speed / self.limit[i]).clamp(0.4, 1.1) - self.care), self.care)
        return usual, self.care

    def restart(self, cars):
        self.top.restart(cars)
        if self.care is not None:
            self.care[cars] = 1


def evaluate(assets, track=None, seconds=20, cars=16, physics="auto", styles=None):
    """Drive bots, predict from every moment, compare with what they did. styles: only these tests.
    Rows: style, method, time ahead, errors [m] (along the road mean and 95%, sideways mean)."""
    from racing import core
    import model
    from racing.drivers import bot
    tests = {"steady 2 m/s": dict(speed=2), "race_line 4 m/s": dict(style="race_line", speed=4), "weave 2.5 m/s": dict(style="weave", speed=2.5),
              "slow_corner 4 m/s": dict(style="slow_corner", speed=4), "mistakes 2.5 m/s": dict(style="mistakes", speed=2.5)}
    road = Road(model.Line(track or assets, "track"))
    limit = road.speed_limit(road.race_line(0.2), 5.0, 4.5)
    rows = []
    for name, arguments in tests.items():
        if styles and name not in styles:
            continue
        result = core.run(bot.Driver(**arguments), assets, track=track, cars=cars, seconds=seconds, keep=cars, physics=physics)
        progress, state, dt = torch.tensor(result.log["progress"]), torch.tensor(result.log["state"]), result.meta["dt"]
        start = torch.arange(cars) * road.n // cars * road.ds
        s, lateral, speed = start + progress, state[:, :, 3], state[:, :, 0].clamp(min=0)
        yaw = road.yaw[road.index(s)] + state[:, :, 4]                                # state 4: heading against the road
        habits, H = Habits(road, limit, dt), 2.0
        usual, care = (torch.stack(x) for x in zip(*[habits.update(a, v) for a, v in zip(s, speed)]))
        frames = int(round(H / dt))
        now = slice(40, len(s) - frames)                                              # after the standing start
        off = torch.tensor(result.log["done"]) > 0
        clean = torch.stack([~off[k:k + frames + 1].any(0) for k in range(40, len(s) - frames)])       # no exit on the way
        guess = {"constant": constant(road, s[now], lateral[now], speed[now]), "profile": profile(road, limit, s[now], lateral[now], speed[now], usual[now], care[now])}
        side = {"constant": sideways(road, s[now], lateral[now], yaw[now], speed[now], fade=0), "profile": sideways(road, s[now], lateral[now], yaw[now], speed[now])}
        for method, future in guess.items():
            for ahead in (0.5, 1.0, 2.0):
                k = int(round(ahead / dt))
                along = (future[..., int(round(ahead / DT)) - 1] - s[40 + k:40 + k + len(clean)]).abs()[clean]
                aside = (side[method][..., int(round(ahead / DT)) - 1] - lateral[40 + k:40 + k + len(clean)]).abs()[clean]
                rows.append((name, method, ahead, along.mean().item(), along.quantile(0.95).item(), aside.mean().item()))
    return rows


def table(rows):
    out = ["| rival | prediction | ahead [s] | along the road: mean [m] | 95% [m] | sideways: mean [m] |", "|---|---|---|---|---|---|"]
    return "\n".join(out + [f"| {n} | {m} | {t:.1f} | {a:.2f} | {b:.2f} | {c:.2f} |" for n, m, t, a, b, c in rows])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("assets")
    a.add_argument("--track")
    a.add_argument("--physics", default="auto", choices=("auto", "cpu", "warp"))
    a = a.parse_args()
    print(table(evaluate(a.assets, a.track, physics=a.physics)))
