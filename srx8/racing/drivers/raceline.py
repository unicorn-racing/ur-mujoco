"""Pure pursuit on the race line with the planned speed. Uses the true pose and the map of the track.

Three things on top of drivers/pure_pursuit.py:
- the car is first moved ahead to the time when the steering command begins to act (delay about 54 ms),
- the front tyres slip more than the rear tyres in a fast corner, so more steering is added there,
- the speed command is read a little ahead, because the motor needs time to follow.
"""
import torch

from racing.drivers.bicycle import Follower


class Driver(Follower):
    def __init__(self, look=0.5, look_per_speed=0.05, understeer=0.017, speed_ahead=0.12, scale=1.0, safety=0.7, margin=0.25, top_speed=8.0):
        """look [m]: distance to the point that is aimed at. understeer [rad per m/s2]. speed_ahead [s]. scale: planned speed times this.
        safety, margin, top_speed: settings of racing/plan.py."""
        self.look, self.gain, self.understeer, self.speed_ahead, self.scale = look, look_per_speed, understeer, speed_ahead, scale
        self.plan = dict(safety=safety, margin=margin, top_speed=top_speed)

    def act(self, obs):
        state = self.now(obs)
        wanted = self.scale * self.line.at(state[:, 0] + self.speed_ahead * state[:, 3])["v"]
        speed = self.gentle(state, self.careful(state, wanted))
        place, left, heading, v = self.after_delay(state, speed).unbind(1)[:4]
        here, look = self.line.at(place), self.look + self.gain * v
        target = self.line.at(place + look)
        x, y = here["x"] - left * here["yaw"].sin(), here["y"] + left * here["yaw"].cos()
        dx, dy = target["x"] - x, target["y"] - y
        angle = torch.atan2(dy, dx) - here["yaw"] - heading
        curvature = 2 * torch.sin(angle) / torch.hypot(dx, dy)
        tyre = v * v * curvature + here["push"]                                      # sideways force the tyres must give [m/s2]
        steer = torch.atan(self.sim.wheelbase * curvature) + self.understeer * tyre / here["load"].clamp(min=0.5)
        return self.send(steer, speed)
