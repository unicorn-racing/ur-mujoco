"""Stanley controller on the race line with the planned speed (Thrun et al. 2006). Uses the true pose and the map of the track.

    steer = - direction error - atan(k * distance of the front axle / speed) + steering that the corner itself needs

"Direction" is where the car moves, not where it points: in a fast corner the two differ by several degrees.
As in raceline.py, the car is first moved ahead to the time when the steering command begins to act.
"""
import torch

from racing.drivers.bicycle import Follower, wrap


class Driver(Follower):
    def __init__(self, k=3.5, direction=1.0, damping=0.05, understeer=0.016, speed_ahead=0.12, scale=1.0, safety=0.7, margin=0.25, top_speed=8.0):
        """k [1/s]: pull towards the line. direction: share of the direction error that is corrected. damping [s]: against yaw oscillation.
        The other arguments are those of raceline.py."""
        self.k, self.direction, self.damping, self.understeer = k, direction, damping, understeer
        self.speed_ahead, self.scale = speed_ahead, scale
        self.plan = dict(safety=safety, margin=margin, top_speed=top_speed)

    def act(self, obs):
        state = self.now(obs)
        wanted = self.scale * self.line.at(state[:, 0] + self.speed_ahead * state[:, 3])["v"]
        speed = self.gentle(state, self.careful(state, wanted))
        place, left, heading, v, vy, rate = self.after_delay(state, speed).unbind(1)[:6]
        axle = self.sim.wheelbase
        road = self.line.at(place + axle * heading.cos())                            # the line at the front axle
        distance = left + axle * torch.sin(heading) + 0.5 * road["kappa"] * axle ** 2 * -1
        moving = wrap(heading + torch.atan2(vy - self.car.rear * rate, v + 0.5))     # direction of motion of the rear axle
        tyre = v * v * road["kappa"] + road["push"]                                  # sideways force the tyres must give [m/s2]
        corner = torch.atan(axle * road["kappa"]) + self.understeer * tyre / road["load"].clamp(min=0.5)
        steer = corner - self.direction * moving - torch.atan(self.k * distance / (v + 0.5)) - self.damping * (rate - v * road["kappa"])
        return self.send(steer, speed)
