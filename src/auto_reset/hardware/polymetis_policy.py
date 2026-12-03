"""Finite joint trajectory evaluated on the Polymetis controller clock.

The policy uses the robot's existing default joint-space PD gains. It captures
no control-PC state and uses only standard TorchScript operators.
"""

from typing import Dict

import torch


class JointTrajectoryPolicy(torch.nn.Module):
    """Advance one sample per controller tick and settle at the final target."""

    def __init__(self, positions, velocities, kp, kd, *, settle_ticks: int, settle_limit: int,
                 tracking_rad: float, endpoint_rad: float, settle_velocity: float):
        super().__init__()
        self.register_buffer("positions", positions)
        self.register_buffer("velocities", velocities)
        self.register_buffer("kp", kp)
        self.register_buffer("kd", kd)
        self.settle_ticks = settle_ticks
        self.settle_limit = settle_limit
        self.tracking_rad = tracking_rad
        self.endpoint_rad = endpoint_rad
        self.settle_velocity = settle_velocity
        self.index = 0
        self.final_ticks = 0
        self.quiet_ticks = 0
        self.terminated = False

    @torch.jit.export
    def is_terminated(self) -> bool:
        return self.terminated

    def forward(self, state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        joints = state["joint_positions"]
        velocities = state["joint_velocities"]
        if self.terminated or not bool(torch.isfinite(joints).all() and torch.isfinite(velocities).all()):
            self.terminated = True
            return {"joint_torques": torch.zeros_like(joints)}
        delta = self.positions[self.index] - joints
        error = torch.max(torch.abs(delta))
        if (error > self.tracking_rad
                or self.index == 0 and (error > self.endpoint_rad
                                       or torch.max(torch.abs(velocities)) > self.settle_velocity)):
            self.terminated = True
            return {"joint_torques": -self.kd * velocities}
        torque = self.kp * delta + self.kd * (self.velocities[self.index] - velocities)
        if self.index < self.positions.size(0) - 1:
            self.index += 1
        else:
            self.final_ticks += 1
            if error <= self.endpoint_rad and torch.max(torch.abs(velocities)) <= self.settle_velocity:
                self.quiet_ticks += 1
            else:
                self.quiet_ticks = 0
            if self.quiet_ticks >= self.settle_ticks or self.final_ticks >= self.settle_limit:
                self.terminated = True
        return {"joint_torques": torque}
