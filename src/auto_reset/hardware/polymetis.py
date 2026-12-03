"""Upload complete, timed arm segments to the existing Polymetis service.

DroidAuto validates the planned path and verifies measured arrival. Polymetis
runs the joint reference at its own rate using the station's joint PD gains.
"""

import io
import logging
import time
from urllib.parse import urlsplit

import numpy as np


LOG = logging.getLogger(__name__)
CONTROLLER_HZ = 1000
TRACKING_ERROR_RAD = 0.10
ENDPOINT_ERROR_RAD = 0.008
SETTLE_VELOCITY_RAD_S = 0.02
SETTLE_S = 0.2
SETTLE_TIMEOUT_S = 2.0
RPC_TIMEOUT_S = 2.0
FEEDBACK_PERIOD_S = 0.05
SERVICE = "/PolymetisControllerServer/"


class TrajectoryCancelled(InterruptedError):
    """The operator cancelled a Polymetis trajectory."""


class PolymetisArm:
    """Owns the trajectory episode started by a single reset arm adapter."""

    def __init__(self, droid_endpoint, *, channel=None):
        try:
            from . import _polymetis_pb2 as messages
            if channel is None:
                import grpc
        except ImportError as exc:
            raise RuntimeError("Install DroidAuto's updated gRPC dependencies with python -m pip install -e .") from exc

        self.messages = messages
        host = urlsplit(droid_endpoint).hostname
        if host is None:
            raise ValueError(f"DROID endpoint has no host for Polymetis: {droid_endpoint}")
        self.channel = channel if channel is not None else grpc.insecure_channel(f"{host}:50051")
        get_metadata = self.channel.unary_unary(
            SERVICE + "GetRobotClientMetadata", request_serializer=messages.Empty.SerializeToString,
            response_deserializer=messages.RobotClientMetadata.FromString,
        )
        self.get_state = self.channel.unary_unary(
            SERVICE + "GetRobotState", request_serializer=messages.Empty.SerializeToString,
            response_deserializer=messages.RobotState.FromString,
        )
        self.get_episode = self.channel.unary_unary(
            SERVICE + "GetEpisodeInterval", request_serializer=messages.Empty.SerializeToString,
            response_deserializer=messages.LogInterval.FromString,
        )
        self.set_controller = self.channel.stream_unary(
            SERVICE + "SetController", request_serializer=messages.ControllerChunk.SerializeToString,
            response_deserializer=messages.LogInterval.FromString,
        )
        self.terminate_controller = self.channel.unary_unary(
            SERVICE + "TerminateController", request_serializer=messages.Empty.SerializeToString,
            response_deserializer=messages.LogInterval.FromString,
        )
        try:
            metadata = get_metadata(messages.Empty(), timeout=RPC_TIMEOUT_S)
            if metadata.hz != CONTROLLER_HZ or metadata.dof != 7 or metadata.ee_link_name != "panda_link8":
                raise ValueError("Polymetis must report seven Panda joints, the panda_link8 flange and a 1 kHz controller")
            self.gains = np.asarray([metadata.default_Kq, metadata.default_Kqd], dtype=float)
            if self.gains.shape != (2, 7) or not np.isfinite(self.gains).all() or np.any(self.gains <= 0):
                raise ValueError("Polymetis must supply seven positive joint PD gains")
        except Exception:
            self.channel.close()
            raise

    def close(self):
        """Close the command channel after the reset."""
        self.channel.close()

    def cancel(self, episode_start):
        """Terminate the episode only while it is still the active one."""
        interval = self.get_episode(self.messages.Empty(), timeout=RPC_TIMEOUT_S)
        if interval.start == episode_start and interval.end == -1:
            self.terminate_controller(self.messages.Empty(), timeout=RPC_TIMEOUT_S)

    def follow_trajectory(self, trajectories, *, timeout_s, cancel_event=None):
        """Send one policy for adjacent moves, then verify measured arrival."""
        import torch
        from .polymetis_policy import JointTrajectoryPolicy

        positions, velocities = self._join_trajectories(trajectories)
        if not np.isfinite(timeout_s) or timeout_s <= len(positions) / CONTROLLER_HZ + SETTLE_S:
            raise ValueError("Motion timeout must allow the trajectory and final settling")
        if cancel_event is not None and cancel_event.is_set():
            raise TrajectoryCancelled("Cancellation requested before trajectory playback")

        archive = None
        settle_ticks = round(SETTLE_S * CONTROLLER_HZ)
        if len(positions) > 1:
            policy = JointTrajectoryPolicy(
                *(torch.as_tensor(data, dtype=torch.float32, device="cpu") for data in
                  (positions, velocities, *self.gains)),
                settle_ticks=settle_ticks, settle_limit=round(SETTLE_TIMEOUT_S * CONTROLLER_HZ),
                tracking_rad=TRACKING_ERROR_RAD, endpoint_rad=ENDPOINT_ERROR_RAD,
                settle_velocity=SETTLE_VELOCITY_RAD_S,
            )
            buffer = io.BytesIO()
            torch.jit.save(torch.jit.script(policy), buffer)
            archive = buffer.getvalue()

        q, dq = self._read_feedback()
        if np.max(np.abs(q - positions[0])) > ENDPOINT_ERROR_RAD or np.max(np.abs(dq)) > SETTLE_VELOCITY_RAD_S:
            raise RuntimeError("Arm is not settled at the start of the planned trajectory")
        current = self.get_episode(self.messages.Empty(), timeout=RPC_TIMEOUT_S)
        if current.start >= 0 and current.end == -1:
            raise RuntimeError("Polymetis already has an active arm policy")
        if archive is None:
            return
        if cancel_event is not None and cancel_event.is_set():
            raise TrajectoryCancelled("Cancellation requested before trajectory upload")
        deadline = time.monotonic() + timeout_s
        chunks = (
            self.messages.ControllerChunk(torchscript_binary_chunk=archive[index:index + 1024])
            for index in range(0, len(archive), 1024)
        )
        try:
            episode = self.set_controller(chunks, timeout=RPC_TIMEOUT_S)
        except Exception as exc:
            raise RuntimeError("Polymetis did not acknowledge the upload. Check controller state before retrying.") from exc
        if episode.start <= current.start or episode.start < 0:
            raise RuntimeError("Polymetis returned no episode for the trajectory upload")
        episode_start = episode.start
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise TrajectoryCancelled("Cancellation requested during trajectory playback")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Polymetis trajectory exceeded the motion timeout")
                episode = self.get_episode(self.messages.Empty(), timeout=min(RPC_TIMEOUT_S, remaining))
                if episode.start != episode_start:
                    raise RuntimeError("Polymetis replaced the reset's arm policy")
                q, dq = self._read_feedback(timeout_s=min(RPC_TIMEOUT_S, remaining))
                if episode.end != -1:
                    # The pinned server's episode end is inclusive. The last
                    # trajectory sample also counts as the first settling tick.
                    if episode.end - episode_start + 1 < len(positions) - 1 + settle_ticks:
                        raise RuntimeError("Polymetis ended the policy before the trajectory finished tracking")
                    error = np.max(np.abs(q - positions[-1]))
                    if error > ENDPOINT_ERROR_RAD or np.max(np.abs(dq)) > SETTLE_VELOCITY_RAD_S:
                        raise RuntimeError(f"Polymetis policy ended before the arm settled at its goal ({error:.4f} rad)")
                    return
                time.sleep(min(FEEDBACK_PERIOD_S, remaining))
        except (Exception, KeyboardInterrupt):
            try:
                self.cancel(episode_start)
            except Exception:
                LOG.warning("Could not confirm termination of Polymetis episode %s", episode_start, exc_info=True)
            raise

    @staticmethod
    def _join_trajectories(trajectories):
        """Join validated paths on the controller clock without duplicate seam samples."""
        positions, velocities = [], []
        previous = None
        for trajectory in trajectories:
            times = np.asarray(trajectory["time_s"], dtype=float)
            q = np.asarray(trajectory["joint_positions_rad"], dtype=float)
            dq = np.asarray(trajectory["joint_velocities_rad_s"], dtype=float)
            if (times.ndim != 1 or len(times) == 0 or times[0] != 0
                    or q.shape != (len(times), 7) or dq.shape != q.shape
                    or not np.isfinite(times).all() or not np.isfinite([q, dq]).all()):
                raise ValueError("Polymetis needs finite, timed seven-joint positions and velocities")
            intervals = np.diff(times)
            if (np.any(intervals <= 0) or not np.allclose(intervals[:-1], 1 / CONTROLLER_HZ, atol=1e-8, rtol=0)
                    or len(intervals) and intervals[-1] > 1 / CONTROLLER_HZ + 1e-6
                    or np.max(np.abs(dq[[0, -1]])) > SETTLE_VELOCITY_RAD_S):
                raise ValueError("Polymetis needs a 1 kHz rest-to-rest cuRobo trajectory")
            if previous is not None and not np.allclose(q[0], previous, atol=1e-5, rtol=0):
                raise ValueError("Adjacent cuRobo trajectories have different joint positions at their join")
            offset = 0 if previous is None else 1
            positions.append(q[offset:])
            velocities.append(dq[offset:])
            previous = q[-1]
        if not positions:
            raise ValueError("Polymetis needs at least one cuRobo trajectory")
        return np.concatenate(positions), np.concatenate(velocities)

    def _read_feedback(self, *, timeout_s=RPC_TIMEOUT_S):
        """Read current joint state and the hardware client fault flag."""
        state = self.get_state(self.messages.Empty(), timeout=timeout_s)
        timestamp = state.timestamp.seconds + state.timestamp.nanos / 1e9
        if state.error_code:
            raise RuntimeError(f"Franka reported a hardware fault during Polymetis playback ({state.error_code})")
        if abs(time.time() - timestamp) > 0.5:
            raise RuntimeError("Polymetis joint feedback is stale or the station clocks differ")
        joints, velocities = np.asarray(state.joint_positions), np.asarray(state.joint_velocities)
        if joints.shape != (7,) or velocities.shape != (7,) or not np.isfinite([joints, velocities]).all():
            raise RuntimeError("Polymetis returned invalid joint feedback")
        return joints, velocities
