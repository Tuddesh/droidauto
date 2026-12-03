"""Existing DROID hardware backend, independent of experiment entry points.

Connections and controller initialization are explicit. DROID provides arm
feedback, gripper commands, standalone endpoints and continuous joint targets.
"""

from dataclasses import dataclass
import logging
import time

import numpy as np

from scene.transforms import pose_to_transform, transform


LOG = logging.getLogger(__name__)
MIN_FINGERTIP_BASE_Z_M = -0.038  # 2 mm above the table at base Z = -0.040 m.
FLANGE_TO_CLOSED_FINGERTIP_M = 0.178
GRIPPER_SETTLE_S = 2.5
DROID_SETPOINT_PERIOD_S = 1 / 15
TRACKING_ERROR_RAD = 0.1
ENDPOINT_ERROR_RAD = 0.1
SETTLE_VELOCITY_RAD_S = 0.02
TRAJECTORY_RPC_TIMEOUT_S = 2.0


class IKUnreachableError(RuntimeError):
    """The solver returned no feasible joint configuration for this target."""


class TrajectoryCancelled(InterruptedError):
    """Cancellation stopped continuous DROID joint commands."""


@dataclass
class RobotState:
    tool_pose: np.ndarray
    joints: np.ndarray
    joint_velocities: np.ndarray
    timestamp_s: float
    command_successful: bool


class DroidRobot:
    def __init__(self, endpoint="tcp://192.168.88.12:4242", client=None, max_state_age_s=0.5,
                 *, ik_config=None):
        self.endpoint = endpoint
        self._client = client
        self._owns_client = client is None
        self.max_state_age_s = max_state_age_s
        self._last_stamp = None
        self.ik_config = ik_config
        self._ik_solver = None
        self.last_ik = None

    def __enter__(self):
        if self._client is None:
            import zerorpc
            self._client = zerorpc.Client(heartbeat=20, timeout=60)
            self._client.connect(self.endpoint)
        return self

    def __exit__(self, *_):
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def initialize(self):
        """Explicitly launch controllers and attach only when both interfaces work."""
        self._relaunch_controllers()
        self._last_stamp = None

    def _relaunch_controllers(self, timeout_s: float = 30.0, poll_interval_s: float = 0.5) -> None:
        """Initialize using existing DROID RPCs, with one bounded gripper recovery.

        The gripper client can swallow the metadata RPC error and return a
        half-built GripperInterface. Retry transient attachment failures. If
        gripper metadata remains unavailable for five seconds, relaunch the
        existing controllers once within this initialization call. No server
        files or installed drivers are modified. Unrelated errors propagate.
        """
        import zerorpc

        if not np.isfinite([timeout_s, poll_interval_s]).all() or min(timeout_s, poll_interval_s) <= 0:
            raise ValueError("Startup timeout and polling interval must be positive")
        print("Starting arm and gripper controllers...", flush=True)
        self._client.launch_controller()
        print("Attaching arm and gripper interfaces...", flush=True)
        deadline = time.monotonic() + timeout_s
        last_error = None
        waiting_reported = False
        attached = False
        previous_stamp = None
        metadata_pending = False
        metadata_missing_since = None
        recovery_used = False
        while True:
            try:
                if not attached:
                    self._client.launch_robot()
                    attached = True
                # The gripper metadata attribute alone does not establish a
                # functioning state connection. Exercise the complete read path.
                state, timestamps = self._client.get_robot_state()
                if (np.asarray(state["joint_positions"]).shape != (7,)
                        or not np.isfinite(state["joint_positions"]).all()
                        or not np.isfinite(float(state["gripper_position"]))):
                    raise RuntimeError("DROID initialized but returned invalid arm/gripper feedback")
                stamp = (float(timestamps["robot_timestamp_seconds"])
                         + float(timestamps["robot_timestamp_nanos"]) / 1e9)
                if not np.isfinite(stamp):
                    raise RuntimeError("DROID initialized but returned an invalid feedback timestamp")
                if previous_stamp is not None and stamp > previous_stamp:
                    print("Arm and gripper interfaces ready; robot feedback is advancing.", flush=True)
                    return
                previous_stamp = stamp
                last_error = None
                metadata_missing_since = None
            except zerorpc.exceptions.RemoteError as exc:
                message = f"{exc.msg}\n{exc.traceback}"
                missing_metadata = (exc.name == "AttributeError" and (
                    ("GripperInterface" in message and "metadata" in message)
                    or "_max_gripper_width" in message))
                grpc_starting = (exc.name == "_InactiveRpcError" and any(text in message for text in (
                    "Robot context not valid", "StatusCode.UNAVAILABLE", "StatusCode.CANCELLED")))
                # The existing gripper server returns None until driver metadata
                # is registered; gRPC reports this as a serialization failure.
                metadata_pending = (exc.name == "_InactiveRpcError" and "StatusCode.INTERNAL" in message
                                    and any(text in message.lower() for text in (
                                        "failed to serialize response", "exception serializing response")))
                if not (missing_metadata or grpc_starting or metadata_pending):
                    raise
                last_error = exc
                attached = False
                previous_stamp = None
                now = time.monotonic()
                if missing_metadata or metadata_pending:
                    if metadata_missing_since is None:
                        metadata_missing_since = now
                    if not recovery_used and now - metadata_missing_since >= 5.0 and now < deadline:
                        LOG.warning("Gripper initialization stayed incomplete; recovering DROID controllers once.")
                        recovery_used = True
                        self._client.launch_controller()
                        metadata_missing_since = None
                else:
                    metadata_missing_since = None
                if not waiting_reported:
                    print(f"Interfaces not ready ({exc.name}); waiting within this startup...", flush=True)
                    waiting_reported = True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if last_error is None:
                    detail = "Robot feedback remained frozen after interface attachment."
                elif last_error.name == "AttributeError" or metadata_pending:
                    detail = "Gripper metadata stayed unavailable."
                    if recovery_used:
                        detail += " One controller recovery was already attempted."
                else:
                    detail = str(last_error.msg)
                raise TimeoutError(f"DROID startup did not become ready within {timeout_s:g} s. {detail}") from last_error
            time.sleep(min(poll_interval_s, remaining))

    def read_state(self, *, rpc_timeout_s=None) -> RobotState:
        # Adjacent orchestration calls can fall within one server update. Allow
        # a brief wait for a new sample; never reuse a frozen sample for motion.
        rpc_options = {} if rpc_timeout_s is None else {"timeout": rpc_timeout_s}
        for attempt in range(4):
            state, stamp = self._client.get_robot_state(**rpc_options)
            timestamp = float(stamp["robot_timestamp_seconds"]) + float(stamp["robot_timestamp_nanos"]) / 1e9
            if self._last_stamp is None or timestamp > self._last_stamp:
                break
            if attempt < 3:
                time.sleep(0.01)
        if not np.isfinite(timestamp) or abs(time.time() - timestamp) > self.max_state_age_s:
            raise RuntimeError("Robot feedback is stale or PC/NUC clocks differ")
        if self._last_stamp is not None and timestamp <= self._last_stamp:
            raise RuntimeError("Robot feedback timestamp did not advance")
        self._last_stamp = timestamp
        joints = np.asarray(state["joint_positions"], dtype=float)
        velocities = np.asarray(state["joint_velocities"], dtype=float)
        if joints.shape != (7,) or velocities.shape != (7,) or not np.isfinite([joints, velocities]).all():
            raise RuntimeError("Expected seven finite measured joint positions and velocities")
        return RobotState(pose_to_transform(state["cartesian_position"]), joints,
                          velocities, timestamp, bool(state["prev_command_successful"]))

    def require_stationary(self) -> RobotState:
        first = self.read_state()
        time.sleep(0.15)
        second = self.read_state()
        if (np.max(np.abs(second.joint_velocities)) > 0.05
                or np.max(np.abs(second.joints - first.joints)) > 0.005):
            raise RuntimeError("Arm is moving; stationary feedback is required")
        return second

    def read_calibration_pose(self) -> tuple[np.ndarray, dict]:
        """Read the tool pose for an operator-triggered stationary capture.

        No age, clock synchronization, advancing-timestamp or velocity gate:
        the operator establishes stationarity when requesting calibration.
        """
        state, timestamps = self._client.get_robot_state()
        return pose_to_transform(state["cartesian_position"]), timestamps

    @staticmethod
    def _clip_cartesian_target(target) -> np.ndarray:
        """Raise a flange target to keep the closed fingertips at Z >= -38 mm.

        The closed fingertips are 178 mm along flange +Z. Only base-frame Z is
        changed; XY and orientation are preserved. This constrains endpoints,
        not DROID's joint-space trajectory or arbitrary direct joint commands.
        """
        target = transform(target)
        offset_z = float(target[2, 2]) * FLANGE_TO_CLOSED_FINGERTIP_M
        minimum_flange_z = MIN_FINGERTIP_BASE_Z_M - offset_z
        if target[2, 3] < minimum_flange_z:
            requested_point_z = float(target[2, 3]) + offset_z
            target[2, 3] = minimum_flange_z
            LOG.warning(
                "Clipped Cartesian target: closed-fingertip base Z %.4f m -> %.4f m "
                "(flange Z raised to %.4f m; XY and orientation preserved)",
                requested_point_z, MIN_FINGERTIP_BASE_Z_M, minimum_flange_z,
            )
        return target

    def joint_target_for_pose(self, target, *, seed_joints=None):
        """Solve flange IK locally on CUDA and return joints in DROID order.

        The cached cuRobo solver uses the Panda arm, without the stock Panda Hand
        collision geometry. Joint bounds come from station configuration and
        are intersected with the model limits before optimization. Supplying a
        seed allows a whole endpoint sequence to be solved without robot calls.
        No remote IK, Cartesian command or CPU fallback is used.
        """
        target = self._clip_cartesian_target(target)
        self.last_ik = None
        if self.ik_config is None:
            raise ValueError("Local cuRobo IK requires the station's ik configuration; see station.example.json")
        try:
            import torch
            from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
            from curobo.types import DeviceCfg, GoalToolPose, JointState, Pose
        except ImportError as exc:
            raise RuntimeError("Install DroidAuto's CUDA dependencies from environment.yml; "
                               "local IK requires CUDA PyTorch and cuRobo V2") from exc
        from scipy.spatial.transform import Rotation

        options = self.ik_config
        device = torch.device(options["device"])
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("cuRobo IK requires an available NVIDIA CUDA GPU; CPU fallback is disabled")
        if self._ik_solver is None:
            from ..curobo_trajectory import JOINT_NAMES, make_robot_model

            seeds = options["num_seeds"]
            if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 1:
                raise ValueError("ik.num_seeds must be a positive integer")
            for key in ("position_tolerance_m", "orientation_tolerance_rad"):
                if not np.isfinite(options[key]) or options[key] <= 0:
                    raise ValueError(f"ik.{key} must be finite and positive")
            device_cfg = DeviceCfg(device=device, dtype=torch.float32)
            model = make_robot_model(options, device_cfg)
            bounds = model.kinematics.get_joint_limits()
            scene = None
            camera_centers = options.get("auxiliary_camera_centers_m", {})
            if not isinstance(camera_centers, dict):
                raise ValueError("ik.auxiliary_camera_centers_m must map camera names to base-frame XYZ")
            if camera_centers:
                from curobo.scene import Scene, Sphere

                meshes = []
                for name, xyz in camera_centers.items():
                    center = np.asarray(xyz, dtype=float)
                    if center.shape != (3,) or not np.isfinite(center).all() or not np.any(center):
                        raise ValueError(f"Auxiliary camera {name} needs a measured, nonzero base-frame XYZ in metres")
                    # The pinned world collision loader consumes meshes, not raw spheres.
                    meshes.append(Sphere(name=name, radius=0.100, pose=[*center.tolist(), 1, 0, 0, 0]).get_mesh())
                scene = Scene(mesh=meshes)
            config = InverseKinematicsCfg.create(
                robot=model, device_cfg=device_cfg,
                num_seeds=seeds, self_collision_check=True, scene_model=scene,
                position_tolerance=options["position_tolerance_m"],
                orientation_tolerance=options["orientation_tolerance_rad"],
                use_cuda_graph=options.get("use_cuda_graph", False),
            )
            self._ik_solver = InverseKinematics(config)
            self._ik_bounds = bounds.position.clone()
            self._ik_joint_names = list(JOINT_NAMES)
            print(f"cuRobo IK on {torch.cuda.get_device_name(device)} ({device}); flange panda_link8; "
                  f"CUDA graphs {'enabled' if config.use_cuda_graph else 'disabled'}", flush=True)
        seed = np.asarray(self.read_state().joints if seed_joints is None else seed_joints, dtype=float)
        if seed.shape != (7,) or not np.isfinite(seed).all():
            raise ValueError("IK seed must contain seven finite joint angles")
        current = torch.tensor(seed[None, :], device=device, dtype=torch.float32)
        xyzw = Rotation.from_matrix(target[:3, :3]).as_quat()
        goal = Pose(position=torch.tensor(target[None, :3, 3], device=device, dtype=torch.float32),
                    quaternion=torch.tensor(xyzw[[3, 0, 1, 2]][None, :], device=device, dtype=torch.float32))
        result = self._ik_solver.solve_pose(
            GoalToolPose.from_poses({options["tool_frame"]: goal}, num_goalset=1),
            current_state=JointState.from_position(current, joint_names=self._ik_joint_names),
            return_seeds=options["num_seeds"],
        )
        output = result.js_solution
        order = [output.joint_names.index(name) for name in self._ik_joint_names]
        candidates = output.position[..., order].reshape(-1, 7)
        if not candidates.is_cuda or not result.success.is_cuda:
            raise RuntimeError("cuRobo returned CPU results; CUDA-only IK is required")
        valid = (result.success.reshape(-1) & torch.isfinite(candidates).all(dim=1) &
                 (candidates >= self._ik_bounds[0]).all(dim=1) &
                 (candidates <= self._ik_bounds[1]).all(dim=1))
        if not valid.any().item():
            raise IKUnreachableError(
                "cuRobo found no feasible IK solution within the configured joint bounds; no command sent"
            )
        distance = ((candidates - current) ** 2).sum(dim=1).masked_fill(~valid, float("inf"))
        selected = int(distance.argmin().item())
        solution = candidates[selected]
        joints = solution.detach().cpu().tolist()
        self.last_ik = {
            "backend": "curobo", "device": str(device), "target_pose": target.tolist(),
            "joint_names": self._ik_joint_names, "joints": joints,
            "position_error_m": float(result.position_error.reshape(-1)[selected].item()),
            "orientation_error_rad": float(result.rotation_error.reshape(-1)[selected].item()),
            "min_joint_margin_rad": float(torch.minimum(solution - self._ik_bounds[0],
                                                        self._ik_bounds[1] - solution).min().item()),
        }
        return joints

    def command_pose(self, target, blocking=True):
        """Solve an endpoint on the local CUDA GPU, then send one joint move.

        Blocking and nonblocking calls both use local cuRobo IK. No motion RPC
        is retried: an exception leaves its outcome uncertain.
        """
        target = self._clip_cartesian_target(target)
        joints = self.joint_target_for_pose(target)
        return self.command_joints(joints, blocking=blocking)

    def command_joints(self, joints, blocking=True, *, rpc_timeout_s=None):
        """Send a taught seven-joint endpoint through DROID's joint API."""
        joints = np.asarray(joints, dtype=float)
        if joints.shape != (7,) or not np.isfinite(joints).all():
            raise ValueError("Expected seven finite joint angles in radians")
        rpc_options = {} if rpc_timeout_s is None else {"timeout": rpc_timeout_s}
        return self._client.update_joints(joints.tolist(), False, blocking, **rpc_options)

    def follow_trajectory(self, trajectories, *, timeout_s, cancel_event=None) -> RobotState:
        """Send 15 Hz targets to DROID's continuous controller and check final arrival."""
        positions = []
        for trajectory in trajectories:
            times = np.asarray(trajectory["time_s"], dtype=float)
            samples = np.asarray(trajectory["joint_positions_rad"], dtype=float)
            if (times.ndim != 1 or len(times) == 0 or samples.shape != (len(times), 7)
                    or not np.isfinite(samples).all()
                    or not np.allclose(times, np.arange(len(times)) * DROID_SETPOINT_PERIOD_S,
                                       rtol=0, atol=1e-8)):
                raise ValueError("DROID playback requires finite seven-joint targets at 15 Hz")
            if positions and not np.allclose(positions[-1][-1], samples[0], rtol=0, atol=1e-5):
                raise ValueError("Adjacent trajectories must meet at the same joints")
            if not positions or len(samples) > 1:
                positions.append(samples[1:] if positions else samples)
        if not positions:
            raise ValueError("DROID playback requires at least one trajectory")
        targets = np.concatenate(positions)
        duration = (len(targets) - 1) * DROID_SETPOINT_PERIOD_S
        if not np.isfinite(timeout_s) or timeout_s <= duration + 0.2:
            raise ValueError("Motion timeout must allow playback and final settling")
        if cancel_event is not None and cancel_event.is_set():
            raise TrajectoryCancelled("Cancellation requested before DROID playback")

        feedback = self.read_state(rpc_timeout_s=min(TRAJECTORY_RPC_TIMEOUT_S, timeout_s))
        if (np.max(np.abs(feedback.joints - targets[0])) > ENDPOINT_ERROR_RAD
                or np.max(np.abs(feedback.joint_velocities)) > SETTLE_VELOCITY_RAD_S):
            raise RuntimeError("Arm is not at rest at the start of the planned trajectory")
        if len(targets) == 1:
            return feedback

        deadline = time.monotonic() + timeout_s
        next_target_at = time.monotonic() + DROID_SETPOINT_PERIOD_S
        sent = False
        try:
            for index in range(1, len(targets)):
                if cancel_event is not None and cancel_event.is_set():
                    raise TrajectoryCancelled("Cancellation requested during DROID playback")
                if next_target_at >= deadline:
                    raise TimeoutError("DROID trajectory exceeded the motion timeout")
                if sent:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("DROID trajectory exceeded the motion timeout")
                    feedback = self.read_state(rpc_timeout_s=min(TRAJECTORY_RPC_TIMEOUT_S, remaining))
                    error = np.max(np.abs(feedback.joints - targets[index - 1]))
                    if error > TRACKING_ERROR_RAD:
                        raise RuntimeError(f"DROID trajectory tracking error reached {error:.4f} rad")
                delay = max(0.0, next_target_at - time.monotonic())
                if cancel_event is None:
                    time.sleep(delay)
                elif cancel_event.wait(delay):
                    raise TrajectoryCancelled("Cancellation requested during DROID playback")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("DROID trajectory exceeded the motion timeout")
                if cancel_event is not None and cancel_event.is_set():
                    raise TrajectoryCancelled("Cancellation requested during DROID playback")
                sent = True
                next_target_at = time.monotonic() + DROID_SETPOINT_PERIOD_S
                self.command_joints(targets[index], blocking=False,
                                    rpc_timeout_s=min(TRAJECTORY_RPC_TIMEOUT_S, remaining))

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("DROID trajectory exceeded the motion timeout")
            feedback = self.wait_until_stopped(timeout_s=remaining, check_command_status=False,
                                               cancel_event=cancel_event)
            error = np.max(np.abs(feedback.joints - targets[-1]))
            if error > ENDPOINT_ERROR_RAD:
                raise RuntimeError(f"DROID stopped {error:.4f} rad from the trajectory endpoint")
            return feedback
        except (Exception, KeyboardInterrupt):
            if sent:
                try:
                    feedback = self.read_state(rpc_timeout_s=TRAJECTORY_RPC_TIMEOUT_S)
                    self.command_joints(feedback.joints, blocking=False, rpc_timeout_s=TRAJECTORY_RPC_TIMEOUT_S)
                except Exception:
                    LOG.warning("Could not request a DROID arm hold after interrupted playback", exc_info=True)
            raise

    def open_gripper(self) -> None:
        """Command fully open, then allow 2.5 seconds for physical movement."""
        result = self._client.update_gripper(0.0, False, True)
        time.sleep(GRIPPER_SETTLE_S)
        return result

    def close_gripper(self) -> None:
        """Command fully closed, then allow 2.5 seconds for physical movement."""
        result = self._client.update_gripper(1.0, False, True)
        time.sleep(GRIPPER_SETTLE_S)
        return result

    def read_gripper_position(self) -> float:
        """Read normalized gripper feedback without arm-motion/state-age gates."""
        state, _ = self._client.get_robot_state()
        position = float(state["gripper_position"])
        if not np.isfinite(position):
            raise RuntimeError("DROID returned a nonfinite gripper position")
        return position

    def wait_until_stopped(self, *, timeout_s: float = 60.0,
                           velocity_threshold_rad_s: float = SETTLE_VELOCITY_RAD_S,
                           settle_s: float = 0.2,
                           check_command_status: bool = True, cancel_event=None) -> RobotState:
        """Wait for sustained low measured joint velocities, without endpoint gating.

        For standalone endpoint moves, optionally also check DROID's legacy
        command-status flag. Camera captures only need stationary feedback.
        """
        if (not np.isfinite([timeout_s, velocity_threshold_rad_s, settle_s]).all()
                or min(timeout_s, velocity_threshold_rad_s, settle_s) <= 0):
            raise ValueError("Motion wait parameters must be positive")
        deadline, quiet_since = time.monotonic() + timeout_s, None
        while (remaining := deadline - time.monotonic()) > 0:
            if cancel_event is not None and cancel_event.is_set():
                raise TrajectoryCancelled("Cancellation requested while waiting for DROID to stop")
            state = self.read_state(rpc_timeout_s=min(TRAJECTORY_RPC_TIMEOUT_S, remaining))
            if np.max(np.abs(state.joint_velocities)) <= velocity_threshold_rad_s:
                quiet_since = time.monotonic() if quiet_since is None else quiet_since
                if time.monotonic() - quiet_since >= settle_s:
                    if check_command_status and not state.command_successful:
                        raise RuntimeError("DROID reports the previous command was unsuccessful")
                    return state
            else:
                quiet_since = None
            time.sleep(0.05)
        raise TimeoutError(f"Robot did not stop moving within {timeout_s:g} seconds")
