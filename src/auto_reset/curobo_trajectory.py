"""Plan and validate timed seven-joint reset paths on CUDA without hardware access.

The collision world uses fixed base-frame geometry. Tool and carried-object
envelopes move with the flange. The output contains ordered controller samples
for offline inspection; this module has no DROID transport.
"""

from copy import deepcopy
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from scene.transforms import pose_error, transform
from .hardware.droid import DROID_SETPOINT_PERIOD_S


JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
PAYLOAD_LINK = "attached_object"
TOOL_LINK = "droid_tool"
SAMPLE_PERIOD_S = 0.001
CARTESIAN_PATH_TOLERANCE = (0.005, 0.03)


class TrajectoryUnreachable(RuntimeError):
    """No validated trajectory could be produced for this segment."""


def make_robot_model(options, device_cfg, *, tool_spheres=None):
    """Use DROID's flange and joint bounds with the cuRobo Panda arm model."""
    import torch
    from curobo.config_io import load_yaml
    from curobo.content import get_robot_configs_path
    from curobo._src.types.robot import RobotCfg

    lower = np.asarray(options["joint_lower_rad"], dtype=float)
    upper = np.asarray(options["joint_upper_rad"], dtype=float)
    margin = float(options["joint_margin_rad"])
    if (lower.shape != (7,) or upper.shape != (7,) or
            not np.isfinite([lower, upper]).all() or not np.isfinite(margin) or margin < 0):
        raise ValueError("cuRobo needs seven finite lower/upper joint bounds and a nonnegative margin")
    if np.any(lower + margin >= upper - margin):
        raise ValueError("Joint margin leaves an empty joint range")
    if options["tool_frame"] != "panda_link8":
        raise ValueError("DROID reports the panda_link8 flange; cuRobo must use the same frame")
    robot_data = deepcopy(load_yaml(str(get_robot_configs_path() / options["robot_config"])))["robot_cfg"]
    kin = robot_data["kinematics"]
    flange = options["tool_frame"]
    kin["tool_frames"] = [flange]
    arm_links = [f"panda_link{i}" for i in range(8)]
    links = arm_links.copy()
    kin["extra_links"] = {}
    kin["extra_collision_spheres"] = {}
    if tool_spheres is not None:
        links.extend((TOOL_LINK, PAYLOAD_LINK))
        for name in (TOOL_LINK, PAYLOAD_LINK):
            kin["extra_links"][name] = {
                "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
                "joint_name": f"{name}_joint", "joint_type": "FIXED",
                "link_name": name, "parent_link_name": flange,
            }
        kin["extra_collision_spheres"][PAYLOAD_LINK] = 96
        kin["collision_spheres"][TOOL_LINK] = [
            {"center": center, "radius": radius} for *center, radius in tool_spheres
        ]
        kin["self_collision_buffer"].update({TOOL_LINK: 0.0, PAYLOAD_LINK: 0.0})
        # The mounted tool overlaps its neighboring wrist geometry by design.
        for name in ("panda_link5", "panda_link6", "panda_link7"):
            kin["self_collision_ignore"].setdefault(name, []).append(TOOL_LINK)
        kin["self_collision_ignore"]["panda_link7"].append(PAYLOAD_LINK)
        kin["self_collision_ignore"][TOOL_LINK] = [PAYLOAD_LINK]
    kin["collision_link_names"] = links
    kin["mesh_link_names"] = arm_links
    kin["lock_joints"] = {}
    kin["grasp_contact_link_names"] = []
    for key in ("collision_spheres", "self_collision_buffer"):
        kin[key] = {name: value for name, value in kin[key].items() if name in links}
    kin["self_collision_ignore"] = {
        name: [other for other in others if other in links]
        for name, others in kin["self_collision_ignore"].items() if name in links
    }
    cspace = kin["cspace"]
    indices = [cspace["joint_names"].index(name) for name in JOINT_NAMES]
    for key in ("default_joint_position", "null_space_weight", "cspace_distance_weight"):
        cspace[key] = [cspace[key][index] for index in indices]
    cspace["joint_names"] = list(JOINT_NAMES)
    if tool_spheres is not None:
        cspace["max_acceleration"] = 0.5
    model = RobotCfg.create(robot_data, device_cfg=device_cfg)
    bounds = model.kinematics.get_joint_limits()
    if tuple(bounds.joint_names) != JOINT_NAMES:
        raise RuntimeError(f"Unexpected cuRobo joint order: {bounds.joint_names}")
    configured = torch.tensor(np.stack((lower + margin, upper - margin)),
                              device=device_cfg.device, dtype=device_cfg.dtype)
    bounds.position[0].copy_(torch.maximum(bounds.position[0], configured[0]))
    bounds.position[1].copy_(torch.minimum(bounds.position[1], configured[1]))
    if torch.any(bounds.position[0] >= bounds.position[1]).item():
        raise ValueError("Configured joint bounds do not overlap the robot model")
    return model


def pose_components(pose):
    """Convert a rigid transform to cuRobo XYZ and WXYZ."""
    pose = transform(pose)
    return pose[:3, 3].tolist(), Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True).tolist()


def make_collision_scene(station, buffer):
    """Build the table, fixed buffer floor, and measured auxiliary housing obstacles."""
    from curobo.scene import Cuboid, Scene, Sphere

    options = station.data["trajectory_collision"]
    planar = station.data["planar_scene"]
    table_z = float(planar["table_z_m"])
    table_xy = np.asarray(options["table_xy_bounds_m"], dtype=float)
    if table_xy.shape != (2, 2) or not np.isfinite(table_xy).all() or np.any(table_xy[1] <= table_xy[0]):
        raise ValueError("trajectory_collision.table_xy_bounds_m needs increasing XY corners")
    table_thickness = 0.04
    support_contact_m = 0.001
    table = Cuboid(
        name="table", pose=[*table_xy.mean(axis=0), table_z - support_contact_m - table_thickness / 2, 1, 0, 0, 0],
        dims=[*(table_xy[1] - table_xy[0]), table_thickness],
    )
    top = float(planar["buffer_surface_height_m"])
    bottom = float(planar["buffer_bottom_height_m"])
    if bottom >= top:
        raise ValueError("Buffer floor underside must be below its support surface")
    # Allow for uncertainty at the intended buffer support contact.
    top -= support_contact_m
    if top <= bottom:
        raise ValueError("Buffer floor is too thin for the support contact allowance")
    cell = buffer.cell_size_mm / 1000
    size = np.array([buffer.columns, buffer.rows]) * cell
    floor_pose = np.eye(4)
    floor_pose[:3, 3] = [*(size / 2 - np.asarray(buffer.origin) * cell),
                         (top + bottom) / 2 - planar.get("buffer_marker_height_m", top + support_contact_m)]
    xyz, wxyz = pose_components(buffer.pose @ floor_pose)
    floor = Cuboid(name="buffer-floor", pose=xyz + wxyz, dims=[*size, top - bottom])
    centers = station.data["ik"].get("auxiliary_camera_centers_m")
    if not isinstance(centers, dict) or not centers:
        raise ValueError("Supply the saved auxiliary camera calibration or configure the measured centers")
    meshes = []
    for name, xyz in centers.items():
        center = np.asarray(xyz, dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all() or not np.any(center):
            raise ValueError(f"Auxiliary camera {name} needs a measured, nonzero base-frame XYZ in metres")
        meshes.append(Sphere(name=f"aux-camera-{name}", radius=0.100,
                             pose=[*center, 1, 0, 0, 0]).get_mesh())
    return Scene(cuboid=[table, floor], mesh=meshes)


def make_tool_spheres(station):
    """Approximate the open gripper and the mounted wrist-camera housing with spheres."""
    options = station.data["trajectory_collision"]
    gripper = np.asarray(options["gripper_spheres_flange_m"], dtype=float)
    if (gripper.ndim != 2 or gripper.shape[1] != 4 or len(gripper) == 0
            or not np.isfinite(gripper).all() or np.any(gripper[:, 3] <= 0)):
        raise ValueError("Gripper collision geometry needs finite flange-relative XYZ and positive radii")
    camera = options["wrist_camera_box_left_eye_m"]
    center = np.asarray(camera["center"], dtype=float)
    dimensions = np.asarray(camera["dimensions"], dtype=float)
    if (center.shape != (3,) or dimensions.shape != (3,) or not np.isfinite([center, dimensions]).all()
            or np.any(dimensions <= 0)):
        raise ValueError("Wrist-camera collision geometry needs a center and positive dimensions")
    mount = station.read_pose(station.camera["tool_left_camera_pose"])
    count = math.ceil(dimensions[0] / min(dimensions[1:]))
    width = dimensions[0] / count
    radius = float(np.linalg.norm([width, *dimensions[1:]]) / 2)
    camera_spheres = []
    for index in range(count):
        local = center + [(index + 0.5) * width - dimensions[0] / 2, 0, 0]
        camera_spheres.append([*(mount[:3, :3] @ local + mount[:3, 3]), radius])
    return gripper.tolist() + camera_spheres


class CuroboTrajectoryPlanner:
    """One CUDA motion planner and collision checker for a fixed station scene."""

    def __init__(self, station, buffer):
        import torch
        from curobo._src.collision.collision_robot_scene import RobotSceneCollision
        from curobo._src.collision.collision_robot_scene_cfg import RobotSceneCollisionCfg
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.types import DeviceCfg

        self.station = station
        self.options = station.data["ik"]
        if "trajectory_collision" not in station.data:
            raise ValueError("Configure trajectory_collision for this station; see configs/station.example.json")
        device = torch.device(self.options["device"])
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Trajectory planning requires an available NVIDIA CUDA GPU")
        self.device = DeviceCfg(device=device, dtype=torch.float32)
        self.model = make_robot_model(self.options, self.device, tool_spheres=make_tool_spheres(station))
        self.bounds = self.model.kinematics.get_joint_limits()
        scene = make_collision_scene(station, buffer)
        config = MotionPlannerCfg.create(
            robot=self.model, scene_model=scene, device_cfg=self.device, self_collision_check=True,
            num_ik_seeds=self.options["num_seeds"], position_tolerance=self.options["position_tolerance_m"],
            orientation_tolerance=self.options["orientation_tolerance_rad"], interpolation_dt=SAMPLE_PERIOD_S,
            use_cuda_graph=False,
        )
        self.planner = MotionPlanner(config)
        self.checker = RobotSceneCollision(RobotSceneCollisionCfg.load_from_config(
            robot_config=self.model, device_cfg=self.device,
            scene_collision_checker=self.planner.scene_collision_checker,
        ))

    def joint_state(self, joints):
        """Validate the station joint order and create one stopped start state."""
        from curobo.types import JointState

        joints = np.asarray(joints, dtype=float)
        if joints.shape != (7,) or not np.isfinite(joints).all():
            raise ValueError("A trajectory start or joint goal needs seven finite joint angles")
        return JointState.from_position(self.device.to_device(joints[None, :]), joint_names=list(JOINT_NAMES))

    def tool_pose(self, joints):
        """Calculate the base-frame flange pose from the same model used for planning."""
        fk = self.planner.compute_kinematics(self.joint_state(joints))
        pose = fk.tool_poses.get_link_pose(self.options["tool_frame"])
        result = np.eye(4)
        result[:3, 3] = pose.position.reshape(-1, 3)[0].cpu().numpy()
        quaternion = pose.quaternion.reshape(-1, 4)[0].cpu().numpy()
        result[:3, :3] = Rotation.from_quat(quaternion, scalar_first=True).as_matrix()
        return result

    def set_payload(self, obj=None, grasp=None, joints=None):
        """Change the modeled payload at a grasp or release boundary."""
        attachment = self.planner.attachment_manager
        if obj is None:
            attachment.detach(PAYLOAD_LINK)
        else:
            if obj.dimensions_m is not None:
                dimensions = np.asarray(obj.dimensions_m, dtype=float)
                # The physical box support face is exact; use tightly spaced
                # inscribed spheres to approximate the carried volume.
                radius = float(min(dimensions) / 4)
                center = np.array([0, 0, obj.support_z_m + dimensions[2] / 2])
                offsets = [np.linspace(-span / 2 + radius, span / 2 - radius, 3) for span in dimensions]
                spheres = [[*(center + [x, y, z]), radius] for x in offsets[0] for y in offsets[1] for z in offsets[2]]
            else:
                definition = next(item for item in self.station.data["objects"] if item["object_id"] == obj.object_id)
                envelope = definition.get("collision_envelope")
                if envelope is None:
                    raise ValueError(f"{obj.object_id} needs a collision envelope for a carried trajectory")
                center = np.asarray(envelope["center_xy_m"], dtype=float)
                rim, height = float(envelope["radius_m"]), float(envelope["height_m"])
                if (center.shape != (2,) or not np.isfinite(center).all()
                        or not np.isfinite([rim, height]).all() or min(rim, height) <= 0):
                    raise ValueError(f"{obj.object_id} needs a finite usable payload envelope")
                # The bowl tapers toward its base. Use three overlapping rings
                # and interior spheres, while retaining the measured outer rim.
                radius = height / 4
                spheres = []
                for layer, ring in enumerate((0.55 * rim, 0.8 * rim, rim)):
                    z = obj.support_z_m + radius + layer * (height - 2 * radius) / 2
                    count = max(4, math.ceil(2 * math.pi * max(0, ring - radius) / radius))
                    for angle in np.linspace(0, 2 * math.pi, count, endpoint=False):
                        point = center + max(0, ring - radius) * np.array([math.cos(angle), math.sin(angle)])
                        spheres.append([*point, z, radius])
                    spheres.append([*center, z, radius])
            spheres = np.asarray(spheres)
            flange_object = np.linalg.inv(transform(grasp))
            spheres[:, :3] = spheres[:, :3] @ flange_object[:3, :3].T + flange_object[:3, 3]
            attachment.update(self.device.to_device(spheres), self.joint_state(joints), link_name=PAYLOAD_LINK)
        if self.planner.graph_planner is not None:
            self.planner.graph_planner.reset_buffer()

    def plan_segment(self, start, *, goal_pose=None, goal_joints=None, linear=False):
        """Solve an entire segment and export the samples with their timing."""
        import torch
        from curobo.types import GoalToolPose, Pose

        if (goal_pose is None) == (goal_joints is None):
            raise ValueError("Supply exactly one trajectory goal")
        state = self.joint_state(start)
        self.validate_samples(state.position)
        if goal_joints is not None:
            goal_state = self.joint_state(goal_joints)
            if np.allclose(start, goal_joints, rtol=0, atol=1e-6):
                return {"time_s": [0.0], "joint_positions_rad": [np.asarray(start).tolist()],
                        "joint_velocities_rad_s": [[0.0] * len(JOINT_NAMES)]}
            self.validate_samples(goal_state.position)
            result = self.planner.plan_cspace(goal_state, state)
        else:
            xyz, wxyz = pose_components(goal_pose)
            start_pose = self.tool_pose(start)
            distance, angle = pose_error(start_pose, transform(goal_pose))
            if distance < 1e-6 and angle < 1e-6:
                return {"time_s": [0.0], "joint_positions_rad": [np.asarray(start).tolist()],
                        "joint_velocities_rad_s": [[0.0] * len(JOINT_NAMES)]}
            pose = Pose(position=self.device.to_device([xyz]), quaternion=self.device.to_device([wxyz]))
            goal = GoalToolPose.from_poses({self.options["tool_frame"]: pose}, num_goalset=1)
            result = None
            if linear:
                result = self.planner.plan_pose_waypoints(
                    goal, state, path_tolerance=CARTESIAN_PATH_TOLERANCE,
                    final_tolerance=(self.options["position_tolerance_m"], self.options["orientation_tolerance_rad"]),
                    max_attempts=6,
                )
            if result is None or not result.success.any().item():
                # The free-space optimizer can find a different seed. Its
                # result must still pass the same approach corridor below.
                result = self.planner.plan_pose(goal, state, outer_iterations=2)
        if result is None or result.success.numel() != 1 or not result.success.item():
            path = "straight Cartesian" if linear else "free-space"
            raise TrajectoryUnreachable(f"cuRobo found no feasible {path} trajectory for the modeled scene")
        samples = result.get_interpolated_plan()
        if not samples.position.is_cuda or tuple(samples.joint_names) != JOINT_NAMES:
            raise RuntimeError("Unexpected device or joint order in cuRobo trajectory")
        positions = samples.position.reshape(-1, 7)
        if len(positions) < 2:
            raise TrajectoryUnreachable("cuRobo returned too few trajectory samples")
        duration = float(result.motion_time().item())
        times = np.arange(len(positions), dtype=float) * SAMPLE_PERIOD_S
        times[-1] = duration
        if (not np.isfinite(times).all() or (np.diff(times) <= 0).any()
                or times[-1] - times[-2] > SAMPLE_PERIOD_S + 1e-5):
            raise TrajectoryUnreachable("cuRobo returned inconsistent trajectory timing")
        for field in ("velocity", "acceleration"):
            values = getattr(samples, field)
            bounds = getattr(self.bounds, field)
            if (values is None or not values.isfinite().all() or
                    (values < bounds[0] - 1e-3).any() or (values > bounds[1] + 1e-3).any()):
                raise TrajectoryUnreachable(f"Timed trajectory exceeds joint {field} limits")

        self.validate_samples(positions)
        if not torch.allclose(positions[0], state.position[0], atol=1e-5, rtol=0):
            raise TrajectoryUnreachable("Timed trajectory does not start at the supplied joints")
        if goal_joints is not None and not torch.allclose(positions[-1], goal_state.position[0], atol=1e-4, rtol=0):
            raise TrajectoryUnreachable("Timed trajectory misses the joint goal")

        # Round the duration up to a DROID tick and preserve both endpoints.
        intervals = math.ceil(duration / DROID_SETPOINT_PERIOD_S)
        replay_times = np.arange(intervals + 1) * DROID_SETPOINT_PERIOD_S
        reference_times = np.linspace(0.0, duration, intervals + 1)
        targets = np.column_stack([np.interp(reference_times, times, joint) for joint in positions.cpu().numpy().T])
        target_positions = self.device.to_device(targets)
        # DROID can move directly between setpoints. Check those joint-space
        # chords at the original planning resolution for the same scene.
        substeps = math.ceil(DROID_SETPOINT_PERIOD_S / SAMPLE_PERIOD_S)
        fractions = self.device.to_device(np.arange(substeps) / substeps).reshape(1, -1, 1)
        sweep = target_positions[:-1, None, :] + target_positions.diff(dim=0)[:, None, :] * fractions
        sweep = torch.cat((sweep.reshape(-1, len(JOINT_NAMES)), target_positions[-1:]))
        fk = self.validate_samples(sweep)
        if goal_pose is not None:
            distance, angle = pose_error(self.tool_pose(positions[-1].cpu().numpy()), transform(goal_pose))
            if (distance > self.options["position_tolerance_m"] or angle > self.options["orientation_tolerance_rad"]):
                raise TrajectoryUnreachable("Timed trajectory misses the flange goal")
            if linear:
                # Check the swept flange of the actual DROID targets against the approach corridor.
                tool = fk.tool_poses.get_link_pose(self.options["tool_frame"])
                xyz = tool.position.reshape(-1, 3).cpu().numpy()
                orientation = Rotation.from_quat(tool.quaternion.reshape(-1, 4).cpu().numpy(), scalar_first=True)
                start_xyz = start_pose[:3, 3]
                goal_pose = transform(goal_pose)
                direction = goal_pose[:3, 3] - start_xyz
                length_sq = direction @ direction
                if length_sq > 1e-12:
                    fraction = np.clip((xyz - start_xyz) @ direction / length_sq, 0, 1)
                else:
                    progress = np.linspace(0, 1, len(sweep))
                    fraction = np.r_[progress, (progress[:-1] + progress[1:]) / 2]
                deviation = np.linalg.norm(xyz - start_xyz - fraction[:, None] * direction, axis=1)
                intended = Slerp([0, 1], Rotation.from_matrix([start_pose[:3, :3], goal_pose[:3, :3]]))(fraction)
                rotation_error = (intended.inv() * orientation).magnitude()
                if (max(deviation) > CARTESIAN_PATH_TOLERANCE[0]
                        or max(rotation_error) > CARTESIAN_PATH_TOLERANCE[1]):
                    raise TrajectoryUnreachable("Timed trajectory leaves the straight Cartesian approach corridor")
        velocities = np.column_stack([
            np.interp(reference_times, times, joint) for joint in samples.velocity.reshape(-1, 7).cpu().numpy().T
        ]) * (duration / replay_times[-1])
        return {"time_s": replay_times.tolist(), "joint_positions_rad": targets.tolist(),
                "joint_velocities_rad_s": velocities.tolist()}

    def validate_samples(self, positions):
        """Check joint bounds and collision constraints at samples and their midpoints."""
        import torch

        if (not positions.isfinite().all() or (positions < self.bounds.position[0]).any()
                or (positions > self.bounds.position[1]).any()):
            raise TrajectoryUnreachable("Trajectory violates the configured joint bounds")
        midpoints = (positions[:-1] + positions[1:]) / 2
        all_positions = torch.cat((positions, midpoints), dim=0).unsqueeze(0)
        state = self.checker.get_kinematics(all_positions)
        world = self.checker.get_collision_constraint(state)
        self_collision = self.checker.get_self_collision(state.robot_spheres)
        if not world.isfinite().all() or not self_collision.isfinite().all() or (
                (world > 1e-6).any() or (self_collision > 1e-6).any()):
            if (world > 1e-6).any():
                raise TrajectoryUnreachable("Trajectory intersects modeled station geometry")
            raise TrajectoryUnreachable("Trajectory has a self-collision in the robot model")
        return state
