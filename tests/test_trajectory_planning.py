"""Hardware-free regression tests for timed reset actions and CLI isolation."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from auto_reset.__main__ import main
from auto_reset.curobo_trajectory import TrajectoryUnreachable
from auto_reset.hardware.droid import DroidRobot
from auto_reset.io import StationConfig
from auto_reset.manager import ResetManager
from auto_reset.planner import ResetPlanner


class TimedResetTests(unittest.TestCase):
    def test_scan_settling_uses_joint_motion_when_torque_status_is_false(self):
        clock = [0.0]
        robot = DroidRobot(client=Mock())
        robot.read_state = Mock(return_value=SimpleNamespace(
            joints=np.zeros(7), joint_velocities=np.zeros(7), command_successful=False,
        ))

        def wait(seconds):
            clock[0] += seconds

        with (patch("auto_reset.hardware.droid.time.monotonic", lambda: clock[0]),
              patch("auto_reset.hardware.droid.time.sleep", wait)):
            self.assertIs(robot.wait_until_stopped(check_command_status=False), robot.read_state.return_value)
            with self.assertRaisesRegex(RuntimeError, "previous command was unsuccessful"):
                robot.wait_until_stopped()

    def test_live_reset_uses_timed_home_scan_and_transfer(self):
        station = StationConfig(Path(__file__).resolve().parents[1] / "configs/station.example.json")
        robot = Mock()
        joints = np.asarray(station.data["reset"]["home_joints_rad"])
        robot.read_state.return_value = SimpleNamespace(joints=joints, tool_pose=np.eye(4))
        buffer = station.make_buffer()
        buffer.update_pose(np.eye(4), "base", 0.0)
        manager = ResetManager(buffer=buffer, robot=robot, planner=station.make_planner(),
                               station_config=station, objects=station.make_objects(), camera=SimpleNamespace())
        target = station.make_target({"cube-7": {"cell": [5, 0]}}, buffer, manager.objects)
        cube = manager.objects["cube-7"]
        trajectory = {"time_s": [0.0], "joint_positions_rad": [joints.tolist()]}
        closeup = [{"type": "move", "name": "scan", "trajectory": trajectory},
                   {"type": "rescan_object", "name": "rescan_object", "object_id": "cube-7"}]
        transfer = [{"type": "move", "name": "approach", "trajectory": trajectory},
                    {"type": "move", "name": "pick", "trajectory": trajectory},
                    {"type": "close_gripper", "name": "close_gripper"}]
        position = np.eye(4)
        position[:3, 3] = [0.5, 0, -0.02]

        def observe(*args, **kwargs):
            if kwargs.get("detect_objects"):
                observed = buffer.pose @ target.pose_for("cube-7") if robot.close_gripper.called else position
                cube.update_pose(observed, "base", 1.0)
                manager._state["last_observation"] = {}
            return {"cube-7": {"pose": cube.pose.tolist()}}

        with (patch("auto_reset.manager.CuroboTrajectoryPlanner") as backend,
              patch("auto_reset.manager.PolymetisArm") as arm,
              patch.object(manager, "observe", side_effect=observe),
              patch.object(manager, "plan", side_effect=[closeup, transfer]) as plan,
              redirect_stdout(io.StringIO())):
            backend.return_value.plan_segment.return_value = trajectory
            manager.reset(target)
        self.assertTrue(manager.state["success"])
        self.assertEqual([call.args[0] for call in arm.return_value.follow_trajectory.call_args_list],
                         [[trajectory], [trajectory], [trajectory, trajectory]])
        arm.return_value.close.assert_called_once()
        self.assertEqual([call.kwargs["rescan_objects"] for call in plan.call_args_list], [True, False])
        robot.command_joints.assert_not_called()

    def test_missing_trajectory_prevents_gripper_and_endpoint_fallback(self):
        robot = Mock()
        manager = ResetManager(buffer=Mock(), robot=robot, planner=ResetPlanner(transit_height_m=0.4))
        actions = [{"type": "close_gripper", "name": "close_gripper"},
                   {"type": "move", "name": "legacy", "joints": [0.0] * 7}]
        with self.assertRaisesRegex(RuntimeError, "timed cuRobo trajectory"):
            manager._execute(actions, arm=Mock())
        robot.close_gripper.assert_not_called()
        robot.command_joints.assert_not_called()

    def test_planner_chains_joint_samples_and_switches_payload(self):
        planner = ResetPlanner(transit_height_m=0.4)
        obj = SimpleNamespace(pose=np.eye(4))
        start, pre_pick, picked, pre_place, placed, home = [
            [value] * 7 for value in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)
        ]
        backend = Mock()
        backend.tool_pose.return_value = np.eye(4)
        backend.plan_segment.side_effect = [
            {"time_s": [0.0, 1.0], "joint_positions_rad": [a, b]}
            for a, b in ((start, pre_pick), (pre_pick, picked), (picked, pre_place),
                         (pre_place, placed), (placed, home))
        ]
        actions = [
            {"type": "move", "name": "pick", "pose": np.eye(4).tolist()},
            {"type": "close_gripper", "name": "close_gripper"},
            {"type": "move", "name": "place", "pose": np.eye(4).tolist()},
            {"type": "open_gripper", "name": "open_gripper"},
            {"type": "move", "name": "return_to_observation"},
        ]
        end = planner.plan_trajectories(actions, backend, start_joints=start, home_joints=home, scene_object=obj)
        self.assertEqual(end, home)
        self.assertEqual([call.args[0] for call in backend.plan_segment.call_args_list],
                         [start, pre_pick, picked, pre_place, placed])
        self.assertTrue(backend.plan_segment.call_args_list[1].kwargs["linear"])
        self.assertEqual(backend.plan_segment.call_args_list[-1].kwargs, {"goal_joints": home})
        self.assertIs(backend.set_payload.call_args_list[0].args[0], obj)
        self.assertEqual(backend.set_payload.call_args_list[0].args[-1], picked)
        self.assertEqual(backend.set_payload.call_args_list[1].args, ())

    def test_failed_segment_unsets_payload(self):
        planner = ResetPlanner(transit_height_m=0.4)
        backend = Mock()
        backend.tool_pose.return_value = np.eye(4)
        backend.plan_segment.side_effect = TrajectoryUnreachable("collision")
        actions = [
            {"type": "close_gripper", "name": "close_gripper"},
            {"type": "move", "name": "lift", "pose": np.eye(4).tolist()},
        ]
        with self.assertRaisesRegex(TrajectoryUnreachable, "lift: collision"):
            planner.plan_trajectories(actions, backend, start_joints=[0.0] * 7, home_joints=[0.0] * 7,
                                      scene_object=SimpleNamespace(pose=np.eye(4)))
        backend.set_payload.assert_called_with()

    def test_offline_request_never_opens_hardware(self):
        sample = Path(__file__).resolve().parents[1] / "configs/station.example.json"
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            config = directory / "station.json"
            data = json.loads(sample.read_text())
            data["log_directory"] = str(directory / "logs")
            data["calibration_file"] = "unused.json"
            config.write_text(json.dumps(data))
            request = directory / "request.json"
            request.write_text(json.dumps({
                "operation": "plan",
                "start_joints_rad": data["reset"]["home_joints_rad"],
                "buffer_pose": [0, 0, 0.02, 0, 0, 0],
                "observations": {"cube-7": [0.45, 0, -0.0235, 0, 0, 0]},
                "targets": {"cube-7": {"cell": [5, 0]}},
            }))
            flags = ["auto_reset", "--offline", "--config", str(config), "--request", str(request)]
            with (patch("sys.argv", flags), patch("auto_reset.__main__.DroidRobot") as robot,
                  patch("auto_reset.__main__.ZedWristCamera") as camera,
                  patch("auto_reset.manager.ResetManager.plan", return_value=[]) as plan,
                  redirect_stdout(io.StringIO())):
                self.assertEqual(main(), 0)
            robot.assert_not_called()
            camera.assert_not_called()
            self.assertEqual(plan.call_args.kwargs["trajectory_start"], data["reset"]["home_joints_rad"])
