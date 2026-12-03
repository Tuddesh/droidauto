"""Simulate the complete Polymetis upload and episode lifecycle without hardware."""

from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
import io
from threading import Event
import time
import unittest

import numpy as np

from auto_reset.hardware.polymetis import CONTROLLER_HZ, PolymetisArm, SERVICE, TrajectoryCancelled


@unittest.skipUnless(find_spec("torch") and find_spec("grpc"), "requires the control PC's PyTorch and gRPC")
class PolymetisTests(unittest.TestCase):
    def setUp(self):
        import grpc
        import torch
        from auto_reset.hardware import _polymetis_pb2 as messages

        self.messages = messages
        self.torch = torch
        self.position = np.zeros(7)
        self.archive = []
        self.start = 10
        self.end = 40
        self.cancel_calls = 0
        self.cancel_event = Event()
        self.tracking_error = 0.0
        self.final_error = 0.0
        self.post_completion_error = 0.0
        self.cancel_on_upload = False
        self.server = grpc.server(ThreadPoolExecutor(max_workers=2))
        methods = {
            "GetRobotClientMetadata": (self.metadata, messages.Empty, messages.RobotClientMetadata),
            "GetRobotState": (self.feedback, messages.Empty, messages.RobotState),
            "GetEpisodeInterval": (self.episode, messages.Empty, messages.LogInterval),
            "TerminateController": (self.terminate, messages.Empty, messages.LogInterval),
        }
        handlers = {
            name: grpc.unary_unary_rpc_method_handler(
                fn, request_deserializer=request.FromString, response_serializer=response.SerializeToString,
            ) for name, (fn, request, response) in methods.items()
        }
        handlers["SetController"] = grpc.stream_unary_rpc_method_handler(
            self.upload, request_deserializer=messages.ControllerChunk.FromString,
            response_serializer=messages.LogInterval.SerializeToString,
        )
        self.server.add_generic_rpc_handlers((
            grpc.method_handlers_generic_handler(SERVICE.strip("/"), handlers),
        ))
        port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()
        self.addCleanup(self.server.stop, 0)
        self.arm = PolymetisArm("tcp://127.0.0.1:4242", channel=grpc.insecure_channel(f"127.0.0.1:{port}"))
        self.addCleanup(self.arm.close)
        sample_times = np.arange(25) / CONTROLLER_HZ
        u = sample_times / sample_times[-1]
        q = 0.0001 * (10 * u**3 - 15 * u**4 + 6 * u**5)
        dq = 0.0001 * (30 * u**2 - 60 * u**3 + 30 * u**4) / sample_times[-1]
        self.trajectory = {"time_s": sample_times.tolist(), "joint_positions_rad": np.tile(q[:, None], (1, 7)),
                           "joint_velocities_rad_s": np.tile(dq[:, None], (1, 7))}
        self.trajectories = [self.trajectory]

    def metadata(self, request, context):
        return self.messages.RobotClientMetadata(hz=CONTROLLER_HZ, dof=7, ee_link_name="panda_link8",
                                                 default_Kq=[40] * 7, default_Kqd=[4] * 7)

    def feedback(self, request, context):
        position = self.position
        if self.archive and self.end >= 0:
            position = position + self.post_completion_error
        state = self.messages.RobotState(joint_positions=position, joint_velocities=np.zeros(7))
        state.timestamp.FromNanoseconds(time.time_ns())
        return state

    def episode(self, request, context):
        return self.messages.LogInterval(start=self.start, end=self.end)

    def terminate(self, request, context):
        self.cancel_calls += 1
        self.end = self.start + 8
        return self.episode(request, context)

    def upload(self, chunks, context):
        self.archive.append(b"".join(chunk.torchscript_binary_chunk for chunk in chunks))
        self.start = self.end + 1
        self.end = -1
        if self.cancel_event.is_set():
            raise AssertionError("Client should never upload an already cancelled trajectory")
        if self.cancel_on_upload:
            self.cancel_event.set()
            return self.episode(None, context)
        # The NUC warms up a copy of the archived module before installing it.
        warmup = self.torch.jit.load(io.BytesIO(self.archive[-1]))
        initial = self.torch.tensor(self.position, dtype=self.torch.float32)
        for _ in range(3):
            warmup({"joint_positions": initial, "joint_velocities": self.torch.zeros_like(initial)})
        policy = self.torch.jit.load(io.BytesIO(self.archive[-1]))
        planned, velocities = (np.concatenate([np.asarray(segment[key])[int(i > 0):]
                                              for i, segment in enumerate(self.trajectories)])
                               for key in ("joint_positions_rad", "joint_velocities_rad_s"))
        for tick in range(len(planned) + 2 * CONTROLLER_HZ):
            index = min(tick, len(planned) - 1)
            q, dq = planned[index], velocities[index]
            if tick == 6:
                q = q + self.tracking_error
            if index == len(planned) - 1:
                q = q + self.final_error
            state = {"joint_positions": self.torch.tensor(q, dtype=self.torch.float32),
                     "joint_velocities": self.torch.tensor(dq, dtype=self.torch.float32)}
            policy(state)
            self.position = q
            if policy.is_terminated():
                self.end = self.start + tick
                break
        return self.episode(None, context)

    def test_one_upload_transfers_all_samples(self):
        self.arm.follow_trajectory(self.trajectories, timeout_s=2.0)
        self.assertEqual(len(self.archive), 1)
        self.assertEqual(self.cancel_calls, 0)
        np.testing.assert_array_equal(self.position, self.trajectory["joint_positions_rad"][-1])

    def test_adjacent_moves_are_joined_into_one_policy(self):
        second = dict(self.trajectory, joint_positions_rad=self.trajectory["joint_positions_rad"] +
                      self.trajectory["joint_positions_rad"][-1])
        self.trajectories.append(second)
        self.arm.follow_trajectory(self.trajectories, timeout_s=2.0)
        self.assertEqual(len(self.archive), 1)
        np.testing.assert_array_equal(self.position, second["joint_positions_rad"][-1])

    def test_embedded_tracking_failure_stops_the_episode(self):
        self.tracking_error = 0.11
        with self.assertRaisesRegex(RuntimeError, "ended the policy before"):
            self.arm.follow_trajectory(self.trajectories, timeout_s=2.0)
        self.assertEqual(self.end, 47)

    def test_motion_continues_with_error_inside_the_relaxed_limit(self):
        self.tracking_error = 0.075
        self.arm.follow_trajectory(self.trajectories, timeout_s=2.0)
        np.testing.assert_array_equal(self.position, self.trajectory["joint_positions_rad"][-1])

    def test_arrival_accepts_a_settled_008_rad_offset(self):
        self.final_error = 0.08
        self.arm.follow_trajectory(self.trajectories, timeout_s=3.0)
        np.testing.assert_allclose(self.position, self.trajectory["joint_positions_rad"][-1] + 0.08)

    def test_arrival_rejects_a_measured_011_rad_offset(self):
        self.post_completion_error = 0.11
        with self.assertRaisesRegex(RuntimeError, r"ended before the arm settled.*0\.1100 rad"):
            self.arm.follow_trajectory(self.trajectories, timeout_s=3.0)

    def test_cancellation_terminates_only_the_uploaded_episode(self):
        self.cancel_on_upload = True
        with self.assertRaises(TrajectoryCancelled):
            self.arm.follow_trajectory(self.trajectories, timeout_s=2.0, cancel_event=self.cancel_event)
        self.assertEqual(self.cancel_calls, 1)
        self.arm.cancel(99)
        self.assertEqual(self.cancel_calls, 1)

    def test_active_external_policy_prevents_upload(self):
        self.end = -1
        with self.assertRaisesRegex(RuntimeError, "already has an active"):
            self.arm.follow_trajectory(self.trajectories, timeout_s=2.0)
        self.assertEqual(self.archive, [])
        self.assertEqual(self.cancel_calls, 0)
