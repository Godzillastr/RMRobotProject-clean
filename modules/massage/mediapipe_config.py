"""Settings for a single fixed-mannequin demonstration and its preview."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MassageConfig:
    session: str
    window: tuple[int, int]
    photo_joint_deg: tuple[float, ...] | None
    repeats: int = 3
    slowdown: float = 2.0
    robot_host: str = "192.168.1.19"
    robot_port: int = 8080
    tool: str = "Arm_Tip"
    hand_port: str | None = None
    serial_port: str = "/dev/ttyUSB0"
    mp_python: Path = Path.home() / "anaconda3/envs/pose_detect/bin/python"
    reference: str = "20261214"
    use_demo_pressure: bool = True
    fixed_little_to_thumb: tuple[float, ...] = (.25, .5, .5, .5, 5.)
    hover_offset_shoulder_mm: tuple[float, float, float] = (60., -50., 160.)
    descend_speed_scale: float = .5
    thumb_lift_range: tuple[int, int] = (5, 10)
    wrist_yaw_range: tuple[int, int] = (-10, 10)
    use_neck_guard: bool = True
    cloud_inflation_mm: float = 6.
    finger_clearance_mm: float | None = None
    thumb_tol_mm: float = 30.
    thumb_moment_tol_mm: float = 20.
    descend_k: float = 20.
    descend_fd_shoulder_n: tuple[float, float, float] = (0., -3.737, 1.318)
    touch_fe_n: float = 3.
    descend_seek_s: float = 2.

    def approach(self):
        gap = self.cloud_inflation_mm if self.finger_clearance_mm is None else self.finger_clearance_mm
        return dict(
            hover_offset_shoulder_m=tuple(v / 1000 for v in self.hover_offset_shoulder_mm),
            hover_force_height_m=.05, hover_force_back_m=.05,
            hover_hold_s=1., prep_slowdown=3., descend_speed_scale=self.descend_speed_scale,
            thumb_lift_range=self.thumb_lift_range, wrist_yaw_range=self.wrist_yaw_range,
            finger_clearance_mm=gap, cloud_inflation_mm=self.cloud_inflation_mm,
        )

    def controller(self):
        from scripts.compliant_massage import CompliantConfig

        return CompliantConfig(
            serial_port=self.serial_port, sensor_baudrate=460800,
            stiffness_descend=(self.descend_k,) * 3 + (40., 40., 40.),
            desired_descend_force_shoulder_n=self.descend_fd_shoulder_n, descend_seek_s=self.descend_seek_s,
            stiffness_close=(100., 100., 100., 40., 40., 40.),
            stiffness_massage=(150., 150., 150., 40., 40., 40.),
            desired_hover_force_n=3.5, desired_back_force_n=1., desired_normal_force_n=0.,
            thumb_tolerance_m=self.thumb_tol_mm/1000., thumb_moment_tolerance_m=self.thumb_moment_tol_mm/1000.,
            touch_stop_force_n=self.touch_fe_n, touch_stop_hold_frames=6,
            back_stop_force_n=3., back_stop_hold_frames=6,
            back_soften_s=3., back_min_stiffness_n_m=50.,
            back_target_speed_m_s=.001, back_search_range_m=.20,
            translation_admittance_only=True, force_primitive_path=None, tactile_four_finger_adapt=False,
        )
