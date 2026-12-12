import numpy as np

from tennisvision.domain import CourtCalibration, PersonDetection, Side, VideoMeta

# A simple homography: scale pixels to meters and flip y so that the top of the
# image is the far side of the court.
H = np.array([[0.01, 0.0, -5.0], [0.0, -0.02, 12.0], [0.0, 0.0, 1.0]])


def calibration() -> CourtCalibration:
    return CourtCalibration(
        image_to_court=H, keypoints_px=np.zeros((14, 2)), reprojection_error_px=0.0
    )


def test_to_court_and_back_round_trips():
    points = np.array([[100.0, 200.0], [640.0, 900.0]])
    back = calibration().to_image(calibration().to_court(points))
    np.testing.assert_allclose(back, points, atol=1e-9)


def test_unknown_points_stay_unknown():
    points = np.array([[np.nan, np.nan], [500.0, 600.0]])
    court = calibration().to_court(points)
    assert np.isnan(court[0]).all()
    np.testing.assert_allclose(court[1], [0.0, 0.0])


def test_side_of_uses_the_net_line():
    assert calibration().side_of(np.array([500.0, 100.0])) is Side.FAR
    assert calibration().side_of(np.array([500.0, 1000.0])) is Side.NEAR


def test_foot_is_bottom_centre_of_the_box():
    person = PersonDetection(
        box_px=np.array([10.0, 20.0, 30.0, 80.0]), confidence=0.9, track_id=1
    )
    np.testing.assert_allclose(person.foot_px, [20.0, 80.0])


def test_duration():
    assert (
        VideoMeta(fps=25.0, width=1280, height=720, frame_count=100).duration_s == 4.0
    )
