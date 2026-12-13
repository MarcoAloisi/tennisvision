import cv2
import numpy as np
import pytest

from tennisvision.calibration import CalibrationError, fit_calibration
from tennisvision.court import KEYPOINTS_M
from tennisvision.domain import Side

# Ground truth: a broadcast-like camera behind the near baseline, 1280x720 frame.
# The court's four doubles corners (far left, far right, near right, near left) are
# placed by hand, which fixes the homography.
_CORNERS_PX = np.array([[410, 160], [870, 155], [1120, 650], [170, 640]], np.float32)
COURT_TO_IMAGE = cv2.getPerspectiveTransform(
    KEYPOINTS_M[[0, 1, 3, 2]].astype(np.float32), _CORNERS_PX
).astype(np.float64)


def to_pixels(points_m):
    return cv2.perspectiveTransform(
        np.asarray(points_m, dtype=float).reshape(-1, 1, 2), COURT_TO_IMAGE
    ).reshape(-1, 2)


TRUE_KEYPOINTS_PX = to_pixels(KEYPOINTS_M)

# Spots on the ground where a player could stand, spread over both halves.
GROUND_M = np.array(
    [
        [0.0, 0.0],
        [-4.0, 10.0],
        [3.0, 8.0],
        [-5.0, 1.5],
        [4.5, 11.0],
        [-3.0, -2.0],
        [2.0, -7.0],
        [-4.0, -11.0],
        [5.0, -5.0],
    ]
)
GROUND_PX = to_pixels(GROUND_M)

IMAGE_SIZE = (1280, 720)
TOLERANCE_M = 0.15
SEEDS = range(5)


def noisy(seed, sigma_px=1.0):
    rng = np.random.default_rng(seed)
    return TRUE_KEYPOINTS_PX + rng.normal(0.0, sigma_px, TRUE_KEYPOINTS_PX.shape)


def worst_court_error_m(calibration):
    error = calibration.to_court(GROUND_PX) - GROUND_M
    return np.linalg.norm(error, axis=1).max()


def test_exact_keypoints_recover_the_mapping():
    calibration = fit_calibration(TRUE_KEYPOINTS_PX, IMAGE_SIZE)

    assert worst_court_error_m(calibration) < 1e-3
    assert calibration.reprojection_error_px < 1e-3
    np.testing.assert_allclose(calibration.keypoints_px, TRUE_KEYPOINTS_PX, atol=1e-2)
    np.testing.assert_allclose(calibration.to_image(GROUND_M), GROUND_PX, atol=1e-2)


@pytest.mark.parametrize("seed", SEEDS)
def test_pixel_noise_stays_within_tolerance(seed):
    calibration = fit_calibration(noisy(seed), IMAGE_SIZE)

    assert worst_court_error_m(calibration) < TOLERANCE_M
    assert 0.0 < calibration.reprojection_error_px < 2.0


@pytest.mark.parametrize("seed", SEEDS)
def test_returned_keypoints_are_the_clean_reference_set(seed):
    calibration = fit_calibration(noisy(seed), IMAGE_SIZE)

    # Drawn from the fitted mapping, so they land exactly on the reference court...
    np.testing.assert_allclose(
        calibration.to_court(calibration.keypoints_px), KEYPOINTS_M, atol=1e-6
    )
    # ...and are closer to the true ones than the noisy input was.
    returned = np.linalg.norm(calibration.keypoints_px - TRUE_KEYPOINTS_PX, axis=1)
    given = np.linalg.norm(noisy(seed) - TRUE_KEYPOINTS_PX, axis=1)
    assert returned.mean() < given.mean()


@pytest.mark.parametrize("outliers", [[3, 9], [0, 6, 11], [5, 12, 13]])
def test_badly_predicted_keypoints_are_ignored(outliers):
    keypoints = noisy(seed=7)
    offsets = np.array([[70.0, -50.0], [-90.0, 40.0], [30.0, 110.0]])
    keypoints[outliers] += offsets[: len(outliers)]

    calibration = fit_calibration(keypoints, IMAGE_SIZE)

    assert worst_court_error_m(calibration) < TOLERANCE_M
    # The error is measured over the keypoints that were trusted, so it stays at noise level.
    assert calibration.reprojection_error_px < 2.0
    # The drawn keypoints sit on the real court, not where the model put them.
    drawn = calibration.keypoints_px[outliers]
    assert np.linalg.norm(drawn - TRUE_KEYPOINTS_PX[outliers], axis=1).max() < 3.0


def test_missing_keypoints_are_skipped():
    # The near baseline is often cut off by the frame.
    keypoints = noisy(seed=1)
    keypoints[[2, 3, 5, 7]] = np.nan

    calibration = fit_calibration(keypoints, IMAGE_SIZE)

    assert worst_court_error_m(calibration) < TOLERANCE_M
    assert np.isfinite(calibration.keypoints_px).all()


def test_missing_keypoints_and_outliers_together():
    keypoints = noisy(seed=2)
    keypoints[[2, 3, 5, 7]] = np.nan
    keypoints[8] += [80.0, -60.0]

    calibration = fit_calibration(keypoints, IMAGE_SIZE)

    assert worst_court_error_m(calibration) < TOLERANCE_M


def test_four_well_spread_keypoints_are_enough():
    keypoints = np.full_like(TRUE_KEYPOINTS_PX, np.nan)
    corners = [0, 1, 2, 3]
    keypoints[corners] = TRUE_KEYPOINTS_PX[corners]

    calibration = fit_calibration(keypoints, IMAGE_SIZE)

    assert worst_court_error_m(calibration) < 1e-3


@pytest.mark.parametrize("found", [0, 1, 3])
def test_fewer_than_four_keypoints_is_an_error(found):
    keypoints = np.full_like(TRUE_KEYPOINTS_PX, np.nan)
    keypoints[:found] = TRUE_KEYPOINTS_PX[:found]

    with pytest.raises(CalibrationError):
        fit_calibration(keypoints, IMAGE_SIZE)


def test_keypoints_on_one_image_line_are_an_error():
    along = np.linspace(100.0, 1100.0, len(KEYPOINTS_M))
    collinear = np.column_stack([along, 0.3 * along + 50.0])

    with pytest.raises(CalibrationError):
        fit_calibration(collinear, IMAGE_SIZE)


def test_court_seen_edge_on_is_an_error():
    # The real view squashed to a millionth of its height, as from a camera in the plane
    # of the court. Every keypoint agrees with one mapping, so only the matrix is the clue.
    squashed = TRUE_KEYPOINTS_PX * [1.0, 1e-6] + [0.0, 360.0]

    with pytest.raises(CalibrationError):
        fit_calibration(squashed, IMAGE_SIZE)


def test_keypoints_on_one_court_line_are_an_error():
    # Four keypoints, but all on the far baseline: they cannot fix a perspective.
    keypoints = np.full_like(TRUE_KEYPOINTS_PX, np.nan)
    baseline = [0, 1, 4, 6]
    keypoints[baseline] = TRUE_KEYPOINTS_PX[baseline]

    with pytest.raises(CalibrationError):
        fit_calibration(keypoints, IMAGE_SIZE)


def test_random_keypoints_are_an_error():
    # Any four random points fit a homography exactly, and about one in ten of those
    # even looks like a court. Only the lack of agreement from the rest gives it away.
    for seed in range(100):
        rng = np.random.default_rng(seed)
        random_px = rng.uniform([0, 0], [1280, 720], TRUE_KEYPOINTS_PX.shape)

        with pytest.raises(CalibrationError):
            fit_calibration(random_px, IMAGE_SIZE)


@pytest.mark.parametrize(
    "upside_down",
    [
        TRUE_KEYPOINTS_PX * [1.0, -1.0] + [0.0, 720.0],  # flipped vertically
        np.array([1280.0, 720.0]) - TRUE_KEYPOINTS_PX,  # rotated half a turn
    ],
    ids=["flipped", "rotated"],
)
def test_far_baseline_below_the_near_one_is_an_error(upside_down):
    with pytest.raises(CalibrationError):
        fit_calibration(upside_down, IMAGE_SIZE)


def test_mirrored_court_is_an_error():
    mirrored = TRUE_KEYPOINTS_PX * [-1.0, 1.0] + [1280.0, 0.0]

    with pytest.raises(CalibrationError):
        fit_calibration(mirrored, IMAGE_SIZE)


@pytest.mark.parametrize("width", [1280, 1920, 3840])
def test_the_same_model_error_is_accepted_at_every_resolution(width):
    # The model predicts on a 224 grid scaled up to the frame, so one grid pixel of error
    # is width / 224 pixels. A 1 grid-pixel sigma must calibrate at any frame size.
    height = width * 9 // 16
    camera = cv2.getPerspectiveTransform(
        KEYPOINTS_M[[0, 1, 2, 3]].astype(np.float32),
        np.float32([[430, 150], [850, 150], [200, 650], [1080, 650]]) * width / 1280,
    )
    true = cv2.perspectiveTransform(KEYPOINTS_M.reshape(-1, 1, 2), camera).reshape(
        -1, 2
    )
    rng = np.random.default_rng(0)
    sigma_px = 1.0 * width / 224

    fitted = 0
    for _ in range(40):
        try:
            fit_calibration(
                true + rng.normal(0.0, sigma_px, true.shape), (width, height)
            )
            fitted += 1
        except CalibrationError:
            pass

    assert fitted == 40


def test_keypoints_20_grid_pixels_off_are_still_outliers():
    # The threshold grows with the frame but must not swallow a keypoint that the model
    # got really wrong: 20 grid px is 114 px of a 1280-wide frame.
    keypoints = TRUE_KEYPOINTS_PX.copy()
    keypoints[[3, 9, 12]] += 20 * 1280 / 224

    calibration = fit_calibration(keypoints, IMAGE_SIZE)

    assert worst_court_error_m(calibration) < TOLERANCE_M


@pytest.mark.parametrize("size", [(0, 720), (1280, 0), (-1, -1)])
def test_a_degenerate_image_size_is_a_caller_bug(size):
    with pytest.raises(ValueError) as raised:
        fit_calibration(TRUE_KEYPOINTS_PX, size)

    assert not isinstance(raised.value, CalibrationError)


def test_side_of_follows_the_net():
    calibration = fit_calibration(noisy(seed=3), IMAGE_SIZE)

    far_feet = to_pixels([[0.0, 0.5], [-4.0, 9.0], [4.0, 3.0]])
    near_feet = to_pixels([[0.0, -0.5], [4.0, -9.0], [-4.0, -3.0]])

    assert all(calibration.side_of(foot) is Side.FAR for foot in far_feet)
    assert all(calibration.side_of(foot) is Side.NEAR for foot in near_feet)


def test_wrong_shape_is_a_caller_bug_not_a_calibration_failure():
    with pytest.raises(ValueError) as raised:
        fit_calibration(np.zeros((13, 2)), IMAGE_SIZE)

    assert not isinstance(raised.value, CalibrationError)
