"""Center C2 by measuring the aperture pupil against an independent beam axis.

Intensity-dependent beam motion contains a condenser contribution that can
persist with a centered aperture. Nulling that motion alone can therefore
introduce a systematic aperture offset.

Use BM-Ceta diffraction measurements at two TEM camera lengths to separate
beam tilt from projector translation. Temporarily switch to STEM diffraction
to measure the C2 pupil directly, calibrate its response to physical aperture
moves, and verify at another camera length and condenser excitation.

The procedure requires a column supporting both TEM and STEM diffraction.
All temporary optical settings are restored. Only the measured C2 correction
is retained.
"""

import math
from collections import Counter, namedtuple
from contextlib import ExitStack

import numpy as np
from scipy import ndimage
from skimage.measure import find_contours

from autoscript_tem_microscope_client.enumerations import (
    CameraType,
    OpticalMode,
    ProjectorMode,
)
from autoscript_tem_microscope_client.structures import Point


SKILL = {
    "name": "center_c2_aperture",
    "task": "center_c2_aperture",
    "instrument": "TEM",
    "description": (
        "Establish the direct-beam axis at two TEM camera lengths, "
        "center the C2 pupil using calibrated physical aperture moves, "
        "and verify independently at another diffraction scale."
    ),
    "parameters": {},
}


_Disc = namedtuple("_Disc", "center mass radius ratio flux")
_NORM = np.linalg.norm


class _Reject(Exception):
    pass


class _Limit(Exception):
    pass


def _xy(p):
    return np.array([p.x, p.y], dtype=float)


def _point(v):
    return Point(float(v[0]), float(v[1]))


def _fit(points):
    """Fit a normalized ellipse with robust contour trimming."""
    origin = points.mean(axis=0)
    scale = float(np.median(_NORM(points - origin, axis=1)))

    if scale < 6.0:
        raise _Reject("small")

    x, y = ((points - origin) / scale).T
    design = np.column_stack(
        (x * x, 2.0 * x * y, y * y, 2.0 * x, 2.0 * y)
    )
    keep = np.ones(len(x), dtype=bool)

    for _ in range(3):
        if np.count_nonzero(keep) < 0.80 * len(x):
            raise _Reject("broken_edge")

        q, _, rank, _ = np.linalg.lstsq(
            design[keep],
            np.ones(np.count_nonzero(keep)),
            rcond=None,
        )

        matrix = np.array(
            [[q[0], q[1]], [q[1], q[2]]]
        )
        eigenvalues = np.linalg.eigvalsh(matrix)

        if (
            rank < 5
            or eigenvalues[0] <= 0
            or eigenvalues[1] > 2.25 * eigenvalues[0]
        ):
            raise _Reject("elongated")

        offset = -np.linalg.solve(matrix, q[3:])
        k = float(1.0 + offset @ matrix @ offset)
        axes = scale * np.sqrt(k / eigenvalues)
        radius = math.sqrt(float(axes.prod()))

        error = np.abs(design @ q - 1.0) * radius / (2.0 * k)
        scatter = float(np.median(error[keep]))
        updated = error <= max(0.8, 4.0 * scatter)

        if np.array_equal(keep, updated):
            break

        keep = updated

    if scatter > max(0.8, 0.02 * radius):
        raise _Reject("poor_fit")

    return (
        origin + scale * offset,
        radius,
        float(axes[0] / axes[1]),
    )


def _measure(raw, exposure):
    """Measure a complete illuminated disc with two centroid estimators."""
    z = np.asarray(raw, dtype=np.float64)

    if z.ndim != 2 or not np.isfinite(z).all():
        raise _Reject("invalid_frame")

    if float(z.max()) >= 65535.0:
        raise _Reject("saturated")

    smooth = ndimage.gaussian_filter(z, 1.25)

    border = np.concatenate(
        (
            smooth[:4].ravel(),
            smooth[-4:].ravel(),
            smooth[:, :4].ravel(),
            smooth[:, -4:].ravel(),
        )
    )

    background = float(np.median(border))
    amplitude = float(smooth.max() - background)
    noise = float(np.median(np.abs(border - background)))

    if amplitude < max(20.0, 8.0 * noise):
        raise _Reject("dark")

    if float(border.max() - background) > 0.24 * amplitude:
        raise _Reject("clipped")

    normalized = (smooth - background) / amplitude
    fits = []

    for level in (0.35, 0.50, 0.65):
        edge = max(
            find_contours(normalized, level),
            key=len,
            default=None,
        )

        if (
            edge is not None
            and len(edge) >= 36
            and _NORM(edge[0] - edge[-1]) < 1.0
        ):
            fits.append(_fit(edge[:, ::-1]))

    if len(fits) < 2:
        raise _Reject("missing_edge")

    centers, radii, ratios = map(np.asarray, zip(*fits))
    center = np.mean(centers, axis=0)
    radius = float(np.median(radii))

    if np.max(_NORM(centers - center, axis=1)) > 0.45:
        raise _Reject("inconsistent_edges")

    x, y = np.rint(center).astype(int)
    half = max(2, int(0.28 * radius))

    height, width = normalized.shape
    if (
        x - half < 0
        or y - half < 0
        or x + half >= width
        or y + half >= height
    ):
        raise _Reject("clipped_core")

    core = normalized[
        y - half:y + half + 1,
        x - half:x + half + 1,
    ]

    if float(np.percentile(core, 10)) < 0.40:
        raise _Reject("unlit_core")

    # Restrict the intensity centroid to the connected illuminated region.
    # Dark corners and disconnected diffraction spots carry no weight.
    labels, _ = ndimage.label(normalized > 0.20)
    component = labels[y, x]

    if component == 0:
        raise _Reject("missing_core")

    roi = labels == component
    weights = np.where(roi, np.maximum(z - background, 0.0), 0.0)
    total = float(weights.sum())

    if total <= 0.0 or not math.isfinite(total):
        raise _Reject("invalid_flux")

    mass = np.array(ndimage.center_of_mass(weights))[::-1]

    if not np.isfinite(mass).all() or _NORM(mass - center) > 0.5:
        raise _Reject("centroid_mismatch")

    detector_center = (np.array(z.shape[::-1]) - 1.0) / 2.0

    return _Disc(
        center - detector_center,
        mass - detector_center,
        radius,
        float(np.median(ratios)),
        total / exposure,
    )


def _solve(matrix, residual):
    """Return a correction only for an identifiable measured response."""
    if (
        not np.isfinite(matrix).all()
        or not np.isfinite(residual).all()
        or np.linalg.cond(matrix) > 30.0
    ):
        raise _Reject("singular_response")

    return np.linalg.solve(matrix, -residual)


def run(microscope, **params) -> dict:
    optics = microscope.optics
    deflectors = optics.deflectors
    aperture = optics.aperture_mechanisms.C2
    camera_length = optics.camera_length

    start = _xy(aperture.position)
    best = start.copy()

    frames = 0
    frame_limit = 32
    rejected = Counter()
    exposures = {}
    diagnostics = {}
    reliable = False

    def move(target):
        aperture.position = _point(target)
        return _xy(aperture.position)

    def shot(length, pupil=False):
        """Acquire a low-dose pilot, adapting exposure when necessary."""
        nonlocal frames

        camera_length.value = length
        key = (pupil, float(length.nominal))
        exposure = exposures.get(key, 0.015 if pupil else 0.006)

        for _ in range(3):
            if frames >= frame_limit:
                raise _Limit()

            frames += 1
            image = microscope.acquisition.acquire_camera_image(
                CameraType.BM_CETA,
                512,
                float(exposure),
            )

            try:
                disc = _measure(image.data, exposure)
            except _Reject as exc:
                reason = str(exc)
                rejected[reason] += 1

                if reason == "saturated" and exposure > 0.001:
                    peak = max(float(np.max(image.data)), 1.0)
                    exposure = max(
                        0.001,
                        exposure * min(0.45, 32000.0 / peak),
                    )
                    continue

                if reason == "dark" and exposure < 0.08:
                    exposure = min(0.08, exposure * 4.0)
                    continue

                raise

            exposures[key] = exposure
            return disc

        raise _Reject("exposure_calibration_failed")

    def nearest(target):
        values = [
            value
            for value in camera_length.available_values
            if float(value.nominal) > 0.0
        ]

        if not values:
            raise _Reject("no_camera_lengths")

        return min(
            values,
            key=lambda value: abs(
                math.log(float(value.nominal) / target)
            ),
        )

    def align_reference():
        """Separate direct-beam angle from projector displacement.

        The direct-beam position has an angular term that scales with
        camera length and a detector translation term. Measuring both
        allows a temporary reference axis independent of C2 image wobble.
        """
        initial_tilt = _xy(deflectors.beam_tilt)
        initial_image_shift = _xy(deflectors.image_shift)

        def set_axis(u):
            # Solver coordinates are milliradians and micrometres.
            deflectors.beam_tilt = _point(
                initial_tilt + u[:2] * 1e-3
            )
            deflectors.image_shift = _point(
                initial_image_shift + u[2:] * 1e-6
            )

            return np.concatenate(
                (
                    (_xy(deflectors.beam_tilt) - initial_tilt) * 1e3,
                    (
                        _xy(deflectors.image_shift)
                        - initial_image_shift
                    ) * 1e6,
                )
            )

        # Reduce camera length when the direct spot approaches the edge.
        # Confirm the observed radius scales with camera length.
        for near, far in (
            (0.59, 1.50),
            (0.46, 1.15),
            (0.38, 0.93),
        ):
            short = nearest(near)
            long = nearest(far)

            if long.nominal < 1.5 * short.nominal:
                continue

            try:
                lo = shot(short)
                hi = shot(long)

                radius_scale = (
                    lo.radius * long.nominal
                    / (hi.radius * short.nominal)
                )

                if abs(radius_scale - 1.0) < 0.12:
                    break

                rejected["reference_scale_mismatch"] += 1

            except _Reject:
                continue

        else:
            raise _Reject("no_direct_pair")

        diagnostics["reference_camera_lengths_m"] = [
            float(short.nominal),
            float(long.nominal),
        ]

        def pair():
            return np.concatenate(
                (shot(short).center, shot(long).center)
            )

        baseline = np.concatenate((lo.center, hi.center))
        diagnostics["initial_reference_px"] = baseline.tolist()

        responses = []
        steps = []

        # Measure both axes of both controls. Every probe starts from
        # the stored reference settings, preventing accumulated offsets.
        for step in np.diag([1.0, 1.0, 0.32, 0.32]):
            for factor in (1.0, -1.0, 0.5):
                try:
                    delta = set_axis(step * factor)
                    response = shot(long).center - hi.center

                    if _NORM(response) > 2.0:
                        break

                    rejected["weak_reference_response"] += 1

                except _Reject:
                    continue

            else:
                raise _Reject("weak_reference_probe")

            steps.append(delta)
            responses.append(response)

        movement = np.column_stack(steps)

        if np.linalg.cond(movement) > 30.0:
            raise _Reject("degenerate_reference_probes")

        measured = (
            np.column_stack(responses)
            @ np.linalg.inv(movement)
        )

        jacobian = np.vstack((measured.copy(), measured))
        jacobian[:2, :2] *= short.nominal / long.nominal

        diagnostics["reference_condition"] = float(
            np.linalg.cond(jacobian)
        )

        u = np.zeros(4)

        for _ in range(3):
            correction = _solve(jacobian, baseline)

            if (
                _NORM(correction[:2]) > 12.0
                or _NORM(correction[2:]) > 4.0
            ):
                raise _Reject("excess_reference_step")

            u = set_axis(u + correction)
            baseline = pair()

            diagnostics["reference_px"] = baseline.tolist()

            if _NORM(baseline) < 0.095:
                return short, long

        if _NORM(baseline) < 0.16:
            return short, long

        raise _Reject("unstable_reference")

    def center_pupil():
        """Measure and correct the physical C2 aperture displacement."""
        nonlocal best

        # Select a complete, round pupil with enough pixels for
        # subpixel contour measurements and room for aperture probes.
        for target in (0.125, 0.098, 0.077, 0.060):
            length = nearest(target)

            try:
                baseline = shot(length, pupil=True)

                if (
                    30.0 <= baseline.radius <= 175.0
                    and baseline.ratio < 1.15
                ):
                    break

                rejected["unsuitable_pupil_geometry"] += 1

            except _Reject:
                continue

        else:
            raise _Reject("no_pupil")

        diagnostics["pupil_camera_length_m"] = float(length.nominal)
        diagnostics["initial_pupil_px"] = baseline.center.tolist()
        diagnostics["pupil_radius_px"] = float(baseline.radius)
        diagnostics["initial_pupil_axis_ratio"] = float(baseline.ratio)

        def read():
            disc = shot(length, pupil=True)

            if (
                abs(disc.radius / baseline.radius - 1.0) > 0.025
                or disc.ratio > 1.15
                or abs(disc.flux / baseline.flux - 1.0) > 0.12
            ):
                raise _Reject("pupil_changed")

            return disc

        shifts = []
        motions = []

        # Beam shift, beam tilt and projector settings remain fixed
        # throughout the aperture calibration and correction.
        for direction in np.eye(2):
            for step_um in (5.0, -5.0, 9.0, -2.5):
                try:
                    target = start + step_um * 1e-6 * direction
                    delta = (move(target) - start) * 1e6
                    change = read().center - baseline.center

                    if (
                        _NORM(change) > 2.0
                        and abs(delta @ direction) > 1.0
                    ):
                        break

                    rejected["weak_aperture_response"] += 1

                except _Reject:
                    continue

            else:
                raise _Reject("weak_aperture_probe")

            shifts.append(change)
            motions.append(delta)

        movement = np.column_stack(motions)

        if np.linalg.cond(movement) > 15.0:
            raise _Reject("degenerate_aperture_probes")

        jacobian = (
            np.column_stack(shifts)
            @ np.linalg.inv(movement)
        )

        diagnostics["aperture_px_per_um"] = jacobian.tolist()
        diagnostics["aperture_response_condition"] = float(
            np.linalg.cond(jacobian)
        )

        current = baseline
        diagnostics["accepted_corrections"] = 0

        for _ in range(4):
            correction_um = _solve(jacobian, current.center)
            distance_um = float(_NORM(correction_um))

            if distance_um > 40.0:
                correction_um *= 40.0 / distance_um

            for factor in (1.0, 0.5, 0.25):
                try:
                    target = best + correction_um * factor * 1e-6
                    trial = move(target)
                    candidate = read()

                except _Reject:
                    continue

                improved = (
                    _NORM(candidate.center) < _NORM(current.center)
                )
                within_precision = (
                    distance_um < 0.05
                    and _NORM(
                        _solve(jacobian, candidate.center)
                    ) < 0.10
                )

                if improved or within_precision:
                    best = trial.copy()
                    current = candidate
                    diagnostics["accepted_corrections"] += 1
                    break

                rejected["non_improving_move"] += 1

            else:
                raise _Reject("no_improvement")

            if _NORM(_solve(jacobian, current.center)) < 0.05:
                break

        diagnostics["final_pupil_px"] = current.center.tolist()
        diagnostics["final_pupil_mass_px"] = current.mass.tolist()
        diagnostics["final_pupil_axis_ratio"] = float(current.ratio)

        residual_um = max(
            float(_NORM(_solve(jacobian, center)))
            for center in (current.center, current.mass)
        )

        # Change both condenser excitation and diffraction scale.
        # The aperture remains stationary during this independent test.
        optics.intensity = 0.10

        for fraction in (0.65, 0.80, 0.50):
            other = nearest(fraction * length.nominal)
            ratio = float(other.nominal / length.nominal)

            if ratio > 0.88:
                continue

            try:
                independent = shot(other, pupil=True)
            except _Reject:
                continue

            radius_consistent = (
                abs(
                    independent.radius
                    / current.radius
                    / ratio
                    - 1.0
                ) < 0.04
            )

            if radius_consistent and independent.ratio < 1.15:
                break

            rejected["independent_geometry"] += 1

        else:
            raise _Reject("independent_scale")

        # Camera rotation may change at the second length. The smallest
        # measured singular value gives a conservative displacement bound
        # without assuming that detector X and Y remain aligned.
        minimum_gain = float(
            np.linalg.svd(jacobian, compute_uv=False)[-1]
        ) * ratio

        if minimum_gain <= 0.0:
            raise _Reject("invalid_verification_gain")

        residual_um = max(
            residual_um,
            float(_NORM(independent.center) / minimum_gain),
            float(_NORM(independent.mass) / minimum_gain),
        )

        diagnostics["check_camera_length_m"] = float(other.nominal)
        diagnostics["check_pupil_px"] = independent.center.tolist()
        diagnostics["check_pupil_mass_px"] = independent.mass.tolist()
        diagnostics["check_pupil_axis_ratio"] = float(independent.ratio)
        diagnostics["residual_um"] = float(residual_um)

        if residual_um > 0.16:
            raise _Reject("independent_position")

    try:
        with ExitStack() as restore:
            # Restore every temporary control even if a measurement,
            # camera-length change or mode transition fails.
            for obj, attribute in (
                (deflectors, "beam_shift"),
                (optics, "intensity"),
                (optics, "spot_size_index"),
                (deflectors, "image_shift"),
                (deflectors, "beam_tilt"),
                (optics, "projector_mode"),
            ):
                restore.callback(
                    setattr,
                    obj,
                    attribute,
                    getattr(obj, attribute),
                )

            optics.intensity = 0.56
            optics.spot_size_index = 8
            optics.projector_mode = ProjectorMode.DIFFRACTION

            restore.callback(
                setattr,
                camera_length,
                "value",
                camera_length.value,
            )

            short, long = align_reference()

            with ExitStack() as stem_restore:
                # Returning to TEM can automatically select imaging.
                # Restore diffraction before restoring its camera length.
                stem_restore.callback(
                    setattr,
                    optics,
                    "projector_mode",
                    ProjectorMode.DIFFRACTION,
                )
                stem_restore.callback(
                    setattr,
                    optics,
                    "optical_mode",
                    optics.optical_mode,
                )

                optics.optical_mode = OpticalMode.STEM

                stem_restore.callback(
                    setattr,
                    camera_length,
                    "value",
                    camera_length.value,
                )

                # Spread the probe away from crossover. The diffraction
                # pupil still exposes the aperture boundary directly.
                optics.intensity = 0.86
                center_pupil()

            # Revalidate the independent TEM reference on the opposite
            # side of crossover after the physical C2 correction.
            optics.intensity = 0.405

            check = np.concatenate(
                (shot(short).center, shot(long).center)
            )
            diagnostics["final_reference_px"] = check.tolist()

            if _NORM(check) >= 0.23:
                raise _Reject("shifted_reference")

            reliable = True

    except _Limit:
        rejected["frame_budget"] += 1

    except (
        _Reject,
        np.linalg.LinAlgError,
        ValueError,
        RuntimeError,
    ) as exc:
        rejected[str(exc) or type(exc).__name__] += 1

    finally:
        # An interrupted probe must never become the final aperture
        # position. Preserve the last measured improvement.
        if _NORM(_xy(aperture.position) - best) > 1e-12:
            move(best)

    final = _xy(aperture.position)

    reliable = (
        reliable
        and _NORM(final - best) < 0.05e-6
    )

    diagnostics.update(
        frames=int(frames),
        rejections=dict(rejected),
        net_aperture_motion_m=float(_NORM(final - start)),
    )

    return {
        "c2_position_m": final.tolist(),
        "reliable": bool(reliable),
        "diagnostics": diagnostics,
    }
