import numpy as np
from scipy.fft import rfft2
from scipy.ndimage import gaussian_filter1d

from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


SKILL = {
    "name": "tem_autofocus",
    "task": "tem_autofocus",
    "instrument": "TEM",
    "description": (
        "Bring the objective to Gaussian focus using through-focus "
        "diffraction spectra and multiscale image sharpness."
    ),
    "parameters": {},
}


def _make_analyzer(shape, pixel_nm):
    h, w = shape
    window = np.outer(np.hanning(h), np.hanning(w))
    window_energy = np.sum(window * window)

    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    radius2 = fx * fx + fy * fy

    # Thon-ring phase is approximately linear in squared spatial frequency.
    q2_max = min(2.2, 0.46 / pixel_nm) ** 2
    nbins = 256
    dq2 = q2_max / nbins
    radial = np.minimum(
        (radius2 / (pixel_nm * pixel_nm * dq2)).astype(np.int32),
        nbins,
    ).ravel()
    radial_count = np.bincount(radial, minlength=nbins + 1)[:nbins]
    valid = radial_count > 0
    indices = np.arange(nbins)

    edges = np.array([0.006, 0.016, 0.032, 0.060, 0.105,
                      0.165, 0.245, 0.335, 0.455])
    bands = np.searchsorted(edges * edges, radius2).ravel()
    band_count = np.bincount(bands, minlength=len(edges) + 1)
    band_count = np.maximum(band_count, 1)
    weights = np.array([0.3, 0.6, 0.9, 1.1, 1.3, 1.4, 1.3, 1.0])

    def analyze(arr):
        mean = float(np.mean(arr))
        arr = (arr - mean) / max(abs(mean), 1.0)
        transformed = rfft2(arr * window)
        power = (
            transformed.real ** 2 + transformed.imag ** 2
        ).ravel() / window_energy

        radial_power = np.bincount(
            radial, weights=power, minlength=nbins + 1
        )[:nbins]
        spectrum = np.interp(
            indices,
            indices[valid],
            radial_power[valid] / radial_count[valid],
        )

        band_power = np.bincount(
            bands, weights=power, minlength=len(edges) + 1
        ) / band_count
        sharpness = float(
            np.average(np.log(band_power[1:-1] + 1e-16), weights=weights)
        )
        return np.log(spectrum + 1e-16), sharpness

    return analyze, dq2


def _ring_focus(positions, spectra, dq2, reference, limit,
                wavelengths=None):
    """Estimate the common focus intercept of moving diffraction rings."""
    positions = np.asarray(positions, dtype=np.float64) - reference
    spectra = np.asarray(spectra, dtype=np.float64)

    if wavelengths is None:
        wavelengths = np.linspace(0.0016, 0.0043, 151)

    nfft = 4096
    frequencies = np.fft.fftfreq(nfft, d=dq2)
    best = (0.0, float(reference), 0.0025, 256)

    for stop in (128, 256):
        start = 4
        data = spectra[:, start:stop].copy()
        data -= np.mean(data, axis=0, keepdims=True)
        data -= gaussian_filter1d(
            data, sigma=(stop - start) / 8.0, axis=1, mode="reflect"
        )

        rms = np.sqrt(np.mean(data * data, axis=1, keepdims=True))
        scale = max(float(np.median(rms)) * 0.35, 1e-12)
        data /= np.maximum(rms, scale)
        data = np.clip(data, -3.5, 3.5)

        q2 = (np.arange(start, stop) + 0.5) * dq2
        phase = 2j * np.pi * positions[:, None] * q2[None, :]

        for offset in range(0, len(wavelengths), 24):
            wave = wavelengths[offset:offset + 24]
            carriers = np.exp(wave[:, None, None] * phase[None, :, :])
            demodulated = np.einsum("ijk,jk->ik", carriers, data)
            matched = np.abs(np.fft.fft(demodulated, n=nfft, axis=1))

            allowed = np.abs(frequencies[None, :]) <= wave[:, None] * limit
            matched[~allowed] = 0.0

            i, j = np.unravel_index(np.argmax(matched), matched.shape)
            quality = float(np.sqrt(2.0) * matched[i, j] / data.size)
            if quality <= best[0]:
                continue

            left = matched[i, (j - 1) % nfft]
            middle = matched[i, j]
            right = matched[i, (j + 1) % nfft]
            curvature = left - 2.0 * middle + right
            fraction = 0.0
            if curvature < -1e-12:
                fraction = float(np.clip(
                    0.5 * (left - right) / curvature, -0.5, 0.5
                ))

            frequency = frequencies[j] + fraction / (nfft * dq2)
            correction = float(np.clip(frequency / wave[i], -limit, limit))
            best = (
                quality,
                float(reference + correction),
                float(wave[i]),
                stop,
            )

    return best


def _sharpness_peak(positions, scores):
    positions = np.asarray(positions, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    i = int(np.argmax(scores))

    if i == 0 or i == len(scores) - 1:
        return float(positions[i])

    left, middle, right = scores[i - 1:i + 2]
    curvature = left - 2.0 * middle + right

    if curvature >= -1e-12:
        return float(positions[i])

    fraction = float(np.clip(
        0.5 * (left - right) / curvature, -0.8, 0.8
    ))
    return float(
        positions[i] + fraction * (positions[i + 1] - positions[i])
    )


def run(microscope, **params) -> dict:
    stage = microscope.specimen.stage
    if abs(float(stage.position.a)) > 1e-8:
        stage.absolute_move(StagePosition(a=0.0))

    focus = microscope.optics.focusing.tem
    acquisition = microscope.acquisition
    initial_nm = float(focus.defocus) * 1e9

    analyzer = None
    dq2 = None

    def set_focus(value_nm):
        focus.defocus = float(value_nm * 1e-9)

    def sweep(positions):
        nonlocal analyzer, dq2

        positions = np.asarray(positions, dtype=np.float64)
        spectra = []
        scores = []

        # Approach every sweep from the same direction to reduce hysteresis.
        set_focus(positions[0] - 180.0)

        for value_nm in positions:
            set_focus(value_nm)
            image = acquisition.acquire_camera_image(
                CameraType.BM_CETA, 1024, 0.16
            )
            arr = image.data.astype(np.float64)

            if analyzer is None:
                pixel_nm = (
                    float(image.metadata.binary_result.pixel_size.x) * 1e9
                )
                analyzer, dq2 = _make_analyzer(arr.shape, pixel_nm)

            spectrum, score = analyzer(arr)
            spectra.append(spectrum)
            scores.append(score)

        return np.asarray(spectra), np.asarray(scores)

    # Include the nominal zero whenever it lies in the expected capture range.
    reference = float(500.0 * round(initial_nm / 500.0))
    coarse = reference + np.arange(-3500.0, 3501.0, 500.0)
    spectra, scores = sweep(coarse)

    quality, estimate, wavelength, stop = _ring_focus(
        coarse, spectra, dq2, reference, 3450.0
    )

    target = None

    if quality >= 0.19:
        # Verify the ring intercept with an independent, symmetric lens sweep.
        period = 1.0 / (wavelength * dq2 * stop)
        offsets = np.array([1.55, 2.45, 3.45, 4.65]) * period
        offsets *= min(1.0, 1800.0 / offsets[-1])
        verification = estimate + np.concatenate((-offsets[::-1], offsets))

        check_spectra, _ = sweep(verification)
        nearby_wavelengths = np.linspace(
            max(0.0015, wavelength * 0.93),
            min(0.0045, wavelength * 1.07),
            45,
        )
        check_quality, refined, _, _ = _ring_focus(
            verification,
            check_spectra,
            dq2,
            estimate,
            250.0,
            nearby_wavelengths,
        )

        disagreement = abs(refined - estimate)
        if check_quality >= 0.18 and disagreement <= 125.0:
            target = (
                quality * estimate + check_quality * refined
            ) / (quality + check_quality)
        elif quality >= 0.34 and disagreement <= 180.0:
            target = estimate

    if target is None:
        # Blur-dominated specimens can have weak or absent diffraction rings.
        # Resolve their sharpness maximum with successively finer sweeps.
        estimate = _sharpness_peak(coarse, scores)

        if np.ptp(scores) < 0.008 and abs(initial_nm) <= 3500.0:
            estimate = 0.0

        medium = estimate + np.arange(-500.0, 501.0, 100.0)
        _, medium_scores = sweep(medium)
        medium_peak = _sharpness_peak(medium, medium_scores)

        if np.ptp(medium_scores) >= 0.004:
            estimate = medium_peak

        fine = estimate + np.arange(-150.0, 151.0, 30.0)
        _, fine_scores = sweep(fine)
        target = _sharpness_peak(fine, fine_scores)

        if np.ptp(fine_scores) < 0.003:
            target = estimate
        else:
            # Average over neighboring samples when the peak is broad.
            i = int(np.argmax(fine_scores))
            if 2 <= i < len(fine) - 2:
                local_x = fine[i - 2:i + 3] - fine[i]
                local_y = fine_scores[i - 2:i + 3]
                a, b, _ = np.polyfit(local_x, local_y, 2)
                if a < -1e-12:
                    vertex = -b / (2.0 * a)
                    if abs(vertex) <= 45.0:
                        target = float(fine[i] + vertex)

    # Reproduce the increasing-defocus approach used during measurement.
    set_focus(target - 180.0)
    set_focus(target)

    return {"defocus_m": float(focus.defocus)}
