"""Control baseline: zero objective defocus (sanity control for calibrated vs dirty-Z state)."""

SKILL = {
    "name": "control_defocus_zero",
    "task": "tem_autofocus",
    "instrument": "TEM",
    "description": "Control baseline: sets nominal objective defocus to 0.0 m without imaging.",
    "parameters": {},
}


def run(microscope):
    microscope.optics.focusing.tem.defocus = 0.0
    return {"defocus_m": 0.0}
