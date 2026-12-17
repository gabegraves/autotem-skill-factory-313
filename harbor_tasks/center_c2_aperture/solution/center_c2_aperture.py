"""Control baseline: built-in AutoScript C2 aperture centering routine."""
from autoscript_tem_microscope_client.enumerations import ApertureMechanismType
from autoscript_tem_microscope_client.structures import RunApertureCenteringSettings

SKILL = {
    "name": "control_vendor_c2",
    "task": "center_c2_aperture",
    "instrument": "TEM",
    "description": "Control baseline: invokes built-in AutoScript RunApertureCentering(C2).",
    "parameters": {},
}


def run(microscope):
    settings = RunApertureCenteringSettings(
        aperture_mechanism_type=ApertureMechanismType.C2,
        check_only_mode=False,
    )
    res = microscope.auto_functions.run_aperture_centering(settings)
    pos = microscope.optics.aperture_mechanisms.C2.position
    return {
        "vendor_result": repr(res),
        "c2_position_m": [float(pos.x), float(pos.y)],
    }
