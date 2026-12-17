"""Control baseline: built-in AutoScript stage-Z beam-tilt autofocus."""
from autoscript_tem_microscope_client.enumerations import CameraType, FocusMethod
from autoscript_tem_microscope_client.structures import RunBeamTiltAutoFocusSettings

SKILL = {
    "name": "control_vendor_stage_z",
    "task": "eucentric_height",
    "instrument": "TEM",
    "description": "Control baseline: invokes built-in AutoScript STAGE_Z beam-tilt autofocus.",
    "parameters": {},
}


def run(microscope):
    microscope.optics.focusing.tem.focus = 0.0
    settings = RunBeamTiltAutoFocusSettings(
        camera_detector=CameraType.BM_CETA,
        focus_method=FocusMethod.STAGE_Z,
        maximum_iterations=5,
        iterate_to_defocus=0.0,
    )
    res = microscope.auto_functions.run_beam_tilt_auto_focus(settings)
    return {"vendor_result": repr(res)}
