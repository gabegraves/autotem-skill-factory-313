# C2 observable sweep `c2_observable_sweep_20261215T220434Z`

- Wall: **62.2s** / budget 600s
- Engine: `python` · seeds [1, 2] · git `03c5372`
- Min sweep scale: 2.0e-05 m
- Caveat: smoke seeds only — preliminary evidence.

## Hypothesis board
- **H1** (mixed_or_inconclusive): [{'seed': '1', 'supported': False}, {'seed': '2', 'supported': True}]
- **H2** (supported): [{'seed': '1', 'supported': True}, {'seed': '2', 'supported': True}]
- **H3** (supported): [{'seed': '1', 'supported': True}, {'seed': '2', 'supported': True}]
- **H4** (supported): [{'seed': '1', 'supported': True}, {'seed': '2', 'supported': True}]

## Cross-seed feature consensus
```json
{
  "actionable_both": [
    "asymmetry_hi",
    "mean_hi",
    "mean_lo",
    "saturated_frac_hi",
    "wobble_px"
  ],
  "actionable_any": [
    "asymmetry_hi",
    "asymmetry_lo",
    "centroid_mid_y",
    "contrast_lo",
    "illuminated_frac_lo",
    "mean_hi",
    "mean_lo",
    "saturated_frac_hi",
    "wobble_px"
  ],
  "correlative_both": [
    "mean_lo",
    "wobble_px"
  ],
  "correlative_any": [
    "asymmetry_lo",
    "centroid_mid_y",
    "contrast_lo",
    "illuminated_frac_hi",
    "illuminated_frac_lo",
    "mean_lo",
    "saturated_frac_hi",
    "wobble_px"
  ],
  "caveat": "Two smoke seeds only \u2014 preliminary, not generalizable proof."
}
```

## Seed 1
- c2Aperture range [0.3809956821627322, 3.5575600468891984] start=0.5505067490929213 origin=0.3809956821627322
- repeatability: {'n_ref': 7, 'c2Aperture_std': 0.0, 'c2Aperture_range': 0.0, 'wobble_px_std': 0.1354201412946625, 'wobble_px_range': 0.39628043663607215}
- H1–H4: {'H1': {'claim': 'API (0,0) is not the c2Aperture minimum on the swept range', 'supported': False, 'detail': {'best_label': 'api_origin', 'best_c2Aperture': 0.3809956821627322, 'origin_c2Aperture': 0.3809956821627322}}, 'H2': {'claim': 'Intensity-pair wobble minimum ≠ grader minimum on swept range', 'supported': True, 'detail': {'wobble_min_label': 'radial_k2', 'wobble_min_px': 0.6787855559593802, 'wobble_min_c2Aperture': 1.5746890435922791, 'error_min_label': 'api_origin', 'error_min_c2Aperture': 0.3809956821627322}}, 'H3': {'claim': "At least one permitted feature correlates with c2Aperture on this seed's sweep", 'supported': True, 'correlative_features': ['wobble_px', 'mean_lo', 'contrast_lo', 'saturated_frac_hi', 'asymmetry_lo'], 'actionable_directional_features': ['wobble_px', 'mean_lo', 'mean_hi', 'saturated_frac_hi', 'asymmetry_hi']}, 'H4': {'claim': 'beam_shift changes image centroids/wobble without fixing c2Aperture', 'supported': True, 'detail': {'c2Aperture_range': 0.0, 'wobble_px_range': 135.6073649886929}}}

## Seed 2
- c2Aperture range [0.4086375031360305, 3.2269049959109113] start=1.2578930890677602 origin=0.634890480170077
- repeatability: {'n_ref': 7, 'c2Aperture_std': 0.0, 'c2Aperture_range': 0.0, 'wobble_px_std': 0.15840824342175772, 'wobble_px_range': 0.4244422765540321}
- H1–H4: {'H1': {'claim': 'API (0,0) is not the c2Aperture minimum on the swept range', 'supported': True, 'detail': {'best_label': 'radial_k1', 'best_c2Aperture': 0.4086375031360305, 'origin_c2Aperture': 0.634890480170077}}, 'H2': {'claim': 'Intensity-pair wobble minimum ≠ grader minimum on swept range', 'supported': True, 'detail': {'wobble_min_label': 'ortho_k2', 'wobble_min_px': 0.1656835688249724, 'wobble_min_c2Aperture': 1.7306974448379024, 'error_min_label': 'radial_k1', 'error_min_c2Aperture': 0.4086375031360305}}, 'H3': {'claim': "At least one permitted feature correlates with c2Aperture on this seed's sweep", 'supported': True, 'correlative_features': ['wobble_px', 'mean_lo', 'illuminated_frac_lo', 'illuminated_frac_hi', 'centroid_mid_y'], 'actionable_directional_features': ['wobble_px', 'mean_lo', 'mean_hi', 'contrast_lo', 'saturated_frac_hi', 'illuminated_frac_lo', 'asymmetry_lo', 'asymmetry_hi', 'centroid_mid_y']}, 'H4': {'claim': 'beam_shift changes image centroids/wobble without fixing c2Aperture', 'supported': True, 'detail': {'c2Aperture_range': 0.0, 'wobble_px_range': 16.84700167290353}}}

## Figures
- `seed1_c2Aperture_vs_radial.png`
- `seed1_wobble_px_vs_radial.png`
- `seed1_wobble_px_vs_c2Aperture.png`
- `seed1_illuminated_frac_hi_vs_radial.png`
- `seed1_illuminated_frac_hi_vs_c2Aperture.png`
- `seed1_contrast_hi_vs_radial.png`
- `seed1_contrast_hi_vs_c2Aperture.png`
- `seed1_asymmetry_hi_vs_radial.png`
- `seed1_asymmetry_hi_vs_c2Aperture.png`
- `seed2_c2Aperture_vs_radial.png`
- `seed2_wobble_px_vs_radial.png`
- `seed2_wobble_px_vs_c2Aperture.png`
- `seed2_illuminated_frac_hi_vs_radial.png`
- `seed2_illuminated_frac_hi_vs_c2Aperture.png`
- `seed2_contrast_hi_vs_radial.png`
- `seed2_contrast_hi_vs_c2Aperture.png`
- `seed2_asymmetry_hi_vs_radial.png`
- `seed2_asymmetry_hi_vs_c2Aperture.png`
