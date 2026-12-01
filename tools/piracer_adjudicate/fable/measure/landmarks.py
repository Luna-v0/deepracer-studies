"""3D landmarks of the deck assembly in the adapter-bar frame (mm), measured on the CAD meshes (see report)."""
import numpy as np

# Plate top face z=8. Window: centre (7.65, 85.75), 44.9 x 21.4. Slots: (-42.5, 85.4) 7.4x22.3, (+-35.0, 34.0) 6.9x26.9.
# Screw holes (6): (0,112.57), (+-20.25,107.23), (0,13.24), (+-20.25,18.58); heads sit on the 3 mm bracket feet (z~11..12.5).
# Upright (Front bracket): top edge (+-27, 215.33, 89.51); lens hole centre on the front face (0, 212.46, 67.0), 8.9 mm.
# Back bracket: box top z=30 (x +-16, y -18.6..1.4), shoulders z=25 (x +-27).
LANDMARKS = {
    "up_top_L": (-27.0, 215.33, 89.51),
    "up_top_R": (27.0, 215.33, 89.51),
    "lens": (0.0, 212.46, 67.0),
    "camhole_TL": (-10.5, 215.85, 78.9), "camhole_TR": (10.5, 215.85, 78.9),
    "camhole_BL": (-10.5, 212.43, 66.9), "camhole_BR": (10.5, 212.43, 66.9),
    "win_TL": (7.65 - 22.45, 85.75 + 10.7, 8.0), "win_TR": (7.65 + 22.45, 85.75 + 10.7, 8.0),
    "win_BL": (7.65 - 22.45, 85.75 - 10.7, 8.0), "win_BR": (7.65 + 22.45, 85.75 - 10.7, 8.0),
    "scr_fL": (-20.25, 107.23, 12.0), "scr_fC": (0.0, 112.57, 12.0), "scr_fR": (20.25, 107.23, 12.0),
    "scr_bL": (-20.25, 18.58, 12.0), "scr_bC": (0.0, 13.24, 12.0), "scr_bR": (20.25, 18.58, 12.0),
    "slot_L": (-42.5, 85.4, 8.0), "slot_bL": (-35.04, 34.03, 8.0), "slot_bR": (34.96, 34.04, 8.0),
    "hole_pi1": (-42.8, 107.9, 8.0), "hole_pi2": (-42.8, 58.9, 8.0), "hole_pi3": (15.21, 58.9, 8.0),
    "plate_TL": (-53.75, 117.9, 8.0), "plate_TR": (53.75, 117.9, 8.0),
    "plate_BL": (-53.75, 7.9, 8.0), "plate_BR": (53.75, 7.9, 8.0),
    "back_top_rL": (-16.0, -18.6, 30.0), "back_top_rR": (16.0, -18.6, 30.0),
    "back_top_fL": (-16.0, 1.4, 30.0), "back_top_fR": (16.0, 1.4, 30.0),
    "back_sh_rL": (-27.0, -18.6, 25.0), "back_sh_rR": (27.0, -18.6, 25.0),
    "back_sh_fL": (-27.0, 1.4, 25.0), "back_sh_fR": (27.0, 1.4, 25.0),
}


def xyz(names):
    return np.array([LANDMARKS[n] for n in names], float)
