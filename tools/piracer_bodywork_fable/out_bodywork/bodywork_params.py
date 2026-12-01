"""PiRacer protective bodywork: every design constant, tagged like the adapter generator.
Tags: MEASURED (caliper on the real car, via the model yaml), CAD (from the PiMount/adapter CAD), PHOTO_FIT (model's photo fit),
ESTIMATE (engineering estimate), GUESS (unsourced), RULE (a design choice/brief requirement), DERIVED (computed from model objects at
build time: see build_bodywork.derive_keepouts()).
Frames: vehicle frame = model frame (base_link, x fwd, y left, z up, mm). Body frame B = plate top centre, X fwd, Y left, Z up, mm.
"""

# ---------------- brief / rules -----------------------------------------------------------------------------------------
CLEAR_FRONT_SIDE = 5.0        # RULE (brief): impactor-to-fragile min distance, front/rear/side, after deflection
CLEAR_ROOF = 10.0             # RULE (brief): same from the roof
NOZZLE = 0.4                  # RULE (brief)
LAYER = 0.2                   # RULE (brief)
WALL = 1.6                    # RULE: hull side walls = 4 perimeters of 0.4 (brief minimum); slotted, inboard of the tyres
WALL_ROOF = 2.0               # RULE: roof and rear wall (rollover / rear hits), stiffened by the skid ribs and the slot lattice
WALL_LOADED = 2.4             # RULE: front wall (mouth lips take the sphere), foot flange, bosses (>= 2.4 where loaded)
BUMPER_INFILL = 0.45          # ESTIMATE: bars printed in TPU with 2 perimeters + 15 % gyroid (PETG crush version similar): mass = 0.45 x solid
MIN_FEATURE = 1.2             # RULE
SLIP = 0.2                    # RULE: +0.2 on slip fits
MAX_OVERHANG_DEG = 55.0       # RULE
BED = 180.0                   # RULE: every part fits 180^3
MASS_TARGET_G = 120.0         # RULE
GROUND_CLEARANCE_MIN = 22.0   # RULE
DENSITY = {"PETG": 1.27, "PLA": 1.24, "TPU": 1.21}   # ESTIMATE: g/cm3, filament vendor typical values

# ---------------- camera / FOV ----------------------------------------------------------------------------------------------
FOV_H_DEG = 120.0             # GUESS (brief fallback: no FOV in model/docs; CM2 is 62 x 49, CM3 wide 102 x 67: this is the widest plausible)
FOV_V_DEG = 80.0              # GUESS (brief fallback)
FOV_MARGIN_DEG = 5.0          # RULE (brief)
CAMERA_PITCH_DEG = None       # DERIVED from the camera board normal in the model (yaml: 15.97 CAD_plus_guess, fable 15.9)

# ---------------- impactors ---------------------------------------------------------------------------------------------------
SPHERE_D = 40.0               # RULE (brief): cone/post
EDGE_D = 15.0                 # RULE (brief): wall lip, modelled as an infinitely long cylinder
WALL_YAWS_DEG = (0, 15, 30, 45, 60, 75, 90)   # RULE: flat wall at 0..45 deg to travel (+ the pure side scrape at 90)
ROOF_TILTS_DEG = (0, 15, 30, 45)              # RULE: car on its roof, resting plane tilted in pitch or roll
DEFLECTION_HULL = 1.0         # ESTIMATE: rigid box-section PETG hull (2-2.4 mm walls) under a hand-force impactor: < 1 mm; the deck's 2 mm pin
                              #           slack moves the camera and the hull together so it does not enter the relative clearance
DEFLECTION_BUMPER = 5.0       # ESTIMATE: stated crush of the bumper bars: the two 2 mm crush slots close (4 mm) + ~1 mm rib buckling (PETG);
                              #           a 95A TPU bar of the same depth compresses about the same before going solid
SWEEP_GRID = 4.0              # RULE: lateral grid pitch of the sphere/edge sweeps (mm)
SURFACE_SAMPLE_MM = 2.0       # RULE: surface point-cloud spacing for the checks

# ---------------- standoffs from the protected objects ----------------------------------------------------------------------
STANDOFF_SIDE = 8.0           # RULE: minimum hull inner face to the stack's rigid parts (side); the plate edge + FOOT_GAP governs in practice (14.6 to the ports)
STANDOFF_REAR = 21.0          # RULE: rear wall inner face behind the USB-C/HDMI faces; 21 closes the gap to the rear bracket to < 15 mm so a wall-lip edge
                              #       cannot drop between them onto the plate (first sweep found 7.6 mm that way), and gives the plugs room
STANDOFF_ROOF = 14.0          # RULE: roof inner face above the stack's rigid top (jumper housings)
CABLE_LOOP_CLEAR = 3.0        # RULE: roof inner face above the modelled cable service loops (they are soft and can be dressed down)
NOSE_ROOF_CLEAR = 5.0         # RULE: nose roof inner above the front bracket upright's top
NOSE_WALL_GAP = 2.0           # RULE: nose wall inner face to the front bracket upright's side (y +-27 CAD)
FRONT_WALL_AHEAD_OF_LENS = 11.0   # RULE (analytic optimum, LOG step 3): front wall OUTER face ahead of the lens front
BUMPER_PROUD = 12.0           # RULE: bumper bars ahead of the front wall (12 so that a 60-deg-from-above sphere on the crushed upper bar stays 10 mm off the lens)
BUMPER_H_LOWER = 11.0         # RULE: lower bar height (must stay under the cone bottom at its proud face)
BUMPER_H_UPPER = 19.0         # RULE: upper bar height
BUMPER_SCREW_Y = 12.0         # RULE: +-Y of the bar screws / front-wall bosses (12: clear of the nose-roof skid ribs at |Y| 21..25; at 18 the
                              #       upper bosses overlapped the ribs and the union left non-manifold faces in the NOSE mesh)
NOSE_BOTTOM_Z = 4.0           # RULE (B): nose side walls' lower edge above the plate top (adapter bar end top is at B -3.3, tyres at bump B -5.7)
MID_BOTTOM_Z = -2.7           # RULE (B): mid-section wall lower edge (tyre top at 15 mm bump + 25 deg lock is B -5.7 in the astra set)
TAPER_START_X = 60.0          # RULE (B): plan taper from the cage width to the nose width starts here (plate front edge is X 55)
TAPER_END_X = 135.0           # RULE (B): and ends here (upright rear face is X 140.7)
ROOF_RAMP_X = 35.0            # RULE: the nose roof rises from the cage roof to the nose roof over this length, ending at TAPER_END_X
SPLIT_X = 100.0               # RULE (B): cage / nose split plane (cage 123 mm, nose 77+10 mm: both under 180)
TONGUE_L = 10.0               # RULE: nose tongue inside the cage front
WHEEL_BUMP = 15.0             # GUESS: front suspension bump travel (shock piston shows 18 mm; stroke ~12-15)
WHEEL_DROOP = 10.0            # GUESS: droop
STEERING_LOCK_DEG = 25.0      # GUESS (yaml placeholder, by-eye photo read, sd 8)
WHEEL_ARCH_MARGIN = 3.0       # RULE: wall lower edge above the swept tyre envelope over the wheel zone

# ---------------- clamp to the PiMount plate ---------------------------------------------------------------------------------
PLATE_T = 4.0                 # CAD: PiMount plate thickness (yaml plate_thickness, sd 0.2)
PLATE_W = 107.5               # CAD: plate width across the car (yaml plate_width)
PLATE_L = 110.0               # CAD: plate length along the car
FLANGE_IN = 6.0               # RULE: foot flange reach inboard from the wall inner face = 3 mm of overlap onto the plate edge (FLANGE_IN - FOOT_GAP);
                              #       leaves 4.5 mm of the plate strip beside the HAT for the flat ESC lead the model routes there
FOOT_GAP = 3.0                # RULE: hull inner face outboard of the plate edge (HAT PCB edge 46.3 -> wall outer face 12 mm: a sphere grazing the
                              #       outside of the left wall stays > 10 mm (roof rule) from the HAT after the 1 mm hull deflection)
KEEPER_T = 2.4                # RULE: keeper strip thickness under the plate edge (loaded-wall minimum)
KEEPER_W = 18.0               # RULE: keeper width: 6 under the plate + the screw land outboard (screw axis at W_out + BOSS_OUT/2)
KEEPER_L = 40.0               # RULE
KEEPER_LIP_SIDES = ("L",)     # RULE: the lip is only needed on the left (the Pi standoff near the plate edge is on the left; the right-hand
                              #       standoffs sit 15 mm inboard); saves 1 g
KEEPER_LIP = 5.0              # RULE: downward lip on the keeper's outer edge (L-section): stops a 40 mm sphere coming under the plate edge at
                              #       Pi-standoff height (roll-4 sweep found 4.7 mm through the plate without it) and stiffens the strip
KEEPER_SCREW_PITCH = 28.0     # RULE
KEEPER_X = {"L": (-36.0, 4.0), "R": (10.0, 50.0)}    # RULE (B): screw spans, staggered (clamp base -36..50); the left one sits behind the SD notch
KEEPER_EXTEND = {"L": (-36.0, 50.0), "R": (10.0, 50.0)}   # RULE (B): strip + lip extent: the left strip runs forward under the Pi-standoff corner so a
                              #       40 mm sphere coming under the rolled (+4 deg) plate edge is stopped by the lip (roll-4 sweep: 4.0 mm without it)
BOSS_W = 10.0                 # RULE: screw boss width along X
BOSS_OUT = 6.5                # RULE: boss protrudes outboard of the wall
BOSS_H = 12.0                 # RULE

# ---------------- fasteners ----------------------------------------------------------------------------------------------------
M3_INSERT_HOLE = 4.0          # ESTIMATE: hole for an M3 x 5.7 (OD 4.6) heat-set insert (vendor: 4.0 drill); the user's printer prints holes 0.3 small
M3_INSERT_DEPTH = 6.5         # RULE
M3_CLEAR = 3.4                # RULE: M3 clearance (3.4 + 0.3 print shrink -> ~3.1-3.4 printed; ream if tight)
M3_HEAD_D = 6.0               # RULE: socket cap head (5.5 nominal) counterbore
PRINT_HOLE_COMP = 0.3         # MEASURED (adapter notes): the user's printer prints round holes ~0.3 small

# ---------------- openings ---------------------------------------------------------------------------------------------------
VENT_SLOT_W = 9.0             # RULE: a 40 mm sphere intrudes 0.5 mm through 9 mm; a 15 mm edge cannot enter
VENT_SLOT_L = 28.0            # RULE
VENT_BAR = 2.5                # RULE: lattice bars (>= 1.2 min feature; 2.5 x 1.6..2.0 section)
PORT_WINDOW_MARGIN = 1.5      # RULE: around the USB/RJ45 stack and the rear-edge connectors
USB_C_SLOT_H = 13.0           # RULE: rear slot for USB-C / micro-HDMI / audio plugs (overmolds ~7 x 12)
SD_WINDOW = (15.0, 45.0, 8.0)     # RULE (B): left-foot notch X from, X to, height above the plate top: SD card access (tweezers); 8 mm = sphere intrudes 0.4
CABLE_DRESS_IN = 11.0         # RULE: in the "dressed" check set, cables/ribbon are assumed dressed at least this far inside the hull walls/roof
                              #       (= the roof clearance rule: a sphere grazing the outside of a 1.6 mm wall is 10 mm from anything 8.4 mm inside)
JUMPER_SLOT = (0.0, 30.0, 38.0, 62.0)   # RULE (B): rear-wall slot for the tail-LED jumpers: Y from, Y to, Z from, Z to
ROOF_RIB_H = 2.0              # RULE: longitudinal skid ribs on the roof (the wear surface in a rollover)
ROOF_RIB_W = 4.0              # RULE
ROOF_RIB_Y = 40.0             # (unused since the cage roof is the bed face when printed roof-down; ribs stay on the nose roof only)
ROOF_VENT_HALF_W = 46.0       # RULE: roof slot columns span |Y| <= this on the cage roof
TAPER_VENT = True             # RULE: vertical slots in the tapered mid-section walls too (they were the heaviest solid panels)
NOSE_ROOF_VENT = True         # RULE: slots in the nose roof (above the bracket upright: a hard part; the camera board is 14 mm below)

# ---------------- rendering -----------------------------------------------------------------------------------------------
RENDER_SAMPLES = 48           # RULE: CPU Cycles, low sample
RENDER_RES = (1280, 960)
