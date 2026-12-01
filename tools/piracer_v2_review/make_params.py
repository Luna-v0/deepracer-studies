"""Promote the solved geometry into documented, conservative simulator parameters.
The .yaml is JSON syntax, a valid YAML 1.2 subset readable without dependencies
from Blender's Python. Cosmetic assembly values are explicitly separate.
"""
import json,math
from pathlib import Path
import numpy as np
from measure import deck_transform
F=json.loads(Path('out/analysis/fit.json').read_text());p=np.array(F['x'][:len(F['parameter_names'])]);v=F['values'];D={}
def add(name,value,sd,source,method,unit='mm',status='photo_fit'):
 D[name]={'value':round(float(value),4) if value is not None else None,'sd':round(float(sd),4) if sd is not None else None,'unit':unit,'source':source,'method':method,'status':status}
allp=[3,5,6,8,9,11,12]
S={'wheelbase':4,'front_track':5,'rear_track':4,'wheel_radius':1.3,'wheel_width':4,'rear_pin_x':4,'deck_bottom_z':5,'pin_rear_top_z':4,'tower_front_z':5,'tower_rear_z':5,'rail_top_z':4,'tub_width':4,'tub_bottom_z':5,'deck_offset_x':3,'deck_pitch_deg':2,'tower_span':3,'tower_front_offset':3,'tower_rear_offset':3,'hub_axial_offset':2,'shock_lower_span':5,'shock_lower_z':10,'shock_lower_offset':5}
for n,s in S.items():
 src=allp
 if n.startswith('deck'):src=[3,5,6]
 elif n.startswith(('pin','rear_pin','tower','rail','tub','hub')):src=[8,9,11,12]
 add(n,v[n],s,src,'Joint robust perspective bundle; supplied 125.8 mm pin pitch, CAD points, tape ticks and tyre silhouette supports. SD includes photo disagreement and model error.', 'deg' if n.endswith('deg') else 'mm')
add('body_pin_pitch',125.8,.2,['PiMount-Adapter-R7buggy-v2.gen.py','PiMount-Adapter-R7buggy.md'],'Caliper: 129.8 mm outer edges minus 4.0 mm pin diameter',status='caliper')
add('body_pin_diameter',4,.1,['PiMount-Adapter-R7buggy-v2.gen.py'],'Caliper constant',status='caliper')
add('body_pin_rear_height',13,.5,['PiMount-Adapter-R7buggy.md'],'Caliper; sigma conservative because original repeatability not supplied',status='caliper')
add('body_pin_front_height',15,.5,['PiMount-Adapter-R7buggy.md'],'Caliper; sigma conservative because original repeatability not supplied',status='caliper')
add('wheel_diameter',2*v['wheel_radius'],2.6,allp,'Twice fitted envelope radius, including pin tread')
add('overall_width',max(v['front_track'],v['rear_track'])+v['wheel_width'],6,allp,'Track is tyre centre-plane spacing; width = max track + tyre width at neutral steering')
add('bare_chassis_length',v['wheelbase']+2*v['wheel_radius'],5,allp,'Tyre envelope, excluding the elevated front camera upright')
verts=[]
for name in ['PiMount-Adapter-R7buggy-v2','PiMount v1.3-Plate-NoLegs','PiMount v1.3-Front','PiMount v1.3-Back']:
 a=np.load('out/analysis/'+name+'.npy').copy()
 if 'Adapter' in name:a[:,1]-=62.9;a[:,2]-=4
 elif 'Plate' in name:a[:,2]-=12
 verts.append(deck_transform(a,p))
vert=np.concatenate(verts);front=vert[:,0].max();rear=min(vert[:,0].min(),-v['wheel_radius'])
add('overall_length',front-rear,6,[3,5,6,8,9],'Union of transformed exact CAD and fitted tyre envelope; neutral steering')
add('overall_height',vert[:,2].max(),6,[3,6],'Highest point of transformed upright STL; electronics sit below it')
add('ground_clearance',v['tub_bottom_z'],5,[11,12],'Lowest tub underside from two visible side-wall edges; excludes tyres, flat table assumption')
add('tub_wall_height',v['rail_top_z']-v['tub_bottom_z'],6,[8,9,11,12],'Rail top minus underside; moulded local details simplified')
add('tub_front_corner_x',130.5,3,[8,9],'Back-projection at fitted rail plane: front side corners span 128.2–132.7 mm; unequal side shape retained')
add('tub_rear_corner_x',28,2,[8,9],'Back-projection at fitted rail plane: rear side corners 27.1–29.3 mm')
add('tub_overall_length',119,8,[8,9,11,12],'Approximate tapered tub outline extends x=22 to 141; central end shape partly obscured',status='photo_estimate')
add('tub_floor_thickness',3,1,[],'Unseen underside; modelling assumption',status='guess')
add('tub_sidewall_thickness',2.5,1,[11,12],'Illustrative moulded wall, not measurable sharply',status='guess')
add('adapter_length',196.8,.4,['PiMount-Adapter-R7buggy-v2.stl',3,6],'Exact STL bounds; SD allows print dimensional error',status='CAD')
add('adapter_width',60,.3,['PiMount-Adapter-R7buggy-v2.stl',3,6],'Exact STL bounds; design width was an estimate but supplied mesh is metric',status='CAD')
add('adapter_thickness',4,.2,['PiMount-Adapter-R7buggy-v2.gen.py'],'Exact design thickness, print allowance',status='CAD')
add('adapter_bore_diameter_drawn',6.6,.3,['PiMount-Adapter-R7buggy-v2.gen.py'],'4.3 + 0.3 compensation + 2.0 slack; NOT the 4 mm pin',status='CAD')
add('adapter_socket_drop',6,1,['PiMount-Adapter-R7buggy-v2.gen.py'],'CAD value tagged ESTIMATE by original author',status='CAD_estimate')
add('plate_length',110,.3,['PiMount v1.3-Plate-NoLegs.stl',3,6],'Exact longitudinal bounds',status='CAD')
add('plate_width',107.5,.3,['PiMount v1.3-Plate-NoLegs.stl',3,6],'Exact transverse bounds',status='CAD')
add('plate_thickness',4,.2,['PiMount v1.3-Plate-NoLegs.stl'],'Exact STL thickness',status='CAD')
plate_top=deck_transform([0,0,4],p)[2]
add('plate_top_z',plate_top,5,[3,5,6],'Adapter datum + 8 mm stack, including fitted deck tilt')
add('plate_above_rail',plate_top-v['rail_top_z'],7,[3,5,6,8,9,11,12],'Vertical separation of plate top at its centre and tub rail top')
add('plate_above_tub_underside',plate_top-v['tub_bottom_z'],7,[3,6,11,12],'Plate top at centre minus chassis underside')
add('upright_footprint_length',116.0985,.3,['PiMount v1.3-Front.stl',3,6],'Local XY bounding footprint; includes forward projection, not only attachment pads',status='CAD')
add('upright_footprint_width',54,.3,['PiMount v1.3-Front.stl',3,6],'Local transverse bounding footprint',status='CAD')
add('upright_height',81.5098,.3,['PiMount v1.3-Front.stl',3,6],'Local max Z minus min Z before fitted deck tilt',status='CAD')
add('upright_attachment_length',14.95,.5,['PiMount v1.3-Front.stl'],'Base planar attachment region y=39..53.95; footprint above includes overhang',status='CAD')
# Camera opening centre on front face: (0,149.5,63). Lens centre 4 mm in front
# along normal, a placeholder until the mounted lens is photographed.
pitch=15-v['deck_pitch_deg'];a=math.radians(pitch);ap=deck_transform([0,149.5,63],p);cam=ap+4*np.array([math.cos(a),0,-math.sin(a)])
for axis,value,sd in zip('xyz',cam,[8,3,8]):add('camera_'+axis,value,sd,['PiMount v1.3-Front.stl',3,6],'Independent CAD aperture pose + guessed 4 mm optical-centre protrusion. Camera is absent in photos.',status='CAD_plus_guess')
add('camera_pitch_deg',pitch,8,['PiMount v1.3-Front.stl',3,6],'CAD front-plane normal is 15 deg downward, corrected for fitted deck tilt. Installed module/lens not observed.','deg','CAD_plus_guess')
add('camera_roll_deg',0,3,[],'Unobserved mounted camera; centred mounting assumption','deg','guess')
add('camera_yaw_deg',0,3,[],'Unobserved mounted camera; centred mounting assumption','deg','guess')
for name,val,sd,url in [('pi_pcb_length',85,.2,'https://datasheets.raspberrypi.com/rpi4/raspberry-pi-4-mechanical-drawing.pdf'),('pi_pcb_width',56,.2,'https://datasheets.raspberrypi.com/rpi4/raspberry-pi-4-mechanical-drawing.pdf'),('pi_pcb_thickness',1.6,.2,'nominal FR4 assumption'),('pi_hole_pitch_x',58,.2,'Raspberry Pi 4 nominal mechanical layout'),('pi_hole_pitch_y',49,.2,'Raspberry Pi 4 nominal mechanical layout'),('hat_pcb_length',65,.5,'https://www.waveshare.com/wiki/Servo_Driver_HAT'),('hat_pcb_width',56.5,.5,'https://www.waveshare.com/wiki/Servo_Driver_HAT'),('hat_pcb_thickness',1.6,.2,'nominal FR4 assumption'),('camera_board_width',25,.5,'Raspberry Pi Camera Module 2 nominal PCB'),('camera_board_height',24,.5,'Raspberry Pi Camera Module 2 nominal PCB'),('camera_board_thickness',1.6,.2,'nominal FR4 assumption')]:
 add(name,val,sd,[url],'Nominal public dimensions from standard board knowledge, NOT fetched or verified online (offline brief). Actual camera variant unspecified.',status='nominal_unverified')
add('pi_standoff_height',8,3,[],'Assembly placement assumption; electronics absent',status='guess')
add('hat_stack_height',22,5,['inputs/docs/raspberry_pi.md'],'Extended GPIO header to clear cooling hardware; illustrative placement',status='guess')
for axis,val,sd in [('x',-13,15),('y',0,10),('z',plate_top+24,15)]:add('tail_led_'+axis,val,sd,[],'Not photographed; estimated marker at rear bracket',status='guess')
add('mass',None,None,[],'Placeholder: weigh completed vehicle','kg','unmeasured')
add('steering_lock',None,None,[],'Placeholder: measure inner and outer wheel lock, not servo command range','deg','unmeasured')
assembly={
 'motor_diameter':(36,4),'motor_length':(50,7),'motor_x':(55,10),'motor_y':(-22,6),'motor_z':(v['tub_bottom_z']+21,7),
 'battery_length':(64,10),'battery_width':(29,6),'battery_height':(20,6),'battery_x':(66,10),'battery_y':(22,6),'battery_z':(v['tub_bottom_z']+13,7),
 'esc_length':(30,8),'esc_width':(27,6),'esc_height':(15,6),'esc_x':(113,10),'esc_y':(20,8),'esc_z':(v['tub_bottom_z']+10.5,7),
 'servo_length':(27,6),'servo_width':(14,5),'servo_height':(22,6),'servo_x':(115,10),'servo_y':(-23,8),'servo_z':(v['tub_bottom_z']+14,7),
 'rim_outer_radius':(21,2),'tyre_pin_height':(1.8,.7),'spring_wire_diameter':(1,0.4),'shock_body_diameter':(8,2),
 'shock_spring_diameter':(12,2),'arm_thickness':(3,1),'gearbox_length':(30,5),'gearbox_width':(24,5),'gearbox_height':(25,5)}
A={n:{'value':val,'sd':sd,'unit':'mm','source':[8,9,11,12,14,15,16],'method':'Illustrative photo interpretation / typical hardware size; does not enter the geometric fit','status':'illustrative_estimate'} for n,(val,sd) in assembly.items()}
P={'schema_version':1,'units':'mm unless stated','frame':{'origin':'base_link: rear axle centre projected onto ground','axes':'x forward; y left; z up','track_definition':'distance between tyre centre planes at neutral steering','pitch_sign':'positive camera pitch points optical axis downward','CAD_to_vehicle':'X=CAD_Y; Y=-CAD_X; Z=CAD_Z; + fitted deck pose'},'uncertainty_note':'sd is a conservative engineering 1-sigma, not guaranteed statistical coverage. Shared-fit covariance is archived separately; occlusion, non-rigid tyres and photo disagreements dominate. Unseen quantities are guesses.','dimensions':D,'fit_parameters':{k:val for k,val in v.items() if k not in ['tub_front_x','tub_rear_x']},'assembly_illustrative':A,'cad':{'adapter':'inputs/pimount_cad/PiMount-Adapter-R7buggy-v2.stl','plate':'inputs/pimount_cad/PiMount v1.3-Plate-NoLegs.stl','front':'inputs/pimount_cad/PiMount v1.3-Front.stl','back':'inputs/pimount_cad/PiMount v1.3-Back.stl','scale_mm_to_m':.001},'phone_camera':{'focal_analysis_px':v['focal_px'],'sd_px':85,'analysis_long_edge_px':1600,'focal_native_px':v['focal_px']*5.78,'native_long_edge_px':9248,'principal_point':'image centre fixed','radial_k1':0,'method':'Fitted shared focal length. Free k1=0.0316 +/- 0.053 was not identifiable; retained zero-distortion model.'},'simulator':{'wheelbase_m':v['wheelbase']/1000,'front_track_m':v['front_track']/1000,'rear_track_m':v['rear_track']/1000,'wheel_radius_m':v['wheel_radius']/1000,'wheel_width_m':v['wheel_width']/1000,'camera_position_m':(cam/1000).tolist(),'camera_pitch_deg':pitch,'camera_pitch_rad':a,'mass_kg':None,'steering_lock_deg':None,'collision_stl_units':'metres; STL itself is unitless; do not auto-rescale as mm','visual_glb_units':'metres; glTF uses Y-up, importer converts Blender Z-up'},'wiring':{'PWM0':'ESC signal + ground; red power conductor removed','PWM1':'steering signal, power, ground','PWM2':'tail LED red channel','PWM3':'tail LED green channel','PWM4':'tail LED blue channel','VIN':'battery 3-pin balance lead: red + black only; middle cell wire not connected','battery_main':'2-pin main lead to ESC','motor':'ESC to brushed motor, orange and black','CSI':'Pi CSI connector to camera, white ribbon with blue stiffeners'},'render':{'engine':'CYCLES','device':'CPU','threads':8,'samples':40,'stage_lens_mm':50,'stage_resolution':[1440,1200]}}
Path('piracer_params.yaml').write_text(json.dumps(P,indent=2)+'\n');Path('out/piracer_params.yaml').write_text(json.dumps(P,indent=2)+'\n')
Path('out/simulator_params.yaml').write_text(json.dumps(P['simulator'],indent=2)+'\n')
print(json.dumps(P['simulator'],indent=2))
