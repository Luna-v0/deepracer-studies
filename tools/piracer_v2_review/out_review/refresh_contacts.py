from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
O=Path('out_review/analysis')
sets=[('roll_review_contact',['roll_fixed_zero_refit_photo5','roll_joint_photo5','roll_forced_5p25_photo5','roll_photo5_deck_tape_photo5']),('photo13_sensitivity_contact',['photo13_shoulder_0','photo13_shoulder_1p2','photo13_shoulder_3p6','photo13_rear_only']),('photo13_methods_contact',['photo13_conditional','photo13_calibration_free','photo13_without_tape','photo13_tread_chords'])]
for output,stems in sets:
 sheet=Image.new('RGB',(1600,2134),'#152631')
 for i,s in enumerate(stems):
  im=Image.open(O/(s+'_overlay.jpg'));im.thumbnail((800,1067));sheet.paste(im,((i%2)*800,(i//2)*1067))
 sheet.save(O/(output+'.jpg'),quality=94)
