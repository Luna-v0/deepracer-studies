import json, numpy as np
from pathlib import Path
O=Path('out_review/analysis');a=json.load(open(O/'original_objects.json'));b=json.load(open(O/'merged_objects.json'));raw=json.load(open(O/'object_diff.json'))
lines=['# Saved-scene object changes','', 'Compared evaluated world-space vertices and transforms in out/piracer.blend and the copied merged scene. Positions below are bounding-box centres, sizes are world-axis bounding extents (not local dimensions); millimetres. A 0.001 mm reporting threshold removes float noise. Renamed/replaced objects appear in the added/removed inventories.','','| Object | Group | Centre delta XYZ (mm) | Extent delta XYZ (mm) |','|---|---|---|---|']
rows=[];tiny=[]
for item in raw['changed']:
 n=item['name'];x,y=a[n],b[n]
 if 'min_mm' in x and 'min_mm' in y:
  dc=(np.array(y['max_mm'])+y['min_mm']-np.array(x['max_mm'])-x['min_mm'])/2
  ds=np.array(y['max_mm'])-y['min_mm']-np.array(x['max_mm'])+x['min_mm']
 else:dc=np.array(item['centre_delta_mm']);ds=np.array(item['size_delta_mm'])
 if max(abs(dc).max(),abs(ds).max())<.001:tiny.append(n);continue
 rows.append({'name':n,'group':y['group'],'bbox_centre_delta_mm':dc.tolist(),'world_extent_delta_mm':ds.tolist()})
 fmt=lambda v:', '.join(f'{z:+.3f}' for z in v)
 lines.append(f'| {n} | {y["group"]} | {fmt(dc)} | {fmt(ds)} |')
lines+=['','## Geometry hashes changed but bounds unchanged within 0.001 mm','',', '.join(tiny),'','## Removed/replaced objects','']+['- '+n for n in raw['removed']]+['','## Added/replacement objects','']+['- '+n for n in raw['added']]
(O/'object_changes.md').write_text('\n'.join(lines)+'\n');(O/'object_changes_geometric.json').write_text(json.dumps(rows,indent=2))
print('significant common bounds changes',len(rows),'tiny or internal mesh changes',len(tiny));print('core significant',[(r['name'],r['world_extent_delta_mm']) for r in rows if r['group'] not in ['pi','hat','tail','wiring','collision','']])
