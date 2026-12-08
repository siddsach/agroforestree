"""Write a synthetic geolocated 360 panorama and three tree crowns, to run the demo without any API key.

The panorama has a coloured band at each compass direction (north red, east green, south blue, west yellow), so the
crop for a tree must show the colour of the direction the tree lies in. The third tree sits behind the north tree and
is removed by the occlusion rule.

  python examples/make_synthetic_360.py synth
  python examples/crossview_demo.py --equirect synth/panos.csv --trees synth/trees.csv --out demo_out
"""
import os
import sys

import numpy as np
from PIL import Image

out = sys.argv[1] if len(sys.argv) > 1 else "synth"
os.makedirs(out, exist_ok=True)
W, H, pano_yaw = 2048, 1024, 90.0  # the image centre column faces east
img = np.full((H, W, 3), 200, np.uint8)
for colour, heading in [((220, 40, 40), 0), ((40, 160, 40), 90), ((40, 40, 220), 180), ((220, 180, 0), 270)]:
    c = int((((heading - pano_yaw) / 360 + 0.5) % 1) * W)
    img[H // 4:3 * H // 4, max(0, c - 60):c + 60] = colour
Image.fromarray(img).save(os.path.join(out, "pano.jpg"))
with open(os.path.join(out, "panos.csv"), "w") as f:
    f.write(f"id,path,lat,lon,yaw\np1,pano.jpg,15.0,75.0,{pano_yaw}\n")
with open(os.path.join(out, "trees.csv"), "w") as f:
    f.write('id,bbox\nnorth_tree,"74.99997,15.00012,75.00003,15.00008"\n'
            'east_tree,"75.00008,15.00003,75.00012,14.99997"\n'
            'hidden_tree,"74.99997,15.00022,75.00003,15.00018"\n')
print("wrote", out)
