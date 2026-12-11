import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
M="/home/claude/work/pcbdocx/x/word/media/"
sch_t=Image.open(M+"image7.png").convert("RGB").crop((318,62,1440,912))
sch_c=Image.open(M+"image2.png").convert("RGB").crop((290,46,1433,950))
old=Image.open("/home/claude/chips_lab_testing_t5/figures/report/fig6_boards.png").convert("RGB")
pcb_t=old.crop((48,14,1080,774))
pcb_c=old.crop((1266,14,2090,774))
fig,axs=plt.subplots(2,2,figsize=(10.4,8.0),dpi=200,gridspec_kw={"height_ratios":[1.12,1]})
for ax,im,t in zip(axs.flat,[sch_t,sch_c,pcb_t,pcb_c],
    ["(a) Test board schematic (top sheet)","(b) Carrier board schematic","(c) Test board layout","(d) Carrier board layout"]):
    ax.imshow(im,interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color("#bbbbbb")
    ax.set_title(t,loc="left",fontsize=11,color="#191919")
fig.tight_layout(pad=0.6)
fig.savefig("/home/claude/chips_lab_testing_t5/figures/report/fig6_boards_sch.png")
