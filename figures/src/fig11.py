import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
R="/home/claude/runs/t3_005005/20261211_005005/"
fig,axs=plt.subplots(1,2,figsize=(10.4,4.0),dpi=200)
for ax,(f,t) in zip(axs,[("d10.0_i000mA_001.png","(a) 10 % duty, no load"),("d89.6_i500mA_043.png","(b) 90 % duty, 500 mA")]):
    im=mpimg.imread(R+f)[33:575, 0:800]
    ax.imshow(im,interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(t,loc="left",fontsize=11,color="#191919")
fig.tight_layout(pad=0.4)
fig.savefig("/home/claude/chips_lab_testing_t5/figures/report/fig11_scope_extremes.png")
