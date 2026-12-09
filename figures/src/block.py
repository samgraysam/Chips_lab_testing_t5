import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9})
fig,ax=plt.subplots(figsize=(9,5.3))
ax.set_xlim(-0.2,12.1); ax.set_ylim(-0.55,6.75); ax.axis("off")
CHIP="#e8f0fb"; BOARD="#efefef"; WARN="#fde9e7"; SEL="#fff6d5"
def box(x0,y0,x1,y1,txt,fc,bold=None,ls="-"):
    ax.add_patch(FancyBboxPatch((x0,y0),x1-x0,y1-y0,boxstyle="round,pad=0.02,rounding_size=0.12",fc=fc,ec="#333",lw=1.1,ls=ls))
    lines=txt.split("\n")
    ax.text((x0+x1)/2,(y0+y1)/2,"\n".join(lines),ha="center",va="center",linespacing=1.25)
def arrow(pts,label=None,lpos=None,ls="-",ha="center",va="bottom",both=False):
    xs=[p[0] for p in pts]; ys=[p[1] for p in pts]
    ax.plot(xs[:-1]+[xs[-1]],ys[:-1]+[ys[-1]],color="#333",lw=1.1,ls=ls)
    ax.annotate("",xy=pts[-1],xytext=pts[-2],arrowprops=dict(arrowstyle="-|>",color="#333",lw=1.1,ls=ls,shrinkA=0,shrinkB=0,mutation_scale=11))
    if label: ax.text(lpos[0],lpos[1],label,ha=ha,va=va,fontsize=8,color="#222")
# chip outline
ax.add_patch(FancyBboxPatch((1.6,0.6),8.0,5.65,boxstyle="round,pad=0.02,rounding_size=0.2",fc="none",ec="#1f4e79",lw=1.8))
ax.text(5.6,6.38,"Chip (TSMC 180 nm)",ha="center",va="center",color="#1f4e79",fontsize=10,weight="bold")
# boxes
box(-0.1,4.45,1.3,5.45,"Bench VDD\n1.4 V",BOARD)
box(1.9,5.05,4.1,5.95,"LDO + bandgap\n(passes VDD through)",WARN)
box(1.9,3.55,4.4,4.65,"Power switches\n+ gate driver\n(bootstrap D1, C7)",CHIP)
box(10.0,3.6,11.95,4.6,"L, C_out\n(test board)",BOARD)
box(1.9,0.9,3.9,1.9,"DPWM\nfsw = PWM_CLK/512",CHIP)
box(4.3,0.9,6.15,1.9,"PI controller\nKp, Ki, setpoint",CHIP)
box(6.42,0.9,7.38,1.9,"OFF_EN\nselect",SEL)
box(7.65,0.9,9.4,1.9,"8-bit SAR ADC\nRDAC, S/H",CHIP)
box(10.0,0.9,11.95,1.9,"Divider RV2\n+ buffer U5",BOARD)
# power path
arrow([(1.3,5.5),(1.9,5.5)])
arrow([(1.3,4.55),(1.6,4.55),(1.6,4.1),(1.9,4.1)])
arrow([(4.4,4.1),(10.0,4.1)],"VSW",(7.0,4.15))
arrow([(11.95,4.1),(12.05,4.1),(12.05,4.9)],"to e-load",(11.9,4.95),va="bottom",ha="right")
arrow([(10.95,3.6),(10.95,1.9)],"VOUT",(11.0,2.75),ha="left",va="center")
# control loop
arrow([(10.0,1.4),(9.4,1.4)],"ADC_IN",(9.7,1.45))
arrow([(7.65,1.4),(7.38,1.4)])
ax.text(7.52,1.95,"code",ha="center",va="bottom",fontsize=8)
arrow([(6.42,1.4),(6.15,1.4)])
arrow([(4.3,1.4),(3.9,1.4)])
ax.text(4.1,1.95,"duty",ha="center",va="bottom",fontsize=8)
arrow([(2.9,1.9),(2.9,3.55)],"HI_PWM\nLO_PWM",(2.95,2.7),ha="left",va="center")
arrow([(8.52,1.9),(8.52,2.45),(5.3,2.45),(5.3,1.9)],"end of conversion (PI update)",(6.9,2.5),ls="--")
# external inputs
for x,lab in [(2.9,"PWM_CLK\n(generator CH2)"),(5.3,"PROG_CLK / DATA / LOAD\n(24-bit word, PYNQ-Z2)"),(6.9,"OFF_DATA\n(PYNQ-Z2)"),(8.52,"ADC_CLK\n(generator CH1)")]:
    arrow([(x,0.15),(x,0.9)])
    ax.text(x,0.1,lab,ha="center",va="top",fontsize=7.6,color="#222")
fig.tight_layout(pad=0.2)
fig.savefig("out/fig1_block_diagram.png",dpi=220)
