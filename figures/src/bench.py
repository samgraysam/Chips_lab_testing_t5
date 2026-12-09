import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9})
fig,ax=plt.subplots(figsize=(9,4.2))
ax.set_xlim(-0.1,12.3); ax.set_ylim(-0.1,5.6); ax.axis("off")
def box(x0,y0,x1,y1,txt,fc="#efefef",ec="#333",lw=1.1):
    ax.add_patch(FancyBboxPatch((x0,y0),x1-x0,y1-y0,boxstyle="round,pad=0.02,rounding_size=0.1",fc=fc,ec=ec,lw=lw))
    ax.text((x0+x1)/2,(y0+y1)/2,txt,ha="center",va="center",linespacing=1.25)
def line(p,q,ls="-",arrow=True,c="#333"):
    ax.annotate("",xy=q,xytext=p,arrowprops=dict(arrowstyle="-|>" if arrow else "-",color=c,lw=1.1,ls=ls,shrinkA=0,shrinkB=0,mutation_scale=10))
box(0,2.3,2.0,3.3,"Lab computer\nPyVISA scripts","#e8f0fb")
inst=[("Supply E36441A",4.6,"out 1: VDD 1.4 V (J1, J2)\nout 2: ADC_IN (test 2)"),
      ("Generator 33510B",3.6,"CH1: ADC_CLK (J11)\nCH2: PWM_CLK (J9)"),
      ("E-load EL34143A",2.6,"VOUT (J5, J6)"),
      ("Scope MSO-X 4024G",1.6,"4 probes on test points"),
      ("DMM 34461A",0.6,"DC voltage at a test point")]
for name,y,conn in inst:
    box(3.0,y-0.32,5.4,y+0.32,name)
    line((2.0,2.8),(3.0,y),c="#777")
    line((5.4,y),(7.6,y))
    ax.text(5.5,y+0.06,conn,ha="left",va="bottom",fontsize=7.3,color="#222")
ax.text(2.45,4.55,"USB",fontsize=8,color="#555")
box(7.6,0.25,9.3,4.95,"Test board\n+\ncarrier board\nwith the\nwirebonded\nchip","#fff6d5")
box(10.3,3.9,12.2,4.8,"Laptop\nchip GUI (by hand)","#e8f0fb")
box(10.3,2.3,12.2,3.2,"PYNQ-Z2")
line((11.25,3.9),(11.25,3.2)); ax.text(11.32,3.5,"USB",fontsize=8,color="#555")
line((10.3,2.75),(9.3,2.75)); ax.text(9.38,2.82,"Pmod J7, J8",fontsize=7.3,va="bottom")
fig.tight_layout(pad=0.2)
fig.savefig("out/fig7_bench.png",dpi=220)
