import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9})
fig,(ax,bx)=plt.subplots(2,1,figsize=(9,5.7),gridspec_kw={"height_ratios":[3.3,2.4]})
def mk(ax):
    def box(x0,y0,x1,y1,txt,fc="#efefef",ec="#333",lw=1.1,fs=9,ha="center"):
        ax.add_patch(FancyBboxPatch((x0,y0),x1-x0,y1-y0,boxstyle="round,pad=0.02,rounding_size=0.1",fc=fc,ec=ec,lw=lw))
        if ha=="center":
            ax.text((x0+x1)/2,(y0+y1)/2,txt,ha="center",va="center",linespacing=1.25,fontsize=fs)
        else:
            ax.text(x0+0.12,(y0+y1)/2,txt,ha="left",va="center",linespacing=1.3,fontsize=fs)
    def line(p,q,ls="-",arrow=True,c="#333"):
        ax.annotate("",xy=q,xytext=p,arrowprops=dict(arrowstyle="-|>" if arrow else "-",color=c,lw=1.1,ls=ls,shrinkA=0,shrinkB=0,mutation_scale=10))
    return box,line
# (a) bench
box,line=mk(ax)
ax.set_xlim(-0.1,12.3); ax.set_ylim(0.15,5.05); ax.axis("off")
box(0,2.3,2.0,3.3,"Lab computer\nPyVISA scripts","#e8f0fb")
inst=[("Supply E36441A",4.6,"out 1: VDD 1.4 V (J1, J2)\nout 2: OFF_DATA or ADC_IN"),
      ("Generator 33510B",3.6,"CH1: ADC_CLK (J11)\nCH2: PWM_CLK (J9)"),
      ("E-load EL34143A",2.6,"VOUT (J5, J6), test 3"),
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
ax.set_title("(a) Bench connections",loc="left",fontsize=11,color="#191919")
# (b) flow
box,line=mk(bx)
bx.set_xlim(-0.1,12.3); bx.set_ylim(-0.2,3.0); bx.axis("off")
steps=[(0.0,"Power up (script)\nVDD 1.40 V, check\nvoltage and current,\nthen ADC_CLK,\nthen PWM_CLK","#e8f0fb"),
       (2.5,"Program (GUI)\nPID_FRZ high,\nSW0 reset, send\nKp, Ki, setpoint,\nPID_FRZ low","#fff6d5"),
       (5.0,"Each point (script)\nset input or load,\nsettle, read DMM,\nsupply, e-load;\nscope capture","#efefef"),
       (7.5,"Checks (script)\nVDD droop, current,\nshoot-through,\nADC freeze:\npause and restore","#efefef"),
       (10.0,"Analysis (script)\nlaws, transitions,\nefficiency;\nfigures and\nsummary","#e8f0fb")]
for x,t,fc in steps:
    box(x,0.75,x+2.15,2.6,t,fc,fs=8)
for x,_,_ in steps[:-1]:
    line((x+2.15,1.675),(x+2.5,1.675))
# loop back from checks to power-up / next point
line((8.575,0.75),(8.575,0.25),arrow=False); line((8.575,0.25),(1.075,0.25),arrow=False); line((1.075,0.25),(1.075,0.75))
bx.text(4.8,0.05,"latch-up or freeze: safe power-down, prompt, power up, restore the GUI state, repeat the point",fontsize=7.3,color="#444",ha="center")
line((8.575,2.6),(8.575,2.85),arrow=False); line((8.575,2.85),(6.075,2.85),arrow=False); line((6.075,2.85),(6.075,2.6))
bx.text(7.3,2.9,"next point",fontsize=7.3,color="#444",ha="center",va="bottom")
bx.set_title("(b) Test flow for every measurement",loc="left",fontsize=11,color="#191919")
fig.tight_layout(pad=0.3)
fig.savefig("/home/claude/chips_lab_testing_t5/figures/report/fig7_bench_flow.png",dpi=220)
