from PIL import Image, ImageDraw, ImageFont
F=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",30)
def crop_ui(im,box=None):
    return im.crop(box) if box else im
def grid(cells,cols,cw,ch,out,pad=14,label_h=44):
    rows=(len(cells)+cols-1)//cols
    W=cols*cw+(cols+1)*pad; H=rows*(ch+label_h)+(rows+1)*pad
    S=Image.new("RGB",(W,H),"white"); d=ImageDraw.Draw(S)
    for i,(path,lab,box) in enumerate(cells):
        im=Image.open(path).convert("RGB")
        if box: im=im.crop(box)
        im.thumbnail((cw,ch),Image.LANCZOS)
        r,c=divmod(i,cols)
        x=pad+c*(cw+pad); y=pad+r*(ch+label_h+pad)
        S.paste(im,(x+(cw-im.size[0])//2,y+(ch-im.size[1])//2))
        d.text((x+cw//2,y+ch+6),lab,fill="black",font=F,anchor="ma")
    S.save(out); print(out,S.size)
# layout + top-level schematic
grid([("layout.png","(a) Full-chip layout",None),("cdr/c-009-013.png","(b) Top-level schematic",None)],2,1100,540,"out/fig2_layout_toplevel.png")
# block circuits
grid([("cdr/c-006-007.png","(a) SAR ADC",None),("cdr/c-005-005.png","(b) PI controller",None),
      ("cdr/programmer.png","(c) 24-bit serial programmer",None),("cdr/c-003-001.png","(d) DPWM",None),
      ("cdr/c-004-003.png","(e) Gate driver",None),("cdr/c-008-010.png","(f) LDO",None)],2,1000,520,"out/fig3_block_circuits.png")
# top-level simulation
grid([("cdr/c-010-015.png","Full-chip transient (UltraSim): setpoint 219, Kp 8, Ki 2",None)],1,1300,1094,"out/fig4_fullchip_sim.png")
# post-layout
grid([("cdr/c-011-017.png","(a) Extracted PI controller",None),("cdr/c-012-021.png","(b) Extracted LDO: Vin, Vref, Vout",None)],2,1100,620,"out/fig5_postlayout.png")
# boards
grid([("pcb_test.png","(a) Test board",(270,55,1492,955)),("pcb_carrier.png","(b) Carrier board",(398,82,1272,890))],2,1100,760,"out/fig6_boards.png")
