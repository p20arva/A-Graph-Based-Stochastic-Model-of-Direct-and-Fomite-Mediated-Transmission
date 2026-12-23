from PIL import Image, ImageDraw, ImageFont
R='/home/claude/out/manuscript/figures/sensitivity_raw/'
cases=[('sa_ref_','(a) Reference'),('sa_pdirect_','(b) 2× p_direct = 0.024'),('sa_ptouch_','(c) 2× p_touch = 1.0'),
 ('sa_ptransmit_','(d) 2× p_transmit = 0.10'),('sa_pss_','(e) 2× p_ss = 0.20'),('sa_pso_','(f) 2× p_so = 0.50')]
def make(kind,out,w=1500,crop=78):
    h=int(w*(1080-crop)/1920); band=60; pad=12
    W=2*w+3*pad; H=3*(h+band)+4*pad
    cv=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(cv)
    f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',42)
    for i,(pre,lab) in enumerate(cases):
        im=Image.open(R+pre+kind+'.png').convert('RGB').crop((0,crop,1920,1080)).resize((w,h),Image.LANCZOS)
        r,c=divmod(i,2); x=pad+c*(w+pad); y=pad+r*(h+band+pad)+band
        cv.paste(im,(x,y)); d.rectangle([x,y,x+w-1,y+h-1],outline=(200,200,200),width=2)
        d.text((x+4,y-band+8),lab,font=f,fill='black')
    cv.save(out)
O='/home/claude/out/manuscript/figures/'
for k in ['search','ever','active','removed']: make(k,O+f'fig_cmp_{k}.png')
