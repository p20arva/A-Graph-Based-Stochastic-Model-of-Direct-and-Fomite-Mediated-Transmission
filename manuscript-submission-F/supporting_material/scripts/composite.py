import sys
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager
order=['search','ever','active','removed','modelsubj','modelobj']
def make(src_pattern, out, w=1200):
    h=int(w*1080/1920); pad=10
    band=48; W=2*w+3*pad; H=3*(h+band)+4*pad
    canvas=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(canvas)
    f=ImageFont.truetype(font_manager.findfont('DejaVu Sans:bold'),40)
    for i,k in enumerate(order):
        im=Image.open(src_pattern.format(k)).convert('RGB').resize((w,h),Image.LANCZOS)
        r,c=divmod(i,2); x=pad+c*(w+pad); y=pad+r*(h+band+pad)+band
        canvas.paste(im,(x,y)); d.rectangle([x,y,x+w-1,y+h-1],outline=(200,200,200),width=2)
        d.text((x+4,y-band+2),f'({"abcdef"[i]})',font=f,fill='black')
    canvas.save(out)
if __name__=='__main__': make(sys.argv[1], sys.argv[2])
