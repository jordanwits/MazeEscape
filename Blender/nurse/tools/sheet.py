import sys
from PIL import Image, ImageDraw
out=sys.argv[1]; h=int(sys.argv[2]); files=sys.argv[3:]
ims=[]
for f in files:
    im=Image.open(f).convert('RGBA')
    bg=Image.new('RGBA',im.size,(70,70,74,255)); bg.alpha_composite(im); im=bg.convert('RGB')
    im=im.resize((int(im.width*h/im.height),h),Image.LANCZOS); ims.append((im,f.replace('\\','/').split('/')[-1]))
W=sum(i.width for i,_ in ims)+4*(len(ims)-1)
sheet=Image.new('RGB',(W,h+18),(20,20,20)); d=ImageDraw.Draw(sheet); x=0
for im,n in ims:
    sheet.paste(im,(x,18)); d.text((x+3,3),n,fill=(230,230,230)); x+=im.width+4
sheet.save(out); print(out,sheet.size)
