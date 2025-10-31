import argparse,re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

def find_text_path_for_video(video_path):
    stem=video_path.stem; candidates=re.findall(r"(\d{6,})",stem); text_root=Path("data")/"HumanML3D"/"texts"
    if candidates:
        for cand in reversed(candidates):
            cand=cand[-6:]; text_path=text_root/f"{cand}.txt"; 
            if text_path.exists(): return text_path
    else:
        short=re.findall(r"(\d+)",stem)
        if short:
            s=short[-1][-6:]; s=s.zfill(6); text_path=text_root/f"{s}.txt"; 
            if text_path.exists(): return text_path
    return None

def read_first_line(path,encoding="utf-8"):
    try:
        with path.open("r",encoding=encoding,errors="ignore") as f:
            for line in f: return line.strip("\n\r")
    except Exception: return None
    return None

def load_frames_evenly(video_path,num_frames):
    try: import imageio.v2 as imageio
    except Exception as e: raise RuntimeError("imageio is required for reading mp4. Please pip install imageio") from e
    reader=imageio.get_reader(str(video_path)); nframes=None
    try: nframes=reader.count_frames()
    except Exception:
        try:
            meta=reader.get_meta_data(); fps=meta.get("fps"); duration=meta.get("duration"); 
            if fps and duration: nframes=max(int(round(fps*duration)),1)
        except Exception: pass
    if not nframes or nframes<=0:
        n=0
        try:
            for _ in reader: n+=1
        finally: reader.close()
        import imageio.v2 as imageio
        reader=imageio.get_reader(str(video_path)); nframes=max(n,1)
    import numpy as np
    if nframes>=num_frames: idxs=np.linspace(0,nframes-1,num=num_frames,dtype=int)
    else:
        base=np.linspace(0,nframes-1,num=nframes,dtype=int); reps=int(np.ceil(num_frames/max(len(base),1))); idxs=np.tile(base,reps)[:num_frames]
    frames=[]
    for idx in idxs:
        try: arr=reader.get_data(int(idx))
        except Exception:
            current=-1
            for f in reader:
                current+=1
                if current==int(idx): arr=f; break
            else: continue
        img=Image.fromarray(arr); 
        if img.mode!="RGB": img=img.convert("RGB"); 
        frames.append(img)
    reader.close(); return frames

def compose_strip_with_caption(frames,out_path,height=256,caption=None,padding=0,bg_color=(255,255,255),text_color=(0,0,0),font_path=None,caption_margin=8):
    if not frames: raise ValueError("No frames provided to compose")
    resized=[]; widths=[]
    for im in frames:
        w,h=im.size
        if h==0: continue
        scale=height/float(h); new_w=max(int(round(w*scale)),1); r=im.resize((new_w,height),Image.BICUBIC); resized.append(r); widths.append(new_w)
    if not resized: raise ValueError("Failed to resize frames for composition")
    total_width=sum(widths)+padding*(len(resized)+1)
    cap_text=caption or ""
    try: font=ImageFont.truetype(font_path,size=16) if font_path else ImageFont.load_default()
    except Exception: font=ImageFont.load_default()
    cap_h=0
    if cap_text:
        def _measure(d,f,t):
            try:
                l,tb,r,b=d.textbbox((0,0),t,font=f); return r-l,b-tb
            except Exception:
                try:
                    box=f.getbbox(t); return box[2]-box[0],box[3]-box[1]
                except Exception:
                    try:
                        return f.getsize(t)
                    except Exception:
                        return int(len(t)*(getattr(f,"size",16)*0.6)), getattr(f,"size",16)
        draw_tmp=ImageDraw.Draw(Image.new("RGB",(10,10))); cap_w,cap_h=_measure(draw_tmp,font,cap_text); cap_h=cap_h+caption_margin*2
    total_height=height+cap_h; canvas=Image.new("RGB",(total_width,total_height),color=bg_color); draw=ImageDraw.Draw(canvas)
    x=padding; y=0
    for r in resized: canvas.paste(r,(x,y)); x+=r.size[0]+padding
    if cap_text:
        text_y=height+caption_margin; cap_w,_=_measure(draw,font,cap_text); text_x=max((total_width-cap_w)//2,padding); draw.text((text_x,text_y),cap_text,font=font,fill=text_color)
    out_path.parent.mkdir(parents=True,exist_ok=True); canvas.save(str(out_path))

def main():
    p=argparse.ArgumentParser(description="Sample frames from mp4 and compose a horizontal strip with a caption."); 
    p.add_argument("--video",type=str,default='./data/HumanML3D/animation/014457.mp4'); # 009613 001457
    p.add_argument("--out",type=str,default=None,help="Output image path (png/jpg). Default: samples/{stem}_strip.png"); 
    p.add_argument("--height",type=int,default=256,help="Target frame height for the strip"); 
    p.add_argument("--num",type=int,default=10,help="Number of frames to sample (default: 10)"); 
    p.add_argument("--font",type=str,default=None,help="Optional TTF font path for caption"); 
    p.add_argument("--pad",type=int,default=-80,help="Inter-frame padding in pixels (can be negative)"); 
    args=p.parse_args(); video_path=Path(args.video)
    if not video_path.exists(): raise FileNotFoundError(f"Video not found: {video_path}")
    text_path=find_text_path_for_video(video_path)
    prompt_line=read_first_line(text_path) if text_path and text_path.exists() else None
    caption=f"Prompt: {prompt_line}" if prompt_line else ""
    frames=load_frames_evenly(video_path,num_frames=max(args.num,1))
    out_path=Path(args.out) if args.out else Path("samples")/f"{video_path.stem}_strip.png"
    compose_strip_with_caption(frames=frames,out_path=out_path,height=args.height,caption=None,padding=args.pad,font_path=args.font); print(f"Saved: {out_path}")

if __name__=="__main__":
    main()
