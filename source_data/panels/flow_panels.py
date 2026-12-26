from pathlib import Path
import csv, fitz, re
root=Path(__file__).resolve().parent
folder=root/'pdf'
with (root.parent/'baseline_EMT.csv').open() as f:
    data={float(r['Ra']):r for r in csv.DictReader(f)}
for n,cut in enumerate([175,184,184,164],4):
    src=fitz.open(folder/f'fig{n}.pdf')
    p=src[0]
    labels=[w for w in p.get_text('words') if re.fullmatch(r'\([c-n]\)',w[4])]
    assert len(labels)==(12 if n==7 else 8)
    for w in labels:
        p.add_redact_annot(fitz.Rect(w[:4]),fill=False)
    p.add_redact_annot(fitz.Rect(0,0,p.rect.width,cut),fill=False)
    p.apply_redactions(images=0,graphics=0)
    for x,y,_,_,s,*_ in labels:
        p.insert_text((x,y+9),'('+chr(ord(s[1])-2)+')',fontname='tibo',fontsize=10,color=(.07,.16,.22))
    dest=fitz.open()
    h=p.rect.height-cut
    out=dest.new_page(width=p.rect.width,height=h+(33 if n==7 else 0))
    out.show_pdf_page(fitz.Rect(0,0,p.rect.width,h),src,0,clip=fitz.Rect(0,cut,p.rect.width,p.rect.height))
    if n==7:
        ink=(.09,.26,.35)
        out.draw_line((12,h+2),(474,h+2),color=ink,width=.55)
        for j,ra in enumerate([7.5e8,1e9,5e9,1e10]):
            r=data[ra]
            x=74.5+110.65*j
            for row,t in enumerate(['W1 + W2 = %.1f%%'%(100*(float(r['W1'])+float(r['W2']))),'K90 = %d'%int(r['K90'])]):
                parts=['K','90',t[3:]] if row else ['W','1',' + ','W','2',t[7:]]
                runs=[(s,'tiit' if s in ['W','K'] else 'tiro',7 if s.isdigit() else 10) for s in parts]
                widths=[fitz.get_text_length(s,fontname=fn,fontsize=size) for s,fn,size in runs]
                pos=x-(sum(widths)+5*max(0,3-len(str(int(r['K90']))))*row)/2
                for (s,fn,size),width in zip(runs,widths):
                    out.insert_text((pos,h+14+12*row+(2 if size==7 else 0)),s,fontname=fn,fontsize=size,color=ink)
                    pos+=width
    dest.save(folder/f'flow{n-1}.pdf',garbage=4,deflate=True)
