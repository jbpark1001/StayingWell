"""Render the two figures from the accompanying Release 4.0 aggregate tables. Requires matplotlib and Arial."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import NullLocator
import sys
ROOT=None
W=180*72/25.4
BLUE="#2B6CB0"
LIGHT="#A9C4E2"
GRAY="#9AA0A6"
TIFF=False
def read(name):
    with (ROOT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def new(h):
    return plt.figure(figsize=(W/72,h/72),dpi=144)
def coords(fig,x,y):
    return (x/W,1-y/(fig.get_figheight()*72))
def txt(fig,x,y,s,b=False,ha='left',fs=8,**kw):
    return fig.text(*coords(fig,x,y),s,va='center',ha=ha,fontsize=fs,weight='bold' if b else 'normal',**kw)
def line(fig,x1,y1,x2,y2,c='black',width=.65):
    a,b=coords(fig,x1,y1);d,e=coords(fig,x2,y2)
    fig.add_artist(Line2D([a,d],[b,e],transform=fig.transFigure,color=c,lw=width))
def axis(fig,x,top,width,h,lim,ticks):
    a=fig.add_axes([*coords(fig,x,top+h),width/W,h/(fig.get_figheight()*72)])
    a.set(xlim=lim,ylim=(h,0),yticks=[])
    a.set_xticks(ticks,[f'{t:.2f}'.replace('-','−') if t else '0' for t in ticks])
    a.spines[['right','top']].set_visible(False)
    a.tick_params(axis='x',color='#777777',length=3,width=.6,pad=3)
    a.axvline(0,color=GRAY,linewidth=.85,ls='--',zorder=3)
    return a
def plot(ax,y,r,key,color,barheight,ci=True):
    beta=float(r[key])
    ax.barh(y,beta,height=barheight,color=color,zorder=2)
    if ci:
        ax.errorbar(beta,y,xerr=[[beta-float(r['lower_95CI'])],[float(r['upper_95CI'])-beta]],
                    fmt='none',ecolor='#585858',elinewidth=.85,capsize=2,capthick=.85,zorder=4)
def stars(v):return '*'*sum(float(v)<threshold for threshold in [.05,.01,.001])
def minus(s):return s.replace('-','−')
def save(fig,stem):
    fig.canvas.draw()
    ren=fig.canvas.get_renderer()
    labels=[t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    for j,t in enumerate(labels):
        r=t.get_window_extent(ren)
        assert r.x0>=0 and r.x1<=fig.bbox.x1 and r.y0>=0 and r.y1<=fig.bbox.y1,(stem,t.get_text(),r)
        for u in labels[:j]:
            if r.overlaps(u.get_window_extent(ren)):print('Check spacing:',stem,t.get_text(),u.get_text())
    fig.savefig(ROOT/(stem+'.png'),dpi=300)
    fig.savefig(ROOT/(stem+'.pdf'),metadata={'Title':'AMP SCZ Release 4.0 – '+stem})
    if TIFF:
        fig.savefig(ROOT/(stem+'.tiff'),dpi=800,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)

def supplement():
    data=read('figure-s1-data.csv')
    assert len(data)==18
    fig=new(404)
    txt(fig,8,12,'Baseline correlates of lower-than-expected suicidal ideation',True,fs=10.5)
    for x,c,t in [(8,BLUE,'Network-adjusted'),(105,LIGHT,'Also adjusted for the depression residual')]:
        fig.add_artist(Rectangle(coords(fig,x,33),11/W,6/404,transform=fig.transFigure,facecolor=c))
        txt(fig,x+16,30,t)
    top=51
    step=35
    ax=axis(fig,106,top,241,step*9,(-.215,.215),[-.2,-.1,0,.1,.2])
    ax.set_xlabel('Standardised coefficient for the ideation residual',labelpad=5)
    txt(fig,8,46,'Predictor',True)
    txt(fig,371,46,'n',True,ha='center')
    txt(fig,396,46,'β [95% CI]',True)
    for i,(upper,lower) in enumerate(zip(data[::2],data[1::2])):
        assert upper['predictor']==lower['predictor']
        assert upper['model']=='Network' and lower['model']=='Network + depression residual'
        ym=(i+.5)*step
        txt(fig,8,top+ym,upper['predictor'])
        for dy,row,col in [(-6.55,upper,BLUE),(6.55,lower,LIGHT)]:
            y=ym+dy
            plot(ax,y,row,'beta',col,9.5)
            txt(fig,382,top+y,format(int(row['n']),','),ha='right')
            est,lo,hi=[float(row[k]) for k in ('beta','lower_95CI','upper_95CI')]
            txt(fig,418,top+y,minus(f'{est:.3f}'),ha='right')
            txt(fig,421,top+y,minus(f'[{lo:.3f}, {hi:.3f}]'))
            if stars(row['q']):txt(fig,487,top+y+1.1,stars(row['q']),True)
    assert len(ax.patches)==18
    save(fig,'Supplementary-Figure-S1')
def main():
    fig=new(190)
    data={(r['panel'],r['measure']):r for r in read('figure-4-data.csv')}
    for j,k in enumerate('AB'):
        x=6+256*j
        txt(fig,x,11,k,True,fs=10.5)
        txt(fig,x+15,11,['Overlap with functioning','Ordinal sensitivity analyses'][j],True,fs=9.5)
        txt(fig,x+176,29,['r [95% CI]','ρ [95% CI]'][j],True)
        ax=axis(fig,x+80,35,90,117,(-.064,.316),[0,.1,.2,.3])
        txt(fig,x+125,178,['Pearson correlation with functioning','Adjusted rank correlation with functioning'][j],ha='center')
        keys=['Past-month suicidal ideation','Depressive symptoms',['Lifetime suicidal thoughts and behaviours','Distribution-matched depression'][j]]
        names=['Past-month\nsuicidal ideation','Depressive\nsymptoms',['Lifetime suicidal\nthoughts and\nbehaviours','Distribution-\nmatched depressive\nsymptoms'][j]]
        for i,(v,label) in enumerate(zip(keys,names)):
            r=data[k,v];yp=19.5+39*i
            matched=j==1 and i==2
            color=[LIGHT,BLUE,BLUE if j else GRAY][i]
            plot(ax,yp,r,'estimate',color,11,not matched)
            txt(fig,x,35+yp,label,linespacing=1.07)
            est=float(r['estimate'])
            s=(f'{est:.2f} (mean)' if matched else f"{est:.2f} [{float(r['lower_95CI']):.2f}, {float(r['upper_95CI']):.2f}]")
            txt(fig,x+176,35+yp,minus(s))
            if not j and stars(r['p']):
                ax.annotate(stars(r['p']),(est,yp),xytext=(0,9),textcoords='offset points',ha='center',va='center',weight='bold')
        p=float(data[k,'Ideation minus depression']['p'])
        for y in (54.5,93.5):line(fig,x+70,y,x+76,y)
        line(fig,x+70,54.5,x+70,93.5)
        txt(fig,x+65,74,'p = '+f'{p:.3f}'[1:],ha='right')
    save(fig,'Figure-4')
