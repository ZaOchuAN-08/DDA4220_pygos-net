from pathlib import Path as P
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
base=P(__file__).resolve().parents[1]
plots=base/'figures'
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','text.color':'#142B43'})
navy='#203d58';teal='#006f68';rust='#a74b16'
def canvas(height):
 global fig,ax
 fig,ax=plt.subplots(figsize=(12,height))
 fig.subplots_adjust(0,0,1,1);ax.set(xlim=(0,12),ylim=(0,height));ax.axis('off')
def lab(x,y,t,sz=12,col=navy,b=False):
 ax.text(x,y,t,ha='center',va='center',fontsize=sz,color=col,fontweight='bold' if b else 'normal')
def box(x,y,w,h,title,sub='',col=navy):
 fill={navy:'#edf3f9',teal:'#e1f4ee',rust:'#fff0df'}[col]
 ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.005,rounding_size=0.1',fc=fill,ec=col,lw=1.25))
 lab(x,y+(.135 if sub else 0),title,12.2,col,True)
 if sub:lab(x,y-.155,sub,11.3,col)
def arrow(*pts,col=navy):
 if len(pts)>2:ax.plot(*zip(*pts[:-1]),color=col,lw=1.45)
 ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=13,lw=1.45,color=col,shrinkA=0,shrinkB=0))
def save(name):
 for ext in ['pdf','png']:fig.savefig(plots/(name+'.'+ext),dpi=300,facecolor='white')
 plt.close(fig)
canvas(3.85)
box(.76,1.91,1.37,.8,'RGB tile','448 × 448')
box(2.77,1.91,1.92,.8,'VGG-19','stride 16 → 8')
box(4.99,1.91,1.77,.8,'DCB or I','512 channels')
arrow((1.45,1.91),(1.8,1.91));arrow((3.74,1.91),(4.09,1.91))
arrow((5.88,1.91),(6.16,1.91),(6.16,3),(6.49,3),col=teal)
arrow((5.88,1.91),(6.16,1.91),(6.16,.79),(6.49,.79))
ax.scatter([6.16],[1.91],s=22,color=navy)
box(7.57,3,2.14,.8,'Segmentation','logits → sigmoid',teal)
box(7.57,.79,2.14,.8,'Scale features','× 1 or × 0.1',navy)
arrow((7.57,2.59),(7.57,1.2),col=teal)
lab(7.98,1.92,'P',13,teal,True)
box(9.88,3,1.79,.8,'Binary mask','P ≥ 0.50',teal)
arrow((8.65,3),(8.97,3),col=teal)
box(9.88,.79,1.79,.8,'Density','ReLU → D')
arrow((8.65,.79),(8.97,.79))
box(11.42,1.91,1.08,.92,'Count','Σ M·D',rust)
arrow((10.79,3),(11.42,3),(11.42,2.38),col=teal)
arrow((10.79,.79),(11.42,.79),(11.42,1.44),col=rust)
lab(3.06,3.05,'SHARED FEATURES',11,navy,True)
lab(3.06,.79,'56 × 56 grid for a full tile',12)
save('model_architecture')
canvas(3.48)
box(1.01,1.74,1.84,.81,'Features','512 channels')
for i,(y,d) in enumerate([(2.93,1),(1.74,2),(.55,4)]):
 box(4.25,y,3,.87,f'3 × 3 conv    d = {d}    ReLU',f'128 channels   /   span {2*d+1} × {2*d+1}',teal)
 arrow((1.94,1.74),(2.35,1.74),(2.35,y),(2.73,y)) if i!=1 else arrow((1.94,y),(2.73,y))
 arrow((5.76,y),(6.2,y),(6.2,1.74),(6.68,1.74),col=teal) if i!=1 else arrow((5.76,y),(6.68,y),col=teal)
box(7.72,1.74,2.03,.86,'Concatenate','384 channels')
arrow((8.75,1.74),(9.24,1.74))
box(10.56,1.74,2.6,.86,'1 × 1 conv + ReLU','512 channels',rust)
lab(9.2,2.93,'CHANNEL PROJECTION',11,navy,True)
lab(9.2,.55,'Spatial resolution stays fixed',12)
save('dcb_structure')
z=np.load(base/'source'/'cases.npz')
fig,axes=plt.subplots(3,6,figsize=(13.5,7.85))
fig.subplots_adjust(left=.05,right=.99,top=.91,bottom=.11,wspace=.045,hspace=.23)
for j,title in enumerate(['RGB tile','Target','Baseline','+DCB','+HN','Full']):
 axes[0,j].set_title(title,fontsize=15,fontweight='bold',pad=9)
for i,l in enumerate(['L1','L3','L4']):
 maps=z[l];mx=maps.max()
 for j,ax in enumerate(axes[i]):
  ax.axis('off')
  if j==0:
   ax.imshow(z[l+'rgb']);ax.text(-.15,.5,l,transform=ax.transAxes,fontsize=15,va='center',ha='center',weight='bold')
   txt='448 × 448'
  else:
   img=ax.imshow(maps[j-1]/mx,vmin=0,vmax=1,cmap='inferno',interpolation='nearest')
   n=maps[j-1].sum();txt=f'GT  {n:.0f}' if j==1 else f'{n:.1f}  ({n-maps[0].sum():+.1f})'
  ax.text(.5,-.078,txt,transform=ax.transAxes,fontsize=13,ha='center',va='center')
bar=fig.colorbar(img,cax=fig.add_axes([.44,.022,.35,.016]),orientation='horizontal',ticks=[0,.5,1])
bar.ax.tick_params(labelsize=10,pad=1)
fig.text(.41,.03,'Fraction of row maximum',ha='right',va='center',fontsize=12)
save('prediction_comparison')

