"""Publication figure based on matched MIL predictions and structure summaries."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


def draw(out,q,long,summary,trans,comp,tests):
    ink,slate,teal,red="#142e46","#536b7d","#007770","#b5462c"
    plt.rcParams.update({"font.size":9,"font.family":"DejaVu Sans","text.color":ink,
                        "axes.labelcolor":ink,"xtick.color":slate,"ytick.color":slate,
                        "axes.spines.top":False,"axes.spines.right":False,
                        "axes.edgecolor":"#b8c8d2","pdf.fonttype":42})
    fig=plt.figure(figsize=(12.1,10.0))
    fig.text(.036,.955,"Substrate assignment across ESM-2 layers",fontsize=19,weight="bold")
    fig.text(.036,.925,"35M   /   MIL-Mix   /   Joint out-of-fold predictions   /   37 matched pairs across 12 shared-PUL components",fontsize=10,color=slate)
    def heading(x,y,letter,title):
        fig.text(x,y,letter,fontsize=12,weight="bold",color=teal)
        fig.text(x+.026,y,title,fontsize=11,weight="bold")
    heading(.036,.871,"A","Pair assignment margin by layer")
    q=q.sort_values(["pul_component","pair_key"])
    columns=["L"+str(k) for k in range(1,13)]+["Dual"]
    m=long.query("method=='MIL'").pivot(index="pair_key",columns="model",values="D").loc[q.pair_key,columns]
    ax=fig.add_axes([.157,.147,.315,.678])
    cm=LinearSegmentedColormap.from_list("pair",["#932b18","#e9906c","#fcf9f2","#60b7a8","#00534e"])
    im=ax.imshow(m.to_numpy(),cmap=cm,vmin=-1.8,vmax=1.8,aspect="auto",interpolation="nearest")
    ax.set_xticks(range(13),[*range(1,13),"Mix"],fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(37),[k.replace("PUL","").replace("__"," / ") for k in m.index],
                  fontsize=8,fontfamily="DejaVu Sans Mono")
    ax.tick_params(length=0,pad=4)
    for i in [6,11,12]:
        ax.get_xticklabels()[i].set_weight("bold")
        ax.get_xticklabels()[i].set_color(teal)
    ax.set_xticks(np.arange(.5,12,1),minor=True)
    ax.set_yticks(np.arange(.5,36,1),minor=True)
    ax.tick_params(which="minor",length=0)
    ax.grid(which="minor",color="white",lw=.35)
    ax.axvline(11.5,color="white",lw=2.6)
    ax.spines[:].set_visible(False)
    off=0
    for c,sub in q.groupby("pul_component"):
        size=len(sub)
        ax.text(-4.8,off+(size-1)/2,f"{c:02d}",va="center",ha="right",fontsize=8,color=teal,weight="bold")
        off+=size
        if off<37:
            ax.axhline(off-.5,xmin=-.29,xmax=1,color=ink,lw=.52,alpha=.55,clip_on=False)
    fig.text(.066,.834,"PUL pair",size=8,weight="bold")
    bar=fig.colorbar(im,cax=fig.add_axes([.157,.100,.315,.012]),orientation="horizontal",ticks=[-1.8,-.9,0,.9,1.8])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8,length=2)
    fig.text(.157,.060,"Swapped assignment",fontsize=8.5,color=red)
    fig.text(.472,.060,"Recorded assignment",ha="right",fontsize=8.5,color=teal)
    heading(.530,.871,"B","Correct pairs depend on the criterion")
    ax=fig.add_axes([.582,.673,.370,.148])
    tab=summary.query("method=='MIL'").set_index("model").loc[columns]
    x=np.arange(1,14)
    ax.axvspan(12.53,13.46,color="#e8f1f2")
    for col,color,marker,label in [("positive",teal,"o","Assignment (D > 0)"),("both",ink,"s","Both directions")]:
        v=tab[col].to_numpy()
        ax.plot(x[:-1],v[:-1],marker=marker,color=color,lw=1.7,ms=4.7,label=label)
        ax.plot(13,v[-1],marker=marker,color=color,ms=5)
        for i in [6,11,12]:
            ax.text(i+1,v[i]+(2.1 if col=="positive" else -4.5),str(v[i]),ha="center",color=color,weight="bold",size=8.5)
    ax.set_xticks(x,[*range(1,13),"Mix"])
    ax.set(xlim=(.6,13.55),ylim=(3,37),yticks=[5,15,25,35],ylabel="Correct / 37")
    ax.grid(axis="y",alpha=.19)
    ax.legend(frameon=False,ncol=2,fontsize=8.5,loc="lower left",bbox_to_anchor=(-.03,1),borderaxespad=0)
    heading(.530,.598,"C","What changes when L12 is added to L7?")
    ax=fig.add_axes([.546,.431,.417,.134])
    ax.axis("off")
    for x0,txt in zip([0,.43,.59,.74,.91],["Criterion","Kept","Gained","Lost","Net"]):
        ax.text(x0,.9,txt,color=slate,size=9,ha="center" if x0 else "left")
    for yy,(metric,txt) in zip([.62,.32],[("positive","Assignment"),("both","Both directions")]):
        t=trans[(trans.method=="MIL")&(trans.metric==metric)]
        g=int((~t.L7&t.Dual).sum())
        l=int((t.L7&~t.Dual).sum())
        ax.text(0,yy,txt,size=10)
        for x0,val,color in zip([.43,.59,.74,.91],[int((t.L7&t.Dual).sum()),g,l,g-l],[ink,teal,red,ink]):
            ax.text(x0,yy,str(val),size=11,weight="bold",color=color,ha="center")
    for y0 in [.804,.515,.216]:
        ax.axhline(y0,color="#cdd8de",lw=.8)
    ax.text(0,.014,"Mix = equal-weight L7 and L12 probabilities.",color=slate,fontsize=9)
    heading(.530,.377,"D","Does pocket sensitivity track assignment?")
    ax=fig.add_axes([.595,.133,.355,.187])
    a=comp[comp.method=="MIL"]
    z=tests[(tests.method=="MIL")&(tests.x=="k_of_20")].iloc[0]
    ax.axhline(0,color=slate,lw=.9,ls="--")
    ax.scatter(a.k_of_20,a.D,s=77,color=teal,edgecolor="white",lw=.7,zorder=3)
    for r in a.itertuples():
        number=r.component.split("_")[-1]
        ax.annotate(f"C{number}  (n={r.pairs})",(r.k_of_20,r.D),xytext=(7,4 if number!="5" else -12),
                    textcoords="offset points",fontsize=8.3)
    ax.set(xlim=(-.5,19),ylim=(-1.05,.53),xticks=[0,4,8,12,16],ylabel="Change in D",xlabel="Change in pocket rank (k of 20)")
    ax.grid(alpha=.15)
    fig.text(.55,.341,f"L7 minus L12   /   16 pairs, 6 structural components   /   Spearman ρ = {z.rho:.2f}, P = {z.p_two_sided:.3f}",size=8.8,color=slate)
    fig.text(.55,.060,"Point labels show structural components and their pair counts.",fontsize=8.5,color=slate)
    fig.savefig(out/"twins.pdf")
    fig.savefig(out/"twins.png",dpi=210)
    plt.close(fig)
