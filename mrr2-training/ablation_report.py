"""Export ablation effects relative to each model's own full control."""
from __future__ import annotations

import csv
from pathlib import Path
import shutil

import numpy as np

from ablate import VARIANTS, read
from report import MODELS, STYLE, _save_pair, plt, read_history, smooth_display


METRICS = ("csi","pod","far","acc","parameters","latency_ms")


def signed_delta(value,full):
    return None if value is None or full is None else value-full


def collect(run,parents=MODELS):
    rows = []
    for parent in parents:
        baseline = read(run/"controls"/parent/"test.json")
        versions = [(parent,"Full model",baseline)]
        versions.extend((slug,title,read(run/slug/"test.json"))
                        for slug,(model,title) in VARIANTS.items() if model==parent)
        for name,title,metrics in versions:
            entry = {"model":parent,"variant":name,"change":title,
                     **{key:metrics[key] for key in ("best_epoch","best_val_csi","tp","fp","tn","fn",*METRICS)}}
            entry.update({f"delta_{key}":signed_delta(metrics[key],baseline[key])
                          for key in (*METRICS,"fp","fn")})
            rows.append(entry)
    return rows


def export_csv(run,rows,stem="Ablation_summary"):
    with (run/f"{stem}.csv").open("w",encoding="utf-8",newline="") as handle:
        csv_file = csv.DictWriter(handle,fieldnames=list(rows[0]))
        csv_file.writeheader()
        for r in rows:
            csv_file.writerow({k:"NA" if v is None else v for k,v in r.items()})


def number(v,digits,signed=False):
    return "NA" if v is None else format(v,f"{'+' if signed else ''}.{digits}f")


def export_table(run,rows,stem="Ablation_table",focused=False):
    with plt.rc_context(STYLE):
        fig,ax = plt.subplots(figsize=(10,2.6 if focused else 4.15))
        try:
            fig.subplots_adjust(left=.026,right=.982,bottom=.03,top=.96)
            ax.set(xlim=(0,1),ylim=(0,1))
            ax.axis("off")
            title = "ShuffleNet ablation on the MRR-2 internal test set" if focused else (
                "Component ablation on the shared MRR-2 internal test set")
            ax.text(0,.995,title,
                    weight="bold",fontsize=13,va="top")
            columns = (0,.164,.443,.521,.603,.685,.759,.865,.965)
            headers = ("Model","Component ablation","Epoch","CSI","Delta CSI","POD","FAR","Params (M)","ms / batch")
            if focused:
                columns = (0,.315,.4,.485,.568,.647,.722,.793,.886,.965)
                headers = ("Component ablation","Epoch","CSI","Delta CSI","POD","FAR","FP","FN",
                           "Params (M)","ms / batch")
            ax.hlines([.848,.74,.175],0,1,color="black",linewidths=[.9,.5,.9])
            for i,(x,h) in enumerate(zip(columns,headers)):
                ax.text(x,.796,h,ha="left" if i<(1 if focused else 2) else "center",
                        va="center",fontsize=9.4,weight="bold")
            positions = np.linspace(.70,.217,len(rows))
            step = positions[0]-positions[1]
            for j,(row,y) in enumerate(zip(rows,positions)):
                control = row["change"]=="Full model"
                if j and row["model"]!=rows[j-1]["model"]:
                    ax.hlines(y+step/2,0,1,color="#b7bec3",linewidth=.55)
                values = [row["change"],str(row["best_epoch"]),number(row["csi"],4),
                          "-" if control else number(row["delta_csi"],4,True),
                          number(row["pod"],4),number(row["far"],4)]
                if focused:
                    values.extend([str(row["fp"]),str(row["fn"])])
                else:
                    values.insert(0,row["model"] if control else "")
                values.extend([number(row["parameters"]/1e6,3),number(row["latency_ms"],3)])
                for i,(x,v) in enumerate(zip(columns,values)):
                    ax.text(x,y,v,ha="left" if i<(1 if focused else 2) else "center",va="center",fontsize=9.1,
                            weight="bold" if control and i==0 else "normal")
            ax.text(0,.119,"Delta CSI = ablated model minus its full model. Latency is the FP32 mean for 512 windows.",
                    va="top",fontsize=8.6)
            ax.text(0,.057,"Best epoch is selected by validation CSI. Test metrics measure agreement with pseudo-labels.",
                    va="top",fontsize=8.6)
            _save_pair(fig,run/stem)
        finally:
            plt.close(fig)


def control_history(run,parent):
    path = run/"controls"/parent/"history.csv"
    if not path.is_file():
        source = Path(read(run/"config.json")["source_run"])
        shutil.copyfile(source/parent/"history.csv",path)
    return path


def export_curves(run):
    palette = ("#17759b","#3e8758","#c36d12","#9050a2")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1,3,figsize=(10.8,3.25),sharey=True)
        try:
            fig.subplots_adjust(left=.066,right=.983,bottom=.16,top=.9,wspace=.16)
            for axis,parent in zip(axes,MODELS):
                paths = [(control_history(run,parent),"Full model")]
                paths.extend((run/slug/"history.csv",title)
                             for slug,(base,title) in VARIANTS.items() if base==parent)
                for j,(path,label) in enumerate(paths):
                    epoch, raw = read_history(path)
                    values = raw["val_csi"]
                    finite = np.isfinite(values)
                    if finite.any():
                        axis.update_datalim(np.column_stack([epoch[finite],values[finite]]))
                    axis.plot(epoch,smooth_display(values),color=palette[j],lw=1.35,label=label)
                axis.set(xlabel="Epoch",title=parent,xticks=[0,30,60,90,120],xlim=(0,120))
                axis.grid(color="#e1e4e8",lw=.55)
                axis.autoscale_view(scalex=False)
                axis.legend(loc="lower right",fontsize=7)
            axes[0].set_ylabel("Validation CSI")
            _save_pair(fig,run/"Ablation_validation_CSI")
        finally:
            plt.close(fig)


def export_wtc_tex(run,rows):
    variants = [r for r in rows if r["model"]==MODELS[0] and r["variant"]!=MODELS[0]]
    lines = [
        r"% Requires \usepackage{booktabs,graphicx}", r"\begin{table}[tb]", r"\centering",
        r"\caption{Ablation study of WTC-MobResNet.}", r"\label{tab:wtc-ablation}",
        r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
        r"Metric & \shortstack{No residual\\refinement} & \shortstack{No shortcut\\connections} & \shortstack{Standard\\3 $\times$ 3 convolution} \\",
        r"\midrule",
    ]
    for title,key,scale,digits in (
        ("CSI","csi",1,4),("POD","pod",1,4),("FAR","far",1,4),
        ("Parameters (M)","parameters",1e6,3),("Latency (ms)","latency_ms",1,3),
    ):
        cells = [number(r[key]/scale if r[key] is not None else None,digits) for r in variants]
        lines.append(" & ".join([title,*cells])+r" \\")
    lines.extend([r"\bottomrule",r"\end{tabular}}",r"\par\smallskip",
                  r"\parbox{\columnwidth}{\footnotesize Latency is the FP32 mean per batch of 512 windows.}",
                  r"\end{table}"])
    (run/"Table3_WTC.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")


def export_report(run):
    run = Path(run)
    rows = collect(run)
    export_csv(run,rows)
    export_table(run,rows)
    export_curves(run)
    export_wtc_tex(run,rows)
    export_shuffle(run)


def export_shuffle(run):
    rows = collect(run,("ShuffleNet",))
    export_csv(run,rows,stem="ShuffleNet_ablation")
    export_table(run,rows,stem="ShuffleNet_ablation",focused=True)
