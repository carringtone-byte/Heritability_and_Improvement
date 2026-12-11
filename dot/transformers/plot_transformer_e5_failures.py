import json,csv
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
p=Path("transformer_runs/e5_failure_interp")
(p/"Transformer_E5_Failure_Analysis.md").write_bytes(Path("TRANSFORMER_E5_FAILURE_ANALYSIS.md").read_bytes())
d=json.loads((p/"analysis.json").read_text())
fig,(a,b)=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
c=d["children"]
w=[1,.75,.5,.25,.125,0]
a.plot(w,[100*c[f"residual_curve_{i}"] for i in range(6)],"o-",label="Model phase",color="#147b73")
a.plot(w,[100*c[f"oracle_residual_curve_{i}"] for i in range(6)],"s--",label="Oracle phase",color="#b76327")
a.set(xlabel="Fraction of original non-target logits retained",ylabel="Held-out accuracy (%)",title="A. Phase correction vs residual interference",ylim=(0,105))
a.legend(frameon=False);a.grid(alpha=.24)
groups=defaultdict(list)
for r in csv.DictReader((p/"checkpoint_diagnostics.csv").open()):
 if int(r["recipe"])>=0: groups[r["root"]].append(r)
for i,(root,rr) in enumerate(sorted(groups.items())):
 x,y=[100*np.mean([float(r[k]) for r in rr]) for k in ("acc","validated_residual_shrink")]
 b.plot([x,y],[i,i],"-",color="#a7b7bc")
 b.scatter(x,i,color="#273f59",label="Original" if i==0 else None)
 b.scatter(y,i,color="#147b73",label="Validation-selected shrinkage" if i==0 else None)
b.set(yticks=range(len(groups)),yticklabels=sorted(groups),xlim=(10,53),xlabel="Held-out accuracy (%)",ylabel="Independent assessment root",title="B. Shrinkage helped at every root")
b.legend(frameon=False,loc="lower right",fontsize=8);b.grid(axis="x",alpha=.24)
fig.savefig(p/"Transformer_E5_Failure_Figure.png",dpi=180)
with ZipFile(p/"Transformer_E5_Failure_Evidence.zip","w",ZIP_DEFLATED) as z:
 for name in ("Transformer_E5_Failure_Analysis.md","Transformer_E5_Failure_Figure.png","checkpoint_diagnostics.csv","analysis.json"):
  z.write(p/name,name)
 z.write("diagnose_transformer_e5_failures.py")
 z.write("plot_transformer_e5_failures.py")
 z.write("TRANSFORMER_E5_FAILURE_ANALYSIS.md")
with ZipFile(p/"Transformer_E5_Failure_Evidence.zip") as z: assert z.testzip() is None
