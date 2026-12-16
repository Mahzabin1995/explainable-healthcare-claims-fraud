import argparse
from pathlib import Path
from .demo import make_demo
from .train import run
from .explain import explain

def main():
    p=argparse.ArgumentParser(description="Synthetic healthcare claims XAI research workflow")
    sub=p.add_subparsers(dest="command",required=True)
    d=sub.add_parser("demo");d.add_argument("--out",type=Path,required=True);d.add_argument("--rows",type=int,default=500);d.add_argument("--seed",type=int,default=42)
    t=sub.add_parser("train");t.add_argument("--csv",type=Path,required=True);t.add_argument("--out",type=Path,required=True)
    t.add_argument("--kind",choices=["generated_demo","kaggle_synthetic"],required=True)
    t.add_argument("--stage",choices=["screening","retrospective"],default="screening")
    t.add_argument("--split",choices=["stratified","provider","temporal"],default="stratified")
    t.add_argument("--balance",choices=["weighted","smotenc","none"],default="weighted")
    t.add_argument("--models",nargs="+",choices=["lr","dt","rf","svm","xgb"],default=["lr","dt","rf","svm"])
    t.add_argument("--folds",type=int,default=5);t.add_argument("--boot",type=int,default=500);t.add_argument("--seed",type=int,default=42)
    t.add_argument("--select",action="store_true");t.add_argument("--quick",action="store_true")
    e=sub.add_parser("explain");e.add_argument("--csv",type=Path,required=True);e.add_argument("--run",type=Path,required=True);e.add_argument("--max-rows",type=int,default=200)
    a=p.parse_args()
    if a.command=="demo":
        if a.out.exists(): raise FileExistsError(a.out)
        a.out.parent.mkdir(parents=True,exist_ok=True);make_demo(a.rows,a.seed).to_csv(a.out,index=False)
        print(f"Generated artificial smoke fixture: {a.out}")
    elif a.command=="train":
        r=run(a.csv,a.out,stage=a.stage,split=a.split,balance=a.balance,models=tuple(a.models),
              folds=a.folds,boot=a.boot,seed=a.seed,kind=a.kind,quick=a.quick,select=a.select)
        print(f"{r['data_kind']}: trained. CV-selected model: {r['selected_model']}. Results: {a.out}")
    else: explain(a.csv,a.run,a.max_rows)

if __name__=="__main__": main()
