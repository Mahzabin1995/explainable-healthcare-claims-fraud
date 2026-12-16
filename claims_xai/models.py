"""Model families and fold-local transformations, with optional mixed-type SMOTENC."""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.feature_selection import SelectFromModel

def build(name,nums,cats,seed,balance,select=False,quick=False):
    weighted="balanced" if balance=="weighted" else None
    trees=40 if quick else 300
    if name=="lr": model=LogisticRegression(max_iter=1000,class_weight=weighted,random_state=seed)
    elif name=="dt": model=DecisionTreeClassifier(max_depth=8,min_samples_leaf=5,class_weight=weighted,random_state=seed)
    elif name=="rf": model=RandomForestClassifier(n_estimators=trees,min_samples_leaf=2,class_weight=weighted,random_state=seed,n_jobs=1)
    elif name=="svm": model=SVC(C=1,probability=True,class_weight=weighted,random_state=seed)
    elif name=="xgb":
        try: from xgboost import XGBClassifier
        except ImportError as e: raise RuntimeError("Install requirements-full.txt for XGBoost") from e
        model=XGBClassifier(n_estimators=trees,max_depth=4,learning_rate=.05,subsample=.8,
            colsample_bytree=.8,eval_metric="logloss",random_state=seed,n_jobs=1)
    else: raise ValueError(f"Unknown model: {name}")
    numerical=Pipeline([("impute",SimpleImputer(strategy="median",keep_empty_features=True)),("scale",StandardScaler())])
    if balance=="smotenc":
        try:
            from imblearn.over_sampling import SMOTENC
            from imblearn.pipeline import Pipeline as ImbPipeline
        except ImportError as e: raise RuntimeError("Install requirements-full.txt for SMOTENC") from e
        # Impute/scale, encode categories as integer values, SMOTENC within train fold,
        # then one-hot encode. Never interpolate binary one-hot indicators.
        categorical=Pipeline([("impute",SimpleImputer(strategy="most_frequent",keep_empty_features=True)),
           ("ordinal",OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1))])
        pre=ColumnTransformer([("num",numerical,nums),("cat",categorical,cats)],sparse_threshold=0)
        cat_idx=list(range(len(nums),len(nums)+len(cats)))
        post=ColumnTransformer([("num","passthrough",list(range(len(nums)))),
            ("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat_idx)],
            sparse_threshold=0)
        steps=[("pre",pre),("balance",SMOTENC(categorical_features=cat_idx,random_state=seed,k_neighbors=3)),("post",post)]
        pipe=ImbPipeline
    elif balance in {"weighted","none"}:
        categorical=Pipeline([("impute",SimpleImputer(strategy="most_frequent",keep_empty_features=True)),
            ("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))])
        pre=ColumnTransformer([("num",numerical,nums),("cat",categorical,cats)],sparse_threshold=0)
        steps=[("pre",pre)]; pipe=Pipeline
    else: raise ValueError("Unknown balance mode")
    if select:
        steps.append(("select",SelectFromModel(RandomForestClassifier(n_estimators=80,random_state=seed,n_jobs=1),threshold="median")))
    return pipe(steps+[("model",model)])

def transformed_and_names(pipe, x):
    a=pipe.named_steps["pre"].transform(x)
    names=pipe.named_steps["pre"].get_feature_names_out()
    if "post" in pipe.named_steps:
        a=pipe.named_steps["post"].transform(a)
        names=pipe.named_steps["post"].get_feature_names_out(names)
    if "select" in pipe.named_steps:
        sel=pipe.named_steps["select"]; a=sel.transform(a); names=names[sel.get_support()]
    return a,names
