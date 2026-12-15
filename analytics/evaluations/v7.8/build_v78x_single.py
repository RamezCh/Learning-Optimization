"""Build one-file v7.8x (the platform takes only duopoly.py): duopoly_v78x.py with rival_sellout_ml.py and the model inlined.
Output: analytics/experiments/duopoly_v78x_single.py (upload it as duopoly.py)."""
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
EXP = os.path.join(ROOT, "analytics", "experiments")
s = open(os.path.join(EXP, "duopoly_v78x.py")).read()
src = open(os.path.join(EXP, "rival_sellout_ml.py")).read()
model = open(os.path.join(EXP, "rival_sellout_model.json")).read()
a = """    import os as _os, sys as _sys
    _here = _os.path.dirname(_os.path.abspath(__file__))
    if _here not in _sys.path:
        _sys.path.append(_here)                     # the platform puts all uploaded files in one directory
    import rival_sellout_ml as _RSML
except Exception:"""
b = """    import sys as _sys, types as _types
    _m = _types.ModuleType("rival_sellout_model")   # one-file upload: model and forecast code inlined below
    _m.MODEL_JSON = _RSML_MODEL_JSON
    _sys.modules.setdefault("rival_sellout_model", _m)
    _RSML = _types.ModuleType("rival_sellout_ml")
    _RSML.__file__ = "__inline__/rival_sellout_ml.py"
    exec(compile(_RSML_SRC, "rival_sellout_ml.py", "exec"), _RSML.__dict__)
except Exception:"""
assert s.count(a) == 1
s = s.replace(a, b)
s = s.replace("Upload together with rival_sellout_ml.py and rival_sellout_model.json (same folder). Without them it runs as v7.8.",
              "One-file version: rival_sellout_ml.py and the XGBoost model are inlined at the end of the file. Without xgboost it runs as v7.8.")
anchor = "ML_RIVAL_SELLOUT = True\n"
s = s.replace(anchor, anchor + "_RSML_SRC = " + repr(src) + "\n_RSML_MODEL_JSON = " + repr(model) + "\n", 1)
open(os.path.join(EXP, "duopoly_v78x_single.py"), "w").write(s)
print("written", len(s))
