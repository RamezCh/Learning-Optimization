"""Put the current forecast code and model (rival_sellout_ml.py, rival_sellout_model.json) into the one-file XGBoost version.
Usage after retraining:  python analytics/ml/rival_sellout_train.py --save analytics/ml/rival_sellout_model.json
                         python analytics/ml/embed_model.py [experiments/duopoly_v80x.py]"""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "experiments", "duopoly_v80x.py")
    s = open(path, encoding="utf-8").read()
    for name, file in (("_RSML_SRC", "rival_sellout_ml.py"), ("_RSML_MODEL_JSON", "rival_sellout_model.json")):
        text = open(os.path.join(HERE, file), encoding="utf-8").read()
        s, n = re.subn(rf"^{name} = .*$", lambda _: f"{name} = {text!r}", s, flags=re.M)
        assert n == 1, name
    open(path, "w", encoding="utf-8").write(s); print("embedded into", os.path.normpath(path))
