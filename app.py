"""Run:  pip install -r requirements.txt  ->  python app.py  ->  open http://localhost:5000
Optional (phones on the same Wi-Fi):  set HOST=0.0.0.0   then   python app.py     (Windows cmd)"""
import math, os, random, threading
import pandas as pd
from flask import Flask, jsonify, request, send_file
from recommender import Recommender, ablation, pool, rated_eval, stability, tune_weights, DEFAULT_W

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
R = Recommender(os.path.join(BASE, "students.csv"), backend="tfidf")   # falls back to TF-IDF if SBERT cannot load
RP = os.environ.get("RATINGS_PATH", os.path.join(BASE, "ratings.csv"))
LOCK = threading.Lock()  
FORM_SECRET = os.environ.get("FORM_SECRET", "")


@app.errorhandler(ValueError)
def bad_request(e):
    return jsonify(error=str(e)), 400


def weights():
    try:
        w = tuple(float(request.args.get(k, d)) for k, d in zip(("w_sem", "w_skill", "w_ctx"), DEFAULT_W))
    except ValueError:
        raise ValueError("weights must be numbers")
    if any((not math.isfinite(x)) or x < 0 for x in w):
        raise ValueError("weights must be finite and >= 0")
    return w


def get_k(default=5):
    try:
        k = int(request.args.get("k", default))
    except ValueError:
        raise ValueError("k must be an integer")
    return max(1, min(k, R.n - 1))


def load_ratings():
    if os.path.exists(RP):
        return pd.read_csv(RP)
    return pd.DataFrame(columns=["student_id", "candidate_id", "rating"])


@app.get("/")
def index():
    return send_file(os.path.join(BASE, "index.html"))


@app.get("/api/students")
def students():
    return jsonify(backend=R.backend, students=[
        {"student_id": s["id"], "name": s["name"], "department": s["dept"], "year": s["year"], "level": s["level"],
         "skills": s["skills"], "interests": s["interests"], "prefs": s["prefs"], "skill_mode": R.mode[i]}
        for i, s in enumerate(R.S)])


@app.get("/api/recommend")
def recommend():
    sid = request.args.get("student_id", "")
    if sid not in R.ids:
        return jsonify(error="unknown student_id"), 404
    return jsonify(student_id=sid, backend=R.backend,
                   results=R.recommend(sid, get_k(), weights(), request.args.get("mode", "hybrid")))


@app.get("/api/evaluation")
def evaluation():
    k = get_k()
    t = ablation(R, k=k, w=weights()).reset_index().rename(columns={"index": "method"})
    return jsonify(backend=R.backend, k=k, n_students=R.n, table=t.to_dict("records"))


@app.get("/api/pool")
def get_pool():
    sid = request.args.get("student_id", "")
    if sid not in R.ids:
        return jsonify(error="unknown student_id"), 404
    i, rt = R.ids.index(sid), load_ratings()
    mine = {r.candidate_id: int(r.rating) for r in rt.itertuples() if r.student_id == sid}
    items = [dict(student_id=R.ids[j], name=R.S[j]["name"], department=R.S[j]["dept"], year=R.S[j]["year"],
                  skills=R.S[j]["skills"], interests=R.S[j]["interests"], rating=mine.get(R.ids[j])) for j in pool(R, i)]
    random.Random(sid).shuffle(items)          # hide method order; scores are never shown
    return jsonify(items=items)


@app.post("/api/rate")
def rate():
    d = request.get_json(silent=True) or {}
    s, c, v = d.get("student_id"), d.get("candidate_id"), d.get("rating")
    if s not in R.ids or c not in R.ids or s == c or isinstance(v, bool) or v not in (1, 2, 3, 4, 5):
        return jsonify(error="bad input"), 400
    with LOCK:                                  # one writer at a time
        rt = load_ratings()
        rt = rt[~((rt.student_id == s) & (rt.candidate_id == c))]
        rt = pd.concat([rt, pd.DataFrame([dict(student_id=s, candidate_id=c, rating=int(v))])])
        rt.to_csv(RP, index=False)
    return jsonify(ok=True, n=len(rt))


@app.get("/api/rated_eval")
def rated():
    k, w, rt = get_k(), weights(), load_ratings()
    st = stability(R, k)
    if rt.empty:
        return jsonify(message=f"No ratings yet. Use the Rate matches tab. (Top-{k} overlap under weight noise: {st:.0%})")
    rows, n = rated_eval(R, rt, k, w)
    if n == 0:
        return jsonify(message=f"{len(rt)} ratings saved, but no student has rated their whole list yet.")
    bw, bn = tune_weights(R, rt, k)
    return jsonify(table=rows, n_complete=n, n_ratings=len(rt), stability=st, best_w=bw, best_ndcg=bn)


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)),
            debug=os.environ.get("DEBUG") == "1")
