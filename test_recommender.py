"""Run:  python test_recommender.py     (uses the TF-IDF backend, so no model download is needed)"""
import os, tempfile, numpy as np, pandas as pd
from recommender import Recommender, proxy_metrics, DEFAULT_W

BASE = os.path.dirname(os.path.abspath(__file__))
R = Recommender(os.path.join(BASE, "students.csv"), backend="tfidf")
ok = lambda name: print("PASS", name)

assert R.n == 19; ok("loads 19 students")
for w in [DEFAULT_W, (0, 0, 0), (1, 0, 0), (0, 0, 1), (-5, 2, 1), (np.nan, 1, 1)]:
    T = R.topk(R.matrix(w), 5)
    assert all(i not in T[i] for i in range(R.n))
ok("a student is never their own match (incl. all-zero / negative / NaN weights)")
for M in (R.SEM, R.SKILL, R.CTX):
    assert M.min() >= 0 and M.max() <= 1 + 1e-9
ok("semantic, skill and context scores all lie in [0, 1]")
assert np.allclose(R.SEM, R.SEM.T) and np.allclose(R.CTX, R.CTX.T) and np.allclose(R.SIM, R.SIM.T)
ok("semantic, context and skill-similarity are symmetric")
assert (R.topk(R.matrix((0, 0, 0)), 5) == R.topk(R.matrix(DEFAULT_W), 5)).all()
ok("all-zero weights fall back to the default ranking")
recs = R.recommend("S001", 5)
assert len(recs) == 5 and len({r["student_id"] for r in recs}) == 5
assert [r["score"] for r in recs] == sorted([r["score"] for r in recs], reverse=True)
w = R.weights(DEFAULT_W); r = recs[0]
assert abs(r["score"] - (w[0] * r["semantic"] + w[1] * r["skill"] + w[2] * r["context"])) < 1e-3
ok("Top-K is unique, sorted, and score = weighted sum of the three shown scores")
assert len(R.recommend("S001", 99)) == R.n - 1
ok("k larger than the cohort is clamped")
m = proxy_metrics(R, R.matrix(), 5)
assert all(0 <= v <= 1 for v in m.values()); ok("evaluation indicators lie in [0, 1]")
from recommender import norm_dept
assert norm_dept("CSE (AI & ML)") == norm_dept("Computer Science & Engineering") == norm_dept("CSE (Data Science)")
ok("CSE branch names are treated as one department")

tmp = os.path.join(tempfile.mkdtemp(), "t.csv")
rows = [("A", "Python", "Different Skill Set"), ("B", "Python;SQL", "Different Skill Set"), ("C", "Python", "Different Skill Set")]
pd.DataFrame([dict(student_id=i, name=i, skills=s, skill_level="Beginner", interests="AI", project_area="AI",
                   academic_context="CSE; 4th Year; Hackathons", collaboration_preferences=p) for i, s, p in rows]).to_csv(tmp, index=False)
T = Recommender(tmp, backend="tfidf")
assert T.SKILL[0, 1] == 0.5 and T.SKILL[0, 2] == 0.0
ok("complementarity: the match who has a skill you lack scores higher")
bad = pd.read_csv(tmp).drop(columns=["skills"]); bad.to_csv(tmp, index=False)
try:
    Recommender(tmp, backend="tfidf"); raise SystemExit("FAIL: missing column not detected")
except ValueError:
    ok("a students file with a missing column is rejected with a clear error")
print("\nALL TESTS PASSED")
