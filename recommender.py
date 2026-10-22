"""Hybrid student-collaboration recommender: semantic (SBERT) + skill + context.

    score(i, j) = w_sem * SEM[i, j] + w_skill * SKILL[i, j] + w_ctx * CTX[i, j]

All three components are in [0, 1]. Weights are non-negative and rescaled to sum to 1
(all-zero weights fall back to the defaults). A student is never recommended to themselves.
"""
import re
import numpy as np
import pandas as pd

REQUIRED = ["student_id", "name", "skills", "skill_level", "interests", "project_area",
            "academic_context", "collaboration_preferences"]
DEFAULT_W = (0.4, 0.3, 0.3)
SINGLE = {"semantic": (1, 0, 0), "skill": (0, 1, 0), "context": (0, 0, 1)}
MODES = ["hybrid", "semantic", "skill", "context"]
SYN = [("artificial intelligence", "ai"), ("machine learning", "ml"), ("ai/ml", "ai ml"),
       ("computer vision", "cv"), ("natural language processing", "nlp")]


def split(s):
    if s is None or pd.isna(s):
        return []
    return [x.strip() for x in str(s).split(";") if x.strip()]


def jac(a, b):
    a, b = {x.lower() for x in a}, {x.lower() for x in b}
    u = a | b
    return len(a & b) / len(u) if u else 0.0


def norm_text(t):
    t = t.lower()
    for a, b in SYN:
        t = t.replace(a, b)
    return t


def norm_dept(d):
    """'CSE (AI & ML)', 'CSE (Data Science)' and 'Computer Science & Engineering' are one department."""
    d = d.strip().lower()
    return "cse" if d.startswith("cse") or "computer science" in d else d


class Recommender:
    def __init__(self, csv="students.csv", backend="sbert", model="all-MiniLM-L6-v2", calibrate=True):
        df = pd.read_csv(csv)
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise ValueError(f"students file is missing columns: {missing}")
        if df["student_id"].duplicated().any():
            raise ValueError("duplicate student_id values in students file")
        if len(df) < 3:
            raise ValueError("need at least 3 students")
        self.df = df
        self.S = [self._parse(r) for r in df.to_dict("records")]
        self.n = len(self.S)
        self.ids = [s["id"] for s in self.S]
        self.backend = backend
        self.calibrated = calibrate
        self.SEM_RAW = self._semantic(backend, model)
        self.SEM = self._calibrate(self.SEM_RAW) if calibrate else self.SEM_RAW
        self.SIM, self.COMP, self.SKILL, self.mode = self._skill()
        self.CTX = self._context()

    # ---------- preprocessing ----------
    @staticmethod
    def _parse(r):
        ctx = split(r["academic_context"])
        yr = next((x for x in ctx if "year" in x.lower()), "")
        m = re.search(r"\d", yr)
        return dict(id=str(r["student_id"]), name=str(r["name"]), skills=split(r["skills"]),
                    level=str(r["skill_level"]), interests=split(r["interests"]),
                    area=str(r["project_area"]), dept=ctx[0] if ctx else "",
                    year=int(m.group()) if m else None,
                    activities=[x for x in ctx[1:] if x != yr],
                    prefs=split(r["collaboration_preferences"]))

    # ---------- 1. semantic ----------
    def _semantic(self, backend, model):
        if backend == "sbert":
            try:
                from sentence_transformers import SentenceTransformer
                texts = [f"Interests: {', '.join(s['interests'])}. Project area: {s['area']}. "
                         f"Skills: {', '.join(s['skills'])}." for s in self.S]
                E = SentenceTransformer(model).encode(texts, normalize_embeddings=True)
                return np.clip(E @ E.T, 0, 1)
            except Exception as e:
                print(f"[warn] SBERT unavailable ({e.__class__.__name__}); falling back to TF-IDF")
                self.backend = "tfidf"
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        docs = [norm_text(" ".join(s["interests"] * 2 + [s["area"]] + s["skills"])) for s in self.S]
        return cosine_similarity(TfidfVectorizer(token_pattern=r"[a-z0-9+#]+").fit_transform(docs))

    @staticmethod
    def _calibrate(M):
        """Cohort calibration: rescale the semantic scores of all different-student pairs to [0, 1].
        SBERT scores every pair of similar-domain profiles as very similar (e.g. 0.85-0.95); without
        this the semantic signal barely separates candidates and its weight has almost no effect."""
        off = M[~np.eye(len(M), dtype=bool)]
        lo, hi = off.min(), off.max()
        C = (M - lo) / (hi - lo) if hi > lo else np.zeros_like(M)
        np.fill_diagonal(C, 1.0)
        return np.clip(C, 0, 1)

    # ---------- 2. skill (similarity vs complementarity, per student preference) ----------
    def _skill(self):
        n = self.n
        SIM, COMP, SK, mode = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n)), []
        for i, a in enumerate(self.S):
            p = " ".join(a["prefs"]).lower()
            wc, ws = bool(re.search(r"different skill|complementary", p)), "similar skills" in p
            mode.append("complementary" if wc and not ws else "similar" if ws and not wc else "blend")
            for j, b in enumerate(self.S):
                SIM[i, j] = jac(a["skills"], b["skills"])
                new = {x.lower() for x in b["skills"]} - {x.lower() for x in a["skills"]}
                COMP[i, j] = len(new) / len(b["skills"]) if b["skills"] else 0.0
            SK[i] = COMP[i] if mode[i] == "complementary" else SIM[i] if mode[i] == "similar" else (SIM[i] + COMP[i]) / 2
        return SIM, COMP, SK, mode

    # ---------- 3. context ----------
    def _context(self):
        C = np.zeros((self.n, self.n))
        for i, a in enumerate(self.S):
            for j, b in enumerate(self.S):
                yr = 1 - abs(a["year"] - b["year"]) / 3 if a["year"] and b["year"] else 0.5
                C[i, j] = (0.35 * jac(a["prefs"], b["prefs"])
                           + 0.25 * (a["area"].lower() == b["area"].lower())
                           + 0.15 * jac(a["activities"], b["activities"])
                           + 0.10 * (norm_dept(a["dept"]) == norm_dept(b["dept"]))
                           + 0.15 * max(0.0, yr))
        return C

    # ---------- fusion ----------
    @staticmethod
    def weights(w=DEFAULT_W, mode="hybrid"):
        if mode in SINGLE:
            return np.array(SINGLE[mode], float)
        if mode != "hybrid":
            raise ValueError(f"unknown mode '{mode}'")
        w = np.clip(np.nan_to_num(np.asarray(w, float)), 0, None)
        return w / w.sum() if w.sum() > 0 else np.array(DEFAULT_W)

    def matrix(self, w=DEFAULT_W, mode="hybrid"):
        w = self.weights(w, mode)
        M = w[0] * self.SEM + w[1] * self.SKILL + w[2] * self.CTX
        np.fill_diagonal(M, -1.0)          # a student is never their own match
        return M

    def topk(self, M, k=5):
        k = max(1, min(int(k), self.n - 1))
        return np.argsort(-M, axis=1, kind="stable")[:, :k]

    def recommend(self, student_id, k=5, w=DEFAULT_W, mode="hybrid"):
        if student_id not in self.ids:
            raise ValueError("unknown student_id")
        i = self.ids.index(student_id); a = self.S[i]; M = self.matrix(w, mode)
        low = lambda xs: {y.lower() for y in xs}
        out = []
        for j in self.topk(M, k)[i]:
            b = self.S[j]
            sh = [x for x in a["interests"] if x.lower() in low(b["interests"])]
            new = [x for x in b["skills"] if x.lower() not in low(a["skills"])]
            cp = [x for x in a["prefs"] if x.lower() in low(b["prefs"])]
            why = " ".join(filter(None, [f"Shared interests: {', '.join(sh[:4])}." if sh else "",
                                         f"Brings skills you lack: {', '.join(new[:4])}." if new else "",
                                         f"Same project area ({b['area']})." if a["area"].lower() == b["area"].lower() else "",
                                         f"Both want: {', '.join(cp[:3])}." if cp else ""]))
            out.append(dict(student_id=b["id"], name=b["name"], score=round(float(M[i, j]), 4),
                            semantic=round(float(self.SEM[i, j]), 4), skill=round(float(self.SKILL[i, j]), 4),
                            context=round(float(self.CTX[i, j]), 4), skill_mode=self.mode[i],
                            department=b["dept"], year=b["year"], why=why or "Weak overlap."))
        return out


# ---------------- evaluation (label-free indicators) ----------------
def proxy_metrics(R, M, k=5):
    """Quality indicators for a score matrix M over every student's Top-K list.
    NOTE: all indicators are derived from the same profile fields the model uses, so they check
    internal consistency and balance, not real-world accuracy. Only human ratings are independent."""
    T = R.topk(M, k); rows = np.arange(R.n)[:, None]
    int_rel = np.mean([[jac(R.S[i]["interests"], R.S[j]["interests"]) for j in T[i]] for i in range(R.n)])
    pref_ov = np.mean([[jac(R.S[i]["prefs"], R.S[j]["prefs"]) for j in T[i]] for i in range(R.n)])
    recip = np.mean([[i in T[j] for j in T[i]] for i in range(R.n)])
    return {"InterestRelevance": int_rel, "PrefOverlap": pref_ov,
            "SkillPrefFit": R.SKILL[rows, T].mean(), "Context": R.CTX[rows, T].mean(),
            "Coverage": len(set(T.ravel())) / R.n, "Reciprocity": recip}


def _random_matrix(rng, n):
    M = rng.random((n, n)); np.fill_diagonal(M, -1.0); return M


def ablation(R, k=5, w=DEFAULT_W, seeds=200):
    rows = {m: proxy_metrics(R, R.matrix(w, m), k) for m in ["semantic", "skill", "context", "hybrid"]}
    rng = np.random.default_rng(0)
    rows["random (baseline)"] = pd.DataFrame([proxy_metrics(R, _random_matrix(rng, R.n), k) for _ in range(seeds)]).mean().to_dict()
    return pd.DataFrame(rows).T.round(3)


def significance_vs_random(R, k=5, w=DEFAULT_W, seeds=500):
    """How many random-ranking standard deviations the hybrid is above random, per indicator."""
    h = pd.Series(proxy_metrics(R, R.matrix(w), k)); rng = np.random.default_rng(1)
    d = pd.DataFrame([proxy_metrics(R, _random_matrix(rng, R.n), k) for _ in range(seeds)])
    return pd.DataFrame({"hybrid": h, "random_mean": d.mean(), "random_sd": d.std(),
                         "z_score": (h - d.mean()) / d.std(), "p(random>=hybrid)": (d >= h).mean()}).round(3)


def stability(R, k=5, trials=30, seed=0):
    """Mean Top-K overlap with the default ranking when every weight is perturbed by +-30%."""
    rng = np.random.default_rng(seed); base = R.topk(R.matrix(), k); ov = []
    for _ in range(trials):
        T = R.topk(R.matrix(np.array(DEFAULT_W) * rng.uniform(.7, 1.3, 3)), k)
        ov.append(np.mean([len(set(base[i]) & set(T[i])) / base.shape[1] for i in range(R.n)]))
    return float(np.mean(ov))


# ------- human-rating evaluation (independent of the model's own formulas) -------
def rating_sheet(R, k=5, w=DEFAULT_W):
    T = R.topk(R.matrix(w), k)
    return pd.DataFrame([dict(student_id=R.ids[i], candidate_id=R.ids[j], rank=r + 1, rating="")
                         for i in range(R.n) for r, j in enumerate(T[i])])


def pool(R, i, k=5, w=DEFAULT_W):
    """Pooling (standard IR practice): union of every method's Top-K for student i."""
    s = set()
    for m in MODES:
        s |= set(R.topk(R.matrix(w, m), k)[i].tolist())
    return sorted(s)


def student_metrics(R, M, ratings, k=5, thr=4):
    """Per-student (Precision@K, NDCG@K); only students whose Top-K is fully rated."""
    lut = {(r.student_id, r.candidate_id): float(r.rating) for r in ratings.itertuples()}
    T = R.topk(M, k); out = {}
    for i, sid in enumerate(R.ids):
        rel = [lut.get((sid, R.ids[j])) for j in T[i]]
        if any(x is None for x in rel):
            continue
        dcg = sum((2 ** x - 1) / np.log2(r + 2) for r, x in enumerate(rel))
        ideal = sorted([v for (s_, _), v in lut.items() if s_ == sid], reverse=True)[:T.shape[1]]
        idcg = sum((2 ** x - 1) / np.log2(r + 2) for r, x in enumerate(ideal))
        out[sid] = (float(np.mean([x >= thr for x in rel])), dcg / idcg if idcg else 0.0)
    return out


def precision_ndcg(R, M, ratings, k=5, thr=4):
    d = student_metrics(R, M, ratings, k, thr)
    return {"Precision@K": np.mean([v[0] for v in d.values()]) if d else np.nan,
            "NDCG@K": np.mean([v[1] for v in d.values()]) if d else np.nan}


def rated_eval(R, ratings, k=5, w=DEFAULT_W, boot=1000, seed=0):
    """Method comparison on human ratings + paired-bootstrap 95% CI of (hybrid - method) NDCG."""
    ratings = ratings.copy(); ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce")
    ratings = ratings.dropna(subset=["rating"])
    per = {m: student_metrics(R, R.matrix(w, m), ratings, k) for m in MODES}
    common = sorted(set.intersection(*[set(d) for d in per.values()]))
    rng, rows = np.random.default_rng(seed), []
    for m in MODES:
        p = np.array([per[m][s][0] for s in common]); n = np.array([per[m][s][1] for s in common])
        row = {"method": m, "Precision@K": float(p.mean()) if len(p) else None, "NDCG@K": float(n.mean()) if len(n) else None}
        if m != "hybrid" and len(common) > 1:
            d = np.array([per["hybrid"][s][1] for s in common]) - n
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(boot)]
            row["hybrid minus this (NDCG, 95% CI)"] = f"{d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"
        rows.append(row)
    return rows, len(common)


def tune_weights(R, ratings, k=5, step=0.1):
    """Grid-search (w_sem, w_skill, w_ctx) maximising NDCG@K on human ratings."""
    ratings = ratings.copy(); ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce")
    ratings = ratings.dropna(subset=["rating"])
    best = (None, -1.0); g = np.arange(0, 1 + 1e-9, step)
    for a in g:
        for b in g:
            c = 1 - a - b
            if c < -1e-9:
                continue
            s = precision_ndcg(R, R.matrix((a, b, max(c, 0))), ratings, k)["NDCG@K"]
            if s == s and s > best[1]:
                best = ((round(a, 2), round(b, 2), round(max(c, 0), 2)), s)
    return best
