# Hybrid Student Collaboration Recommender

Semantic (SBERT) + Skill (similar / complementary) + Context matching, served by a Flask back end
with a browser front end.

## Files
| File | Role |
|---|---|
| recommender.py | The model, plus the evaluation functions |
| app.py | Flask server (API + serves the page) |
| index.html | The website (3 tabs: Recommendations, Evaluation, Rate matches) |
| students.csv | Dataset: 19 student profiles |
| student_collab_notebook.ipynb | Colab experiments for the report |
| test_recommender.py | Automatic checks of the model (run: python test_recommender.py) |
| requirements.txt | Libraries |
| ratings.csv | Created automatically when students rate matches |

## Run
    pip install -r requirements.txt
    python app.py              # open http://localhost:5000  (badge should say "semantic: SBERT")
    python test_recommender.py # optional: 11 automatic checks

Phones on the same Wi-Fi (Windows cmd):  set HOST=0.0.0.0   then   python app.py

## Method
score(i, j) = w_sem x Semantic + w_skill x Skill + w_ctx x Context, all three in [0, 1],
weights non-negative and rescaled to sum to 1 (all zero -> defaults 0.4 / 0.3 / 0.3).
- Semantic: SBERT all-MiniLM-L6-v2 cosine of interests + project area + skills, rescaled across the cohort.
- Skill: overlap, complementarity (share of the other student's skills you lack) or their average,
  chosen per student from their stated preference.
- Context: 35% preferences, 25% project area, 15% activities, 10% department, 15% year closeness.
- A student is never recommended to themselves.

## Evaluation
- Ablation: semantic only / skill only / context only / hybrid / random, on six indicators
  (InterestRelevance, PrefOverlap, SkillPrefFit, Context, Coverage, Reciprocity).
- Significance versus random (z-score over 500 random rankings), weight sensitivity, stability under +-30% weight noise.
- Precision@K / NDCG@K from student ratings (optional): pooled lists, paired-bootstrap CI, grid-searched weights.

## Honest limitations
- 19 students, mostly AI/ML: pilot scale.
- Indicators come from the same profile fields as the model: consistency checks, not accuracy.
  Only human ratings are independent evidence.
- Content-based scorer with hand-set weights, not a trained model.
- skill_level is displayed but not scored (one label per student cannot express per-skill proficiency).
- Coverage is below random by design (a ranking that recommends everyone equally is random).
- The ratings page has no login: a student could rate as someone else.
