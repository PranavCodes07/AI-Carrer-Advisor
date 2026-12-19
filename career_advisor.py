"""
AI Career Recommendation System  (single-file version)
=======================================================
A student describes their interests, favourite subjects and skills in plain English.
The system suggests a suitable career area and the best-matching careers.

AI domains used
  * NLP               text cleaning, synonyms, TF-IDF vectors, cosine similarity, text classification
  * Machine Learning  Logistic Regression (supervised), TruncatedSVD (dimensionality reduction)
  * Data Science      pandas analysis, charts, evaluation (accuracy, confusion matrix, top-3 hit rate)

How to run (Python 3.13, Windows)
  1. Install the libraries once, in Command Prompt:
         py -3.13 -m pip install pandas numpy scikit-learn matplotlib
  2. Run this file: open it in IDLE and press F5, or in Command Prompt:
         py -3.13 career_advisor.py
     Optional: skip the questions with
         py -3.13 career_advisor.py --text "I love maths and coding"
"""
import argparse
import os
import random
import re
from collections import Counter

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

# charts are saved in a "charts" folder next to this file
BASE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
CHARTS = os.path.join(BASE, "charts")
os.makedirs(CHARTS, exist_ok=True)


# =====================================================================================
# DATA: the career database and the simulated student profiles
# =====================================================================================
# (career, area, school subjects, skills, interests, description, study path)
CAREERS = [
    # ---------------------------------------------------------------- Technology
    ("Software Developer", "Technology", "computer science; mathematics; english",
     "programming; problem solving; logical thinking; debugging; teamwork; attention to detail",
     "coding; apps; websites; computers; technology; puzzles; building software",
     "Designs, builds and tests software, apps and websites.",
     "Bachelor's in Computer Science or IT, plus coding projects and internships"),
    ("Data Scientist", "Technology", "mathematics; statistics; computer science",
     "statistics; programming; data analysis; critical thinking; visualization; curiosity",
     "data; patterns; numbers; research; graphs; prediction; machine learning",
     "Finds patterns in data and builds models that predict outcomes.",
     "Bachelor's in Statistics, Maths or Computer Science, then data science courses"),
    ("AI Engineer", "Technology", "computer science; mathematics; physics",
     "machine learning; programming; algorithms; research; problem solving; mathematics",
     "artificial intelligence; robots; chatbots; automation; technology; innovation",
     "Builds intelligent systems such as chatbots, image recognition and recommendation engines.",
     "Bachelor's in Computer Science or AI, then specialise in machine learning"),
    ("Cybersecurity Analyst", "Technology", "computer science; mathematics",
     "networking; ethical hacking; problem solving; attention to detail; analytical thinking; curiosity",
     "hacking; security; computers; puzzles; protecting data; investigation",
     "Protects computers, networks and data from cyber attacks.",
     "Bachelor's in Computer Science or IT, plus security certifications"),
    ("Game Developer", "Technology", "computer science; mathematics; art",
     "programming; creativity; storytelling; teamwork; problem solving; design",
     "video games; animation; coding; stories; technology; imagination",
     "Builds video games by combining code, art and story.",
     "Degree in Computer Science or Game Design, plus a portfolio of small games"),
    # ---------------------------------------------------------------- Engineering
    ("Mechanical Engineer", "Engineering", "physics; mathematics; chemistry",
     "problem solving; technical drawing; mathematics; creativity; teamwork; analytical thinking",
     "machines; engines; cars; tools; building; how things work",
     "Designs and improves machines, engines and manufacturing systems.",
     "Bachelor's in Mechanical Engineering"),
    ("Civil Engineer", "Engineering", "physics; mathematics; geography",
     "planning; technical drawing; leadership; problem solving; teamwork; project management",
     "buildings; bridges; roads; construction; cities; design",
     "Plans and builds bridges, roads, buildings and water systems.",
     "Bachelor's in Civil Engineering"),
    ("Electrical Engineer", "Engineering", "physics; mathematics; computer science",
     "circuit design; troubleshooting; mathematics; analytical thinking; problem solving; attention to detail",
     "electronics; circuits; power; gadgets; renewable energy; tinkering",
     "Designs electrical systems, electronics and power networks.",
     "Bachelor's in Electrical or Electronics Engineering"),
    ("Aerospace Engineer", "Engineering", "physics; mathematics; chemistry",
     "mathematics; modelling; problem solving; teamwork; research; precision",
     "aeroplanes; rockets; space; flying; drones; astronomy",
     "Designs aircraft, rockets and satellites.",
     "Bachelor's in Aerospace Engineering"),
    ("Robotics Engineer", "Engineering", "physics; mathematics; computer science",
     "programming; electronics; problem solving; creativity; teamwork; design",
     "robots; machines; automation; drones; building; gadgets",
     "Designs and programs robots for factories, hospitals and homes.",
     "Bachelor's in Robotics, Mechatronics or Electronics Engineering"),
    # ---------------------------------------------------------------- Healthcare & Life Sciences
    ("Doctor", "Healthcare & Life Sciences", "biology; chemistry; physics",
     "empathy; communication; memory; decision making; stamina; teamwork",
     "helping people; human body; medicine; health; hospitals; saving lives",
     "Diagnoses and treats illnesses and injuries.",
     "Medical degree (MBBS or equivalent), then specialisation"),
    ("Nurse", "Healthcare & Life Sciences", "biology; chemistry",
     "empathy; communication; patience; teamwork; first aid; responsibility",
     "caring; patients; hospitals; helping people; health",
     "Cares for patients, assists doctors and promotes health.",
     "Bachelor's in Nursing"),
    ("Pharmacist", "Healthcare & Life Sciences", "chemistry; biology; mathematics",
     "attention to detail; memory; communication; accuracy; analytical thinking",
     "medicines; drugs; chemistry; health; laboratory",
     "Prepares medicines and advises people on using them safely.",
     "Bachelor's in Pharmacy"),
    ("Biotechnologist", "Healthcare & Life Sciences", "biology; chemistry; mathematics",
     "laboratory skills; research; analytical thinking; patience; attention to detail; data analysis",
     "genes; DNA; laboratory; experiments; vaccines; microbes; innovation",
     "Uses living cells and DNA to create medicines, foods and materials.",
     "Bachelor's in Biotechnology or Life Sciences, then a research degree"),
    ("Veterinarian", "Healthcare & Life Sciences", "biology; chemistry",
     "empathy; patience; communication; decision making; observation",
     "animals; pets; nature; wildlife; farms; caring",
     "Treats animals and protects their health.",
     "Degree in Veterinary Science"),
    # ---------------------------------------------------------------- Business & Finance
    ("Chartered Accountant", "Business & Finance", "accountancy; mathematics; economics; business studies",
     "accuracy; analytical thinking; attention to detail; ethics; mathematics; time management",
     "numbers; money; taxes; auditing; spreadsheets; business",
     "Manages accounts, taxes and audits for people and companies.",
     "Commerce background, then a professional accounting qualification"),
    ("Financial Analyst", "Business & Finance", "economics; mathematics; accountancy; statistics",
     "analytical thinking; spreadsheets; communication; research; decision making",
     "stock market; investing; money; economy; numbers; trends",
     "Studies markets and companies to guide investment decisions.",
     "Bachelor's in Finance, Economics or Commerce; MBA or CFA"),
    ("Marketing Manager", "Business & Finance", "business studies; english; psychology",
     "communication; creativity; persuasion; social media; leadership; research",
     "advertising; brands; social media; trends; people; storytelling",
     "Plans campaigns that promote products and understand customers.",
     "Bachelor's in Business or Marketing, then MBA"),
    ("Entrepreneur", "Business & Finance", "business studies; economics; english",
     "leadership; risk taking; creativity; communication; problem solving; negotiation",
     "startups; business; innovation; ideas; selling; independence",
     "Starts and runs a new business from an idea.",
     "Any degree plus business experience, internships and startup projects"),
    ("Economist", "Business & Finance", "economics; mathematics; statistics",
     "analytical thinking; research; writing; data analysis; critical thinking",
     "economy; policy; markets; trade; society; data",
     "Studies how money, trade and policy shape societies.",
     "Bachelor's in Economics, then Master's"),
    # ---------------------------------------------------------------- Creative & Media
    ("Graphic Designer", "Creative & Media", "art; computer science; english",
     "creativity; design; drawing; communication; attention to detail; software",
     "drawing; painting; colours; posters; logos; digital art",
     "Creates visual designs for brands, posters and websites.",
     "Degree or diploma in Design or Fine Arts, plus a portfolio"),
    ("UI/UX Designer", "Creative & Media", "art; computer science; psychology",
     "design; empathy; creativity; research; prototyping; communication",
     "apps; websites; user experience; sketching; technology; problem solving",
     "Designs how apps and websites look and feel to use.",
     "Degree in Design or Human-Computer Interaction, plus a portfolio"),
    ("Architect", "Creative & Media", "mathematics; physics; art",
     "drawing; creativity; spatial thinking; planning; technical drawing; mathematics",
     "buildings; design; sketching; cities; houses; models",
     "Designs buildings and spaces that are safe, useful and beautiful.",
     "Bachelor's in Architecture"),
    ("Animator", "Creative & Media", "art; computer science; english",
     "drawing; creativity; storytelling; patience; software; imagination",
     "cartoons; animation; movies; drawing; characters; stories; games",
     "Brings characters and stories to life in films and games.",
     "Degree or diploma in Animation or Multimedia, plus a showreel"),
    ("Journalist", "Creative & Media", "english; history; political science",
     "writing; communication; research; curiosity; interviewing; critical thinking",
     "news; current affairs; writing; stories; media; society; photography",
     "Investigates and reports news in print, online or on TV.",
     "Bachelor's in Journalism or Mass Communication"),
    ("Music Producer", "Creative & Media", "music; art; computer science",
     "creativity; listening; software; teamwork; patience; sound editing",
     "music; singing; instruments; songs; recording; performing",
     "Records, edits and produces music and sound.",
     "Diploma or degree in Music or Sound Engineering, plus a portfolio of tracks"),
    # ---------------------------------------------------------------- Education & Social Services
    ("Teacher", "Education & Social Services", "english; psychology; history",
     "communication; patience; leadership; explaining; creativity; empathy",
     "teaching; children; learning; helping people; books; sharing knowledge",
     "Teaches students and helps them learn and grow.",
     "Bachelor's degree plus teacher training (B.Ed or equivalent)"),
    ("Psychologist", "Education & Social Services", "psychology; biology; english",
     "empathy; listening; communication; research; observation; patience",
     "human behaviour; mind; emotions; mental health; helping people; people",
     "Studies behaviour and helps people with their mental health.",
     "Bachelor's and Master's in Psychology, plus clinical training"),
    ("Social Worker", "Education & Social Services", "sociology; psychology; english; political science",
     "empathy; communication; teamwork; problem solving; listening; patience",
     "helping people; community; volunteering; society; equality; charity",
     "Supports individuals and communities facing hardship.",
     "Bachelor's or Master's in Social Work"),
    ("Counsellor", "Education & Social Services", "psychology; english; sociology",
     "listening; empathy; communication; guidance; patience; problem solving",
     "guiding students; advice; talking; helping people; young people",
     "Guides students and families on education, careers and life choices.",
     "Degree in Psychology or Education, plus counselling training"),
    ("Sports Coach", "Education & Social Services", "physical education; biology; psychology",
     "leadership; fitness; communication; motivation; teamwork; patience",
     "sports; fitness; training; teams; competing; health",
     "Trains athletes and teams to improve their performance.",
     "Degree in Physical Education or Sports Science, plus coaching certification"),
    # ---------------------------------------------------------------- Law & Public Service
    ("Lawyer", "Law & Public Service", "political science; english; history; economics",
     "debating; critical thinking; writing; research; public speaking; persuasion",
     "justice; debates; law; courts; arguments; current affairs",
     "Advises clients and argues cases in court.",
     "Law degree (LLB), then bar qualification"),
    ("Civil Servant", "Law & Public Service", "political science; history; geography; economics",
     "leadership; decision making; communication; general knowledge; discipline; administration",
     "governance; public service; policy; society; current affairs; helping people",
     "Runs government departments and public programmes.",
     "Any bachelor's degree, then competitive civil services exams"),
    ("Armed Forces Officer", "Law & Public Service", "physics; mathematics; geography; physical education",
     "discipline; leadership; physical fitness; teamwork; courage; quick decisions",
     "defence; country; adventure; sports; fitness; uniform",
     "Leads and protects the nation in the army, navy or air force.",
     "Defence academy entrance exams after school or graduation"),
    ("Diplomat", "Law & Public Service", "political science; history; english; foreign languages",
     "communication; negotiation; languages; research; cultural awareness; diplomacy",
     "international relations; travel; cultures; languages; world affairs",
     "Represents the country abroad and builds international relationships.",
     "Degree in International Relations or Political Science, then the civil services route"),
    # ---------------------------------------------------------------- Science & Research
    ("Physicist", "Science & Research", "physics; mathematics; computer science",
     "mathematics; problem solving; research; curiosity; experimenting; analytical thinking",
     "universe; space; energy; experiments; quantum; how nature works",
     "Researches matter, energy and the laws of the universe.",
     "Bachelor's, Master's and PhD in Physics"),
    ("Chemist", "Science & Research", "chemistry; mathematics; physics",
     "laboratory skills; attention to detail; research; patience; analytical thinking; safety",
     "experiments; reactions; laboratory; materials; chemicals; discovery",
     "Studies substances and creates new materials and medicines.",
     "Bachelor's and Master's in Chemistry"),
    ("Environmental Scientist", "Science & Research", "biology; chemistry; geography",
     "research; data analysis; fieldwork; critical thinking; teamwork; communication",
     "environment; climate change; nature; pollution; recycling; wildlife; sustainability",
     "Solves environmental problems such as pollution and climate change.",
     "Bachelor's in Environmental Science"),
    ("Mathematician", "Science & Research", "mathematics; statistics; computer science",
     "logical thinking; problem solving; abstract thinking; patience; mathematics; programming",
     "numbers; puzzles; patterns; proofs; logic; chess",
     "Uses maths to solve problems in science, business and technology.",
     "Bachelor's and Master's in Mathematics or Statistics"),
    ("Agricultural Scientist", "Science & Research", "biology; chemistry; geography",
     "research; fieldwork; analytical thinking; planning; patience",
     "farming; plants; crops; soil; food; nature; gardening",
     "Improves crops and farming methods to feed people.",
     "Bachelor's in Agriculture"),
]

SENTENCES = {
    "interests": ["I enjoy {x}.", "I like {x}.", "My hobbies are {x}.", "I love {x}.",
                  "I spend my free time on {x}."],
    "subjects": ["My favourite subjects are {x}.", "I am interested in {x}.", "I score well in {x}.",
                 "{x} are my best subjects."],
    "skills": ["I am good at {x}.", "My strengths are {x}.", "I have {x} skills."],
}


def build_careers():
    cols = ["career", "area", "subjects", "skills", "interests", "description", "path"]
    return pd.DataFrame(CAREERS, columns=cols)


def build_students(careers, per_career=40):
    """
    Simulate students. Real students have mixed interests, so each simulated student
      * mentions only a few items from their own career profile,
      * often mixes in 1-2 items from a different, randomly chosen career,
      * sometimes adds a random unrelated item,
      * sometimes skips a question completely.
    The label is the career the student was generated from.
    """
    pool = {c: sorted({x for row in careers[c] for x in row.split("; ")})
            for c in ("subjects", "skills", "interests")}
    rows = []
    for idx, c in careers.iterrows():
        for _ in range(per_career):
            other = careers.iloc[random.choice([j for j in range(len(careers)) if j != idx])]
            sentences = []
            for col in ("interests", "subjects", "skills"):
                if random.random() < 0.12:                 # student skips this question
                    continue
                own = c[col].split("; ")
                items = random.sample(own, random.randint(1, min(3, len(own))))
                if random.random() < 0.5:                  # mixed interests
                    mixed = other[col].split("; ")
                    items += random.sample(mixed, random.randint(1, min(2, len(mixed))))
                if random.random() < 0.2:                  # random unrelated item
                    items.append(random.choice(pool[col]))
                random.shuffle(items)
                sentences.append(random.choice(SENTENCES[col]).format(x=", ".join(items)))
            if not sentences:                              # never leave a profile empty
                items = random.sample(c["interests"].split("; "), 2)
                sentences.append(random.choice(SENTENCES["interests"]).format(x=", ".join(items)))
            random.shuffle(sentences)
            rows.append({"text": " ".join(sentences), "career": c["career"], "area": c["area"]})
    return pd.DataFrame(rows).sample(frac=1, random_state=7).reset_index(drop=True)


# =====================================================================================
# 1. NLP: turning free text into clean keywords
# =====================================================================================
STOPWORDS = set("""
a an the is are was were be been being am i me my mine myself we our you your he she they them their it its
this that these those to of in on at for with and or but so as by from than then just also very really too
lot lots much many more most some any all can could would will shall should may might must
do does did doing done have has had get got make made want wants wanted like likes love loves enjoy enjoys
enjoyed good great best better well favourite favorite interested interest hobby become becoming bit thing
things subject skill strength strong score scores around about into out up down not no yes
""".split())

# Different words for the same idea are mapped to one keyword.
SYNONYMS = {
    "maths": "mathematics", "math": "mathematics", "mathematical": "mathematics",
    "bio": "biology", "chem": "chemistry", "eco": "economics", "politics": "political",
    "cs": "computer science", "pc": "computer", "tech": "technology",
    "coding": "programming", "code": "programming", "coder": "programming", "programmer": "programming",
    "ai": "artificial intelligence", "ml": "machine learning",
    "ux": "user experience", "ui": "user interface",
    "gaming": "game", "gamer": "game",
    "designer": "design", "writer": "writing", "write": "writing", "teacher": "teaching",
    "leader": "leadership", "creative": "creativity", "talking": "communication", "kids": "children",
    "football": "sports", "cricket": "sports", "basketball": "sports",
    "travelling": "travel", "traveling": "travel",
}
PROTECT = {"news", "species", "series"}  # words the mini-stemmer must not touch


def lemma(w):
    """Tiny stemmer so that related word forms match: buildings -> build, drawing -> draw, hobbies -> hobby."""
    if w in PROTECT:
        return w
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is", "ics")):
        w = w[:-1]
    if w.endswith("ing") and len(w) - 3 >= 4:
        w = w[:-3]
        if w[-1] == w[-2] and w[-1] not in "lsz":  # programm -> program
            w = w[:-1]
    return w


def tokenize(text):
    """Raw text -> list of normalised keywords (lowercase, no stopwords, synonyms merged, stemmed)."""
    tokens = []
    for word in re.findall(r"[a-z]+", str(text).lower()):
        if word in STOPWORDS:
            continue
        for part in SYNONYMS.get(word, word).split():
            tok = lemma(part)
            if len(tok) > 1 and tok not in STOPWORDS:
                tokens.append(tok)
    return tokens


# =====================================================================================
# 2. Data Science: loading and exploring the data
# =====================================================================================
def load_data():
    """Build both datasets in memory (see the DATA section above). No CSV files are needed."""
    random.seed(7)  # same simulated students on every run
    careers = build_careers()
    students = build_students(careers).drop_duplicates(subset="text").reset_index(drop=True)
    return careers, students


def explore(careers, students):
    subjects = Counter(s for row in careers["subjects"] for s in row.split("; "))
    skills = Counter(s for row in careers["skills"] for s in row.split("; "))

    print("\n=== DATA OVERVIEW ===")
    print(f"Careers: {len(careers)} in {careers['area'].nunique()} areas | Student profiles: {len(students)}")
    print(f"Average student profile length: {students['text'].str.split().str.len().mean():.1f} words")
    print("\nCareers per area:")
    print(careers["area"].value_counts().to_string())
    print("\nSchool subjects useful for the most careers:", ", ".join(f"{k} ({v})" for k, v in subjects.most_common(5)))
    print("Skills needed by the most careers:        ", ", ".join(f"{k} ({v})" for k, v in skills.most_common(5)))

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    counts = careers["area"].value_counts().sort_values()
    axes[0].barh(list(counts.index), list(counts.values), color="#4c78a8")
    axes[0].set_title("Careers per area")
    for ax, data, title, color in ((axes[1], subjects, "School subjects used by most careers", "#f58518"),
                                   (axes[2], skills, "Skills used by most careers", "#54a24b")):
        top = data.most_common(10)[::-1]
        ax.barh([k for k, _ in top], [v for _, v in top], color=color)
        ax.set_title(title)
    plt.tight_layout()
    save_chart(os.path.join(CHARTS, "1_data_exploration.png"))


# =====================================================================================
# 3. The recommender: NLP similarity + ML prediction of the career area
# =====================================================================================
class CareerRecommender:
    ALPHA = 0.6  # final score = 60% text similarity + 40% ML prediction of the career area

    def __init__(self, careers, area_vec, area_clf):
        self.careers = careers.reset_index(drop=True)
        self.area_vec, self.area_clf = area_vec, area_clf

        # NLP: every career becomes one "document" (name + subjects + skills + interests)
        docs = (self.careers["career"] + " " + self.careers["subjects"] + " "
                + self.careers["skills"] + " " + self.careers["interests"])
        self.vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None)
        self.matrix = self.vec.fit_transform(docs)
        self.idf = dict(zip(self.vec.get_feature_names_out(), self.vec.idf_))
        self.career_tokens = [set(tokenize(d)) for d in docs]

        # readable form of each keyword for explanations (e.g. "program" -> "programming")
        self.display = {}
        for d in docs:
            for raw in re.findall(r"[a-z]+", d.lower()):
                for tok in tokenize(raw):
                    self.display.setdefault(tok, raw)

        # ML: 2-D "career map" (TF-IDF space squeezed into 2 dimensions)
        self.svd = TruncatedSVD(n_components=2, random_state=0)
        self.coords = self.svd.fit_transform(self.matrix)

        classes = list(area_clf.classes_)
        self.area_col = [classes.index(a) for a in self.careers["area"]]
        palette = matplotlib.colormaps["tab10"].colors
        self.area_colors = {a: palette[i % 10] for i, a in enumerate(sorted(self.careers["area"].unique()))}

    def score(self, texts):
        """Return (hybrid score, similarity only, area probabilities) for a list of texts."""
        sim = cosine_similarity(self.vec.transform(texts), self.matrix)
        peak = sim.max(axis=1, keepdims=True)
        peak[peak == 0] = 1
        area_p = self.area_clf.predict_proba(self.area_vec.transform(texts))
        hybrid = self.ALPHA * (sim / peak) + (1 - self.ALPHA) * area_p[:, self.area_col]
        return hybrid, sim, area_p

    def recommend(self, text, top_n=5):
        user_tokens = set(tokenize(text))
        if len(user_tokens & set(self.vec.vocabulary_)) < 2:
            return None  # not enough recognisable words
        hybrid, _, area_p = self.score([text])
        best_area = int(area_p[0].argmax())
        matches = []
        for i in np.argsort(-hybrid[0])[:top_n]:
            row = self.careers.iloc[i]
            overlap = sorted(user_tokens & self.career_tokens[i], key=lambda t: -self.idf.get(t, 0))
            matches.append({
                "career": row["career"], "area": row["area"], "score": float(hybrid[0, i]),
                "why": [self.display.get(t, t) for t in overlap][:5],
                "description": row["description"], "path": row["path"],
                "gaps": [s for s in row["skills"].split("; ") if not set(tokenize(s)) <= user_tokens][:3],
            })
        return {"area": str(self.area_clf.classes_[best_area]), "area_conf": float(area_p[0, best_area]),
                "matches": matches, "point": self.svd.transform(self.vec.transform([text]))[0]}


# =====================================================================================
# 4. Training and evaluation
# =====================================================================================
def train(careers, students):
    # ML: learn to predict the career AREA from a student's free text
    X_tr, X_te, y_tr, y_te, c_tr, c_te = train_test_split(
        students["text"].tolist(), students["area"].tolist(), students["career"].tolist(),
        test_size=0.2, random_state=42, stratify=students["area"])

    area_vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000, C=5)
    clf.fit(area_vec.fit_transform(X_tr), y_tr)
    pred = clf.predict(area_vec.transform(X_te))

    print("\n=== CAREER-AREA CLASSIFIER (Logistic Regression on TF-IDF) ===")
    print(f"Trained on {len(X_tr)} profiles, tested on {len(X_te)} unseen profiles")
    baseline = Counter(y_te).most_common(1)[0][1] / len(y_te)
    print(f"Accuracy: {accuracy_score(y_te, pred):.1%}   (baseline of always guessing the biggest area: {baseline:.1%})")
    print(classification_report(y_te, pred, zero_division=0))
    plot_confusion(list(clf.classes_), y_te, pred)

    rec = CareerRecommender(careers, area_vec, clf)
    evaluate_recommender(rec, X_te, c_te)

    fig, ax = plt.subplots(figsize=(12, 8))
    plot_career_map(rec, ax)
    plt.tight_layout()
    save_chart(os.path.join(CHARTS, "3_career_map.png"))
    return rec


def evaluate_recommender(rec, texts, true_careers):
    """Top-k hit rate: how often is the student's true career among the k best suggestions?"""
    index = {c: i for i, c in enumerate(rec.careers["career"])}
    keep = [i for i, c in enumerate(true_careers) if c in index]
    texts = [texts[i] for i in keep]
    truth = np.array([index[true_careers[i]] for i in keep])
    hybrid, sim, _ = rec.score(texts)

    def hit(scores, k):
        top = np.argsort(-scores, axis=1)[:, :k]
        return float(np.mean([t in row for t, row in zip(truth, top)]))

    print("=== RECOMMENDER EVALUATION (does the true career appear in the suggestions?) ===")
    print(f"{'Method':<32}{'Top-1':>8}{'Top-3':>8}{'Top-5':>8}")
    for name, s in (("Text similarity only (NLP)", sim), ("Hybrid: similarity + ML area", hybrid)):
        print(f"{name:<32}{hit(s, 1):>8.1%}{hit(s, 3):>8.1%}{hit(s, 5):>8.1%}")


# =====================================================================================
# 5. Charts
# =====================================================================================
def save_chart(path, dpi=120, show=False):
    """Save the current figure as a PNG. With show=True it also opens a window (close it to continue)."""
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    if show and matplotlib.get_backend().lower() != "agg":
        print("(A chart window has opened - close it to continue.)")
        plt.show()
    plt.close()


def plot_confusion(labels, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted area")
    ax.set_ylabel("Actual area")
    ax.set_title("Confusion matrix (unseen test profiles)")
    plt.tight_layout()
    save_chart(os.path.join(CHARTS, "2_confusion_matrix.png"))


def plot_career_map(rec, ax, user_point=None, highlight=None):
    pts = rec.coords
    areas = rec.careers["area"].to_numpy()
    for area, color in rec.area_colors.items():
        m = areas == area
        ax.scatter(pts[m, 0], pts[m, 1], s=80, color=color, label=area, edgecolor="white", linewidth=0.8)
    for i, name in enumerate(rec.careers["career"]):
        if highlight is None or name in highlight:
            ax.annotate(name, pts[i], xytext=(4, 4), textcoords="offset points", fontsize=7)
    if user_point is not None:
        ax.scatter([user_point[0]], [user_point[1]], marker="*", s=300, color="black", edgecolor="white", linewidth=1, zorder=5, label="You")
    ax.set_title("Career map: similar careers sit close together")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8, frameon=False, markerscale=0.7)


def plot_recommendation(rec, res, path, show=False):
    matches = res["matches"][::-1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1, 1.3]})
    ax1.barh([m["career"] for m in matches], [m["score"] * 100 for m in matches],
             color=[rec.area_colors[m["area"]] for m in matches])
    for y, m in enumerate(matches):
        ax1.text(m["score"] * 100 + 1, y, f"{m['score']:.0%}", va="center", fontsize=10)
    ax1.set_xlim(0, 110)
    ax1.set_xticks(range(0, 101, 20))
    ax1.set_xlabel("Match score (%)")
    ax1.set_title("Your top career matches")
    plot_career_map(rec, ax2, user_point=res["point"], highlight={m["career"] for m in matches})
    fig.suptitle(f"Best-fit career area: {res['area']} ({res['area_conf']:.0%} confidence)", fontsize=14)
    plt.tight_layout()
    save_chart(path, dpi=130, show=show)


# =====================================================================================
# 6. Command-line interface
# =====================================================================================
QUESTIONS = [
    "1) What do you enjoy doing? (e.g. solving puzzles, drawing, helping people):",
    "2) Which school subjects do you like? (e.g. maths, biology, english):",
    "3) What are you good at? (e.g. communication, coding, leadership):",
]


def show_result(res):
    print(f"\nBest-fit career area: {res['area']} ({res['area_conf']:.0%} confidence)")
    print("\nTop career matches")
    for n, m in enumerate(res["matches"], 1):
        print(f"\n{n}. {m['career']} - {m['score']:.0%} match  [{m['area']}]")
        if m["why"]:
            print(f"   Matches your:    {', '.join(m['why'])}")
        print(f"   What they do:    {m['description']}")
        print(f"   Study path:      {m['path']}")
        if m["gaps"]:
            print(f"   Skills to build: {', '.join(m['gaps'])}")


def respond(rec, text):
    res = rec.recommend(text)
    if res is None:
        print("\nI need a bit more detail. Try adding a few hobbies, subjects or skills "
              "(for example: 'maths, drawing, helping people').")
        return
    show_result(res)
    path = os.path.join(CHARTS, "latest_recommendation.png")
    print(f"\nSaving your chart to: {path}")
    plot_recommendation(rec, res, path, show=True)


def interactive(rec):
    print("\n=== CAREER ADVISOR ===")
    print("Answer 3 quick questions. Type 'quit' to exit, or press Enter to skip a question.")
    while True:
        parts = []
        try:
            for q in QUESTIONS:
                answer = input("\n" + q + " ").strip()
                if answer.lower() in {"quit", "exit", "q"}:
                    print("Bye! Good luck with your future.")
                    return
                parts.append(answer)
        except EOFError:
            return
        respond(rec, ". ".join(p for p in parts if p))


def main():
    parser = argparse.ArgumentParser(description="AI Career Recommendation System")
    parser.add_argument("--text", help="describe yourself in a sentence and skip the questions")
    args, _ = parser.parse_known_args()

    careers, students = load_data()
    explore(careers, students)
    rec = train(careers, students)
    print(f"\nCharts saved in: {CHARTS}")
    if args.text:
        respond(rec, args.text)
    else:
        interactive(rec)


if __name__ == "__main__":
    main()
