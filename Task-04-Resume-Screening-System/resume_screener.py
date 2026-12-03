"""resume_screener.py - core logic of the resume screening system (v2).

The notebook is used for demos, evaluation and plots; everything reusable lives here:
text preprocessing, anonymisation, skill extraction, resume section parsing,
JD requirement parsing, BM25, embeddings, hybrid scoring, ranking metrics, persistence.
"""
import os, re, io, math, zipfile, hashlib, tempfile, warnings, datetime, html as _html
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import joblib
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import TruncatedSVD

# =====================================================================
# 1. Text preprocessing (lowercase, clean, tokenize, stopwords, lemmatize)
# =====================================================================
import nltk
from nltk.tokenize import RegexpTokenizer

for _pkg in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.download(_pkg, quiet=True)
    except Exception:
        pass

try:
    from nltk.corpus import stopwords
    STOP = set(stopwords.words("english"))
except Exception:
    STOP = set(ENGLISH_STOP_WORDS)

STOP |= {"company", "name", "city", "state", "year", "years", "month", "months",
         "responsible", "including", "work", "worked", "working", "summary",
         "experience", "skills", "highlights", "january", "february", "march",
         "april", "may", "june", "july", "august", "september", "october",
         "november", "december", "current", "present"}

try:
    from nltk.stem import WordNetLemmatizer
    _lem = WordNetLemmatizer()
    _lem.lemmatize("tests")
    _base = _lem.lemmatize
    NORMALIZER = "WordNet Lemmatizer"
except Exception:
    from nltk.stem import PorterStemmer
    _base = PorterStemmer().stem
    NORMALIZER = "Porter Stemmer (fallback)"


@lru_cache(maxsize=None)
def normalize_word(w):
    return _base(w)


_tokenizer = RegexpTokenizer(r"[a-z]{2,}")
SPECIAL_TERMS = [(r"\bc\+\+", " cplusplus "), (r"\bc#", " csharp "),
                 (r"\.net\b", " dotnet "), (r"node\.js", " nodejs ")]


def clean_text(text):
    t = str(text).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"\S+@\S+", " ", t)
    for pat, rep in SPECIAL_TERMS:
        t = re.sub(pat, rep, t)
    t = re.sub(r"\d+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def preprocess(text):
    tokens = _tokenizer.tokenize(clean_text(text))
    return " ".join(normalize_word(w) for w in tokens if w not in STOP)


# =====================================================================
# 2. File reading helpers
# =====================================================================
def pdf_to_text(path):
    Reader = None
    try:
        from pypdf import PdfReader as Reader
    except ImportError:
        try:
            from PyPDF2 import PdfReader as Reader
        except ImportError:
            Reader = None
    if Reader is not None:
        try:
            reader = Reader(path)
            text = "\n".join((p.extract_text() or "") for p in reader.pages)
            if text.strip():
                return text
        except Exception:
            pass
    try:
        from pdfminer.high_level import extract_text
        return extract_text(path)
    except Exception:
        return ""


def extract_text_from_bytes(filename, data):
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(data)
            tmp = f.name
        try:
            return pdf_to_text(tmp)
        finally:
            os.remove(tmp)
    if ext == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                xml = z.read("word/document.xml").decode("utf-8", "ignore")
            xml = re.sub(r"</w:p>", "\n", xml)
            return _html.unescape(re.sub(r"<[^>]+>", " ", xml))
        except Exception:
            return ""
    return data.decode("utf-8", "ignore")


# =====================================================================
# 3. Anonymisation (done BEFORE scoring)
# =====================================================================
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
URL_RE = re.compile(r"(?:https?://|www\.)\S+|(?:linkedin|github|gitlab|twitter|facebook|instagram)\.com/\S*", re.I)
PHONE_RE = re.compile(r"(?<![\w])\+?\(?\d[\d\s().\-]{6,}\d(?![\w])")
PERSONAL_FIELD_RE = re.compile(
    r"(?i)\b(date of birth|dob|gender|sex|marital status|nationality|religion|age)\s*[:\-]\s*[^\n,;|]{0,40}")
PRONOUNS = {"he": "they", "she": "they", "him": "them", "her": "their", "his": "their",
            "hers": "theirs", "himself": "themself", "herself": "themself"}
PRONOUN_RE = re.compile(r"\b(" + "|".join(PRONOUNS) + r")\b", re.I)
HONORIFIC_RE = re.compile(r"\b(mr|mrs|ms|miss|mx)\.\s", re.I)

_TITLE_WORDS = {
    "engineer", "developer", "manager", "accountant", "analyst", "scientist", "designer", "teacher",
    "nurse", "chef", "director", "administrator", "assistant", "specialist", "consultant", "coordinator",
    "officer", "executive", "intern", "lead", "senior", "junior", "software", "data", "resume", "cv",
    "curriculum", "vitae", "profile", "summary", "associate", "representative", "technician", "supervisor",
    "president", "architect", "programmer", "recruiter", "clerk", "agent", "advisor", "adviser", "student",
    "freelance", "hr", "human", "resources", "sales", "marketing", "finance", "financial", "business",
    "project", "product", "web", "full", "stack", "front", "end", "back", "mobile", "cloud", "network",
    "systems", "system", "security", "digital", "media", "graphic", "customer", "service", "account",
    "operations"}


def _looks_like_phone(s):
    digits = sum(c.isdigit() for c in s)
    if re.fullmatch(r"(?:(?:19|20)\d{2}[\s\-\u2013]*)+", s.strip()):
        return False                      # a run of years, not a phone number
    return digits >= 9 or (s.strip().startswith("+") and digits >= 7)


def detect_name(raw):
    """Best-effort name detection from the first lines (basic heuristic, can be wrong)."""
    head = str(raw).strip()[:400]
    has_contact = bool(EMAIL_RE.search(head) or PHONE_RE.search(head))
    for line in [l.strip() for l in head.splitlines() if l.strip()][:3]:
        seg = re.split(r"\||\u2022|\u00b7|,|\s{2,}", line)[0].strip()
        if "@" in seg or re.search(r"\d", seg):
            continue
        words = seg.split()
        while words and words[-1].lower().strip(".,") in _TITLE_WORDS:
            words.pop()
        if not 2 <= len(words) <= 3:
            continue
        if not all(re.fullmatch(r"[A-Z][A-Za-z'\-]*\.?", w) for w in words):
            continue
        if all(w.isupper() for w in words) and not has_contact:
            continue
        if any(w.lower().strip(".") in _TITLE_WORDS for w in words):
            continue
        return " ".join(words).title()
    return None


def anonymise(text, names=(), neutral_pronouns=True):
    """Remove direct identifiers (name, e-mail, phone, URLs, personal fields) and gendered pronouns."""
    raw = str(text)
    t = EMAIL_RE.sub(" ", raw)
    t = URL_RE.sub(" ", t)
    t = PHONE_RE.sub(lambda m: " " if _looks_like_phone(m.group(0)) else m.group(0), t)
    t = PERSONAL_FIELD_RE.sub(" ", t)
    t = HONORIFIC_RE.sub(" ", t)
    found = detect_name(raw)
    for full in set(list(names) + ([found] if found else [])):
        for part in str(full).split():
            part = part.strip(".,")
            if len(part) > 2:
                t = re.sub(r"\b(?:%s|%s)\b" % (re.escape(part.title()), re.escape(part.upper())), " ", t)
    if neutral_pronouns:
        t = PRONOUN_RE.sub(lambda m: PRONOUNS[m.group(1).lower()], t)
    return t


# =====================================================================
# 4. Profile extraction: education, years of experience, contact data
# =====================================================================
EDU_LEVELS = [  # (label, level, regex) - highest level wins
    ("PhD", 5, r"\b(ph\.?\s?d|doctorate|doctoral)\b"),
    ("Master's", 4, r"\b(master'?s?|m\.?\s?sc|m\.?\s?s\.? in|mba|m\.?\s?eng|m\.?\s?a\.? in)\b"),
    ("Bachelor's", 3, r"\b(bachelor'?s?|b\.?\s?sc|b\.?\s?tech|b\.?\s?eng|b\.?\s?a\.? in|b\.?\s?s\.? in|undergraduate degree)\b"),
    ("Associate", 2, r"\bassociate'?s? (degree|of)\b"),
    ("Diploma", 2, r"(?<!high school )\bdiploma\b"),
    ("High school", 1, r"\b(high school|ged)\b"),
]
EDU_LABEL = {0: "Not detected", 1: "High school", 2: "Associate/Diploma", 3: "Bachelor's", 4: "Master's", 5: "PhD"}
YEARS_RE = re.compile(r"(\d{1,2})\s*(?:\+|plus)?\s*(?:(?:-|\u2013|to)\s*\d{1,2}\s*)?(?:\+\s*)?(?:years?|yrs?)\b")
SECTION_NAMES = {"Summary": r"\b(summary|objective|profile)\b", "Experience": r"\b(experience|employment|work history)\b",
                 "Education": r"\beducation\b", "Skills": r"\bskills\b",
                 "Certifications": r"\bcertif", "Projects": r"\bprojects?\b"}


def edu_level_of(text):
    low = str(text).lower()
    return max([lvl for _, lvl, p in EDU_LEVELS if re.search(p, low)] or [0])


def estimate_years(text):
    """Years of experience: explicit mention first, otherwise the span of years found in the text."""
    low = str(text).lower()
    explicit = [int(m.group(1)) for m in YEARS_RE.finditer(low) if int(m.group(1)) <= 45]
    if explicit:
        return max(explicit)
    yrs = [int(y) for y in re.findall(r"\b(19[8-9]\d|20[0-2]\d)\b", low)]
    if len(set(yrs)) >= 2:
        end = max(yrs)
        if re.search(r"\b(present|current|now)\b", low):
            end = max(end, datetime.date.today().year)
        span = end - min(yrs)
        return span if 0 < span <= 45 else None
    return None


def extract_profile(raw, fallback_name="Candidate"):
    low = str(raw).lower()
    email = EMAIL_RE.search(raw)
    phone = next((m.group(0).strip() for m in PHONE_RE.finditer(raw) if _looks_like_phone(m.group(0))), None)
    lvl = edu_level_of(raw)
    return {"name": detect_name(raw) or fallback_name, "email": email.group(0) if email else None,
            "phone": phone, "years": estimate_years(raw), "education": EDU_LABEL[lvl] if lvl else None,
            "edu_level": lvl, "sections": [k for k, p in SECTION_NAMES.items() if re.search(p, low)]}


# =====================================================================
# 5. Resume section parsing (a skill under "Skills" is a stronger signal)
# =====================================================================
SECTION_CLASS = {}
for _cls, _phrases in {
    "skills": ["skills", "skill highlights", "highlights", "core qualifications", "qualifications", "technical skills",
               "core competencies", "areas of expertise", "expertise", "skills summary", "computer skills", "key skills",
               "certifications", "certification", "licenses", "certifications and licenses"],
    "experience": ["experience", "professional experience", "work experience", "work history", "employment history",
                   "employment", "professional background", "career history", "relevant experience", "projects", "project"],
    "summary": ["summary", "professional summary", "career summary", "objective", "career objective", "profile",
                "professional profile", "executive profile", "overview", "summary of qualifications"],
    "other": ["education", "education and training", "academic background", "education & training", "training",
              "academic qualifications", "accomplishments", "additional information", "interests", "affiliations",
              "awards", "languages", "publications", "references"],
}.items():
    for _p in _phrases:
        SECTION_CLASS[_p] = _cls
SECTION_ORDER = ["skills", "experience", "summary", "other"]
_HEADER_RE = re.compile(
    r"(?:^|\n|\s{2,})(" + "|".join(r"\s+".join(re.escape(w) for w in p.split())
                                   for p in sorted(SECTION_CLASS, key=len, reverse=True))
    + r")(?=\s*:|\s*\n|\s{2,}|\s*$)", re.I)


def split_sections(raw):
    """Return ({section_class: text}, found_headers)."""
    raw = str(raw)
    ms = list(_HEADER_RE.finditer(raw))
    if not ms:
        return {"experience": raw}, False
    out = {k: [] for k in SECTION_ORDER}
    out["other"].append(raw[:ms[0].start()])
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(raw)
        cls = SECTION_CLASS[re.sub(r"\s+", " ", m.group(1).lower())]
        out[cls].append(raw[m.end(1):end])
    return {k: "\n".join(v) for k, v in out.items()}, True


# =====================================================================
# 6. Skill taxonomy + extractor (synonym map, longest match, sparse matrix)
# =====================================================================
# Format: canonical: alias1, alias2   ("-" as first alias = canonical word is ambiguous alone, use aliases only)
# A taxonomy such as ESCO or O*NET can be merged in with load_extra_taxonomy().
TAXONOMY_TEXT = """
# programming languages
python: python3, python 3
java: core java, j2ee, java se, java ee
javascript: js, ecmascript, es6
typescript
c++: cpp, c plus plus
c#: csharp, c sharp
.net: dotnet, dot net, asp.net, vb.net, .net core
php
ruby: ruby on rails, rails
scala
kotlin
swift: -, swift programming, swiftui
golang: go lang, go programming
rust: rust programming
matlab
r: -, r programming, r language, rstudio, r studio
sas: sas programming, sas enterprise guide
perl
bash: shell scripting, shell script, bash scripting
html: html5
css: css3, scss
vba: visual basic
sql: t-sql, pl/sql, plsql, structured query language
# web and apis
react: reactjs, react.js
react native
angular: angularjs
vue: vue.js, vuejs
node.js: nodejs, node js
django
flask
spring: -, spring boot, spring framework
jquery
bootstrap
rest api: restful, restful api, rest services, web services
graphql
microservices: microservice architecture
# data and machine learning
machine learning: ml models, predictive modeling, predictive modelling
deep learning: neural networks, neural network
nlp: natural language processing, text mining
computer vision: image processing
data analysis: data analytics, analytical skills, exploratory data analysis
data science: data scientist
data mining
data visualization: data visualisation, dashboards
statistics: statistical analysis, statistical modeling, statistical modelling, hypothesis testing
big data
hadoop: hdfs, mapreduce
spark: apache spark, pyspark
kafka: apache kafka
etl: extract transform load, data pipelines, data pipeline, elt
data engineering: data engineer
data warehouse: data warehousing, dwh, data modeling, data modelling
airflow: apache airflow
snowflake
pandas
numpy
scikit-learn: sklearn, scikit learn
tensorflow
pytorch
keras
tableau
power bi: powerbi, microsoft power bi
excel: microsoft excel, ms excel, advanced excel, pivot tables, vlookup
a/b testing: ab testing, a/b tests, experimentation
# databases
mysql
postgresql: postgres
mongodb: mongo
oracle: oracle database, oracle db
nosql
redis
sql server: ms sql server, mssql, microsoft sql server
elasticsearch
# cloud and devops
aws: amazon web services, ec2, s3, lambda functions
azure: microsoft azure
gcp: google cloud, google cloud platform
docker: containers, containerization
kubernetes: k8s
linux: unix
git: github, gitlab, version control
jenkins
ci/cd: continuous integration, continuous deployment, continuous delivery, cicd
devops
terraform: infrastructure as code
ansible
agile: agile methodology, agile methodologies
scrum
kanban
jira
# security and networking
cybersecurity: cyber security, information security, infosec
networking: network administration, network engineering, lan, wan
tcp/ip: tcp ip
firewall
penetration testing: pentesting, ethical hacking
cisco: ccna, ccnp
# testing
test automation: automation testing, automated testing, automation framework
selenium
manual testing
unit testing: unit tests
quality assurance: qa, software testing, test cases
# design and creative
ui/ux: ui ux, user experience, ux design, user interface, interaction design
figma
photoshop: adobe photoshop
illustrator: adobe illustrator
indesign: adobe indesign
graphic design
video editing: premiere pro, final cut
autocad: auto cad
solidworks
cad: computer aided design
3d modeling: 3d modelling, blender
# marketing and media
seo: search engine optimization, search engine optimisation
search engine marketing: ppc, pay per click, google ads, adwords
google analytics
social media: social media marketing, social media management
content marketing: content strategy, content creation
digital marketing: online marketing
email marketing
branding: brand management, brand strategy
copywriting
public relations: media relations, press releases
event planning: event management, event coordination
market research
# sales and customer
sales: selling
crm: customer relationship management
salesforce
lead generation: prospecting, cold calling
negotiation
account management: client management, key accounts
business development: new business development
customer service: customer support, customer care, client service
# finance and accounting
accounting: accountancy
bookkeeping
payroll
tax: taxation, tax preparation, tax returns
auditing: audit, internal audit
gaap
ifrs
quickbooks
sap: sap erp
erp: enterprise resource planning, oracle erp
accounts payable
accounts receivable
reconciliation: bank reconciliation, account reconciliation
financial analysis: financial analyst
financial reporting: financial statements
financial modeling: financial modelling
budgeting: budget management, budget preparation
forecasting: financial forecasting
risk management: risk assessment
compliance: regulatory compliance
general ledger
month-end close: month end close, month end closing
banking: retail banking, commercial banking
credit analysis: underwriting, loan processing
# human resources
recruitment: recruiting, talent acquisition, candidate sourcing
onboarding
employee relations
performance management: performance reviews
benefits administration: compensation and benefits
hris: workday, adp
labor law: employment law, labour law
training and development: employee training, learning and development
# management and operations
project management: pmp, project planning, project coordination
leadership: team leadership
team management: people management, supervising staff
stakeholder management
strategic planning: strategy development
operations management
process improvement: continuous improvement
lean: lean manufacturing
six sigma
supply chain: supply chain management
logistics
inventory management: inventory control
procurement: purchasing, sourcing vendors
vendor management: supplier management
quality control
# soft skills
communication: communication skills
teamwork: team player, collaboration
problem solving: problem-solving
time management
critical thinking
attention to detail: detail oriented
# healthcare and fitness
patient care
nursing: registered nurse
hipaa
clinical: clinical experience
cpr: basic life support
electronic health records: ehr, emr
medical terminology
personal training: personal trainer
nutrition
# education
teaching: instruction
curriculum development: curriculum design
lesson planning
classroom management
# legal
legal research
litigation
contract drafting: contract review, contract negotiation
# culinary
menu planning: menu development
food safety: haccp, servsafe
food cost: cost control
catering
kitchen management
# engineering, construction, aviation, automotive
mechanical design
plc: programmable logic controllers
construction management: site supervision
blueprint reading: blueprints
aircraft maintenance
flight operations
vehicle repair: automotive repair, diagnostics
"""


def parse_taxonomy(text=TAXONOMY_TEXT):
    tax = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line and not line.startswith(":"):
            canon, rest = line.split(":", 1)
            tax[canon.strip()] = [a.strip() for a in rest.split(",") if a.strip()]
        else:
            tax[line] = []
    return tax


TAXONOMY = parse_taxonomy()


def load_extra_taxonomy(path, limit=None):
    """Load an extra taxonomy CSV (ESCO skills_en.csv: preferredLabel, altLabels; or columns skill, synonyms)."""
    df = pd.read_csv(path)
    name = next(c for c in ["preferredLabel", "skill", "name"] if c in df.columns)
    alt = next((c for c in ["altLabels", "synonyms", "aliases"] if c in df.columns), None)
    out = {}
    for _, r in df.head(limit).iterrows():
        aliases = re.split(r"[\n;|]", str(r[alt])) if alt and pd.notna(r[alt]) else []
        out[str(r[name]).lower().strip()] = [a.lower().strip() for a in aliases if a.strip()]
    return out


_TOK_RE = re.compile(r"\.net\b|[a-z][a-z0-9]*(?:\+\+|#)?|\d+")


def _sing(tok):
    return tok[:-1] if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss") else tok


def skill_tokens(text):
    return [_sing(t) for t in _TOK_RE.findall(str(text).lower())]


class SkillExtractor:
    """Dictionary-based skill extractor: token n-gram lookup (longest match wins), synonyms mapped to a
    canonical skill, output as a sparse binary matrix via CountVectorizer(vocabulary=..., binary=True)."""

    def __init__(self, taxonomy=None, extra=None):
        entries = dict(TAXONOMY if taxonomy is None else taxonomy)
        for k, v in (extra or {}).items():
            entries.setdefault(k, [])
            entries[k] = list(dict.fromkeys(entries[k] + list(v)))
        self.skills = list(entries)
        self.term2idx = {}
        for i, canon in enumerate(self.skills):
            aliases = entries[canon]
            terms = ([] if aliases[:1] == ["-"] else [canon]) + [a for a in aliases if a != "-"]
            for t in terms:
                key = tuple(skill_tokens(t))
                if key and key not in self.term2idx:
                    self.term2idx[key] = i
        self.first = {k[0] for k in self.term2idx}
        self.maxn = max(len(k) for k in self.term2idx)
        self.vectorizer = CountVectorizer(vocabulary={f"sk{i}": i for i in range(len(self.skills))},
                                          token_pattern=r"\S+", lowercase=False, binary=True)
        self.vectorizer.fit([""])

    def find(self, text):
        """Indices of the skills found in the text, in order (duplicates kept)."""
        toks = skill_tokens(text)
        out, i, n = [], 0, len(toks)
        while i < n:
            if toks[i] in self.first:
                for L in range(min(self.maxn, n - i), 0, -1):
                    idx = self.term2idx.get(tuple(toks[i:i + L]))
                    if idx is not None:
                        out.append(idx)
                        i += L
                        break
                else:
                    i += 1
            else:
                i += 1
        return out

    def names(self, text):
        return [self.skills[i] for i in dict.fromkeys(self.find(text))]

    def matrix(self, texts):
        docs = [" ".join(f"sk{i}" for i in self.find(t)) for t in texts]
        return self.vectorizer.transform(docs).tocsr()


# =====================================================================
# 7. Job description parsing: must-have vs nice-to-have, years, degree
# =====================================================================
_NICE_RE = re.compile(r"\b(nice[- ]to[- ]have|preferred|preferably|bonus|a plus|is a plus|are a plus|desirable|"
                      r"good to have|beneficial|an advantage|advantageous|ideally|would be great|optional)\b", re.I)
_NICE_HDR = re.compile(r"^\W*(nice[- ]to[- ]have|preferred|bonus|desirable|good to have|plus)[^:\n]{0,40}:?\W*", re.I)
_MUST_HDR = re.compile(r"^\W*(requirements?|required|must[- ]have|minimum|basic qualifications|qualifications|"
                       r"what you|essential|who you are|about you)[^:\n]{0,40}:?\W*$", re.I)
_NOT_YEARS = re.compile(r"founded|established|for over|for more than|in business|since \d{4}|years old", re.I)


def parse_jd_requirements(text, extractor):
    """Split the JD into lines/sentences; track Required / Preferred sections; extract skills, years, degree."""
    parts = [p.strip() for p in re.split(r"[\r\n\u2022\u00b7\u25aa\u25cf\u25e6\u25a0]+|(?<=[.!?;])\s+", str(text)) if p.strip()]
    mode = "must"
    must, nice, years, edus = {}, {}, [], []
    for line in parts:
        short = len(line) < 60
        if _NICE_HDR.match(line) and (short or ":" in line[:60]):
            mode = "nice"
        elif short and _MUST_HDR.match(line):
            mode = "must"
        elif short and line.rstrip().endswith(":"):
            mode = "must"            # any other section header (Responsibilities, Benefits, ...)
        line_nice = mode == "nice" or bool(_NICE_RE.search(line))
        for idx in extractor.find(line):
            if line_nice:
                nice.setdefault(idx, True)
            else:
                must[idx] = True
        if not line_nice and not _NOT_YEARS.search(line):
            years += [int(m.group(1)) for m in YEARS_RE.finditer(line.lower()) if 0 < int(m.group(1)) <= 20]
        lvl = edu_level_of(line)
        if lvl and not line_nice:
            edus.append(lvl)
    nice_idx = [i for i in nice if i not in must]
    return {"must_idx": list(must), "nice_idx": nice_idx,
            "min_years": min(years) if years else None, "edu_level": min(edus) if edus else None}


# =====================================================================
# 8. BM25 (sparse-matrix implementation)
# =====================================================================
class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, docs):
        self.cv = CountVectorizer(token_pattern=r"\S+", lowercase=False)
        tf = self.cv.fit_transform(docs).astype(np.float32).tocsr()
        N = tf.shape[0]
        df = np.diff(tf.tocsc().indptr)
        self.idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
        self.avgdl = float(np.asarray(tf.sum(1)).mean())
        self.W = self._weights(tf)
        return self

    def _weights(self, tf):
        tf = tf.tocsr().copy()
        dl = np.asarray(tf.sum(1)).ravel()
        rows = np.repeat(np.arange(tf.shape[0]), np.diff(tf.indptr))
        denom = tf.data + self.k1 * (1 - self.b + self.b * dl[rows] / self.avgdl)
        tf.data = tf.data * (self.k1 + 1) / denom
        return tf

    def transform_docs(self, docs):
        return self._weights(self.cv.transform(docs).astype(np.float32))

    def query(self, text):
        """Query vector (idf of the distinct query terms) and the absolute score ceiling for this query."""
        q = self.cv.transform([text])
        qv = np.zeros(len(self.idf), dtype=np.float32)
        qv[q.indices] = self.idf[q.indices]
        return qv, float((self.k1 + 1) * qv.sum())

    def scores(self, text):
        qv, _ = self.query(text)
        return np.asarray(self.W @ qv).ravel()


# =====================================================================
# 9. Embeddings (sentence-transformers, with an LSA fallback) + cross-encoder
# =====================================================================
def _signature(texts, tag):
    h = hashlib.md5(tag.encode())
    for t in texts:
        h.update(str(len(t)).encode())
        h.update(t[:40].encode("utf-8", "ignore"))
        h.update(t[-40:].encode("utf-8", "ignore"))
    return h.hexdigest()


class Embedder:
    """Long documents are split into ~chunk_words word chunks; the document vector is the mean of chunk vectors."""

    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2", use_st=True,
                 chunk_words=150, max_chunks=12, lsa_dim=256):
        self.model_name, self.chunk_words, self.max_chunks, self.lsa_dim = model_name, chunk_words, max_chunks, lsa_dim
        self._st, self.backend, self.vec, self.svd = None, "lsa", None, None
        if use_st:
            self._load_st()

    def _load_st(self):
        try:
            from sentence_transformers import SentenceTransformer
            self._st = SentenceTransformer(self.model_name)
            self.backend = "st"
        except Exception as e:
            print(f"[Embedder] sentence-transformers unavailable ({type(e).__name__}: {str(e)[:80]}). "
                  "Falling back to LSA (TF-IDF + SVD) embeddings.")
            self._st, self.backend = None, "lsa"

    @property
    def label(self):
        return self.model_name if self.backend == "st" else "LSA fallback (TF-IDF + SVD)"

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_st"] = None
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        if self.backend == "st":
            self._load_st()

    def fit(self, texts):
        if self.backend == "lsa":
            self.vec = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.9, ngram_range=(1, 2),
                                       max_features=60000, stop_words="english")
            X = self.vec.fit_transform(texts)
            k = max(2, min(self.lsa_dim, X.shape[1] - 1, X.shape[0] - 1))
            self.svd = TruncatedSVD(k, random_state=0).fit(X)
        return self

    def _chunk(self, text):
        w = str(text).split()
        if not w:
            return [""]
        return [" ".join(w[i:i + self.chunk_words]) for i in range(0, len(w), self.chunk_words)][:self.max_chunks]

    def _encode_chunks(self, chunks, batch_size=64):
        if self.backend == "st":
            return np.asarray(self._st.encode(chunks, batch_size=batch_size, show_progress_bar=len(chunks) > 500,
                                              convert_to_numpy=True, normalize_embeddings=True), dtype=np.float32)
        if self.svd is None:
            raise RuntimeError("LSA embedder is not fitted. Call fit(texts) first.")
        Z = self.svd.transform(self.vec.transform(chunks)).astype(np.float32)
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)

    def encode_docs(self, texts, cache_path=None):
        texts = [str(t) for t in texts]
        sig = _signature(texts, self.label)
        if cache_path and os.path.exists(cache_path):
            try:
                z = np.load(cache_path, allow_pickle=False)
                if str(z["sig"]) == sig:
                    return z["emb"]
            except Exception:
                pass
        chunks, owner = [], []
        for i, t in enumerate(texts):
            cs = self._chunk(t)
            chunks += cs
            owner += [i] * len(cs)
        E = self._encode_chunks(chunks)
        agg = sparse.csr_matrix((np.ones(len(owner), dtype=np.float32), (owner, np.arange(len(owner)))),
                                shape=(len(texts), len(owner)))
        out = np.asarray(agg @ E, dtype=np.float32)
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        if cache_path:
            np.savez(cache_path, emb=out, sig=np.array(sig))
        return out


class CrossEncoderReranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", max_words=350):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, max_length=512)
        self.max_words = max_words

    def scores(self, jd_text, resume_texts):
        cut = lambda t: " ".join(str(t).split()[:self.max_words])
        return np.asarray(self.model.predict([(cut(jd_text), cut(r)) for r in resume_texts], show_progress_bar=False))


# =====================================================================
# 10. Ranking metrics (graded relevance 0-3)
# =====================================================================
_TIE_CACHE = {}


def _order(scores):
    s = np.asarray(scores, dtype=float)
    if len(s) not in _TIE_CACHE:
        _TIE_CACHE[len(s)] = np.random.default_rng(0).random(len(s)) * 1e-9   # random (not index) tie-breaking
    return np.argsort(-(s + _TIE_CACHE[len(s)]), kind="stable")


def dcg_at_k(rels, k=10):
    r = np.asarray(rels, dtype=float)[:k]
    return float(((2.0 ** r - 1) / np.log2(np.arange(2, len(r) + 2))).sum())


def ndcg_at_k(scores, rel, k=10):
    rel = np.asarray(rel, dtype=float)
    idcg = dcg_at_k(np.sort(rel)[::-1], k)
    return dcg_at_k(rel[_order(scores)[:k]], k) / idcg if idcg > 0 else np.nan


def average_precision(scores, rel, thr=2):
    hit = np.asarray(rel)[_order(scores)] >= thr
    if hit.sum() == 0:
        return np.nan
    prec = np.cumsum(hit) / np.arange(1, len(hit) + 1)
    return float((prec * hit).sum() / hit.sum())


def reciprocal_rank(scores, rel, thr=2):
    hit = np.asarray(rel)[_order(scores)] >= thr
    return 1.0 / (int(np.argmax(hit)) + 1) if hit.any() else np.nan


def precision_at_k(scores, rel, k=10, thr=2):
    return float((np.asarray(rel)[_order(scores)[:k]] >= thr).mean())


def evaluate_matrix(S, R, k=10, thr=2):
    """S, R: (n_jd, n_resumes) score and relevance matrices -> per-JD metric table."""
    rows = [{"NDCG@%d" % k: ndcg_at_k(s, r, k), "MAP": average_precision(s, r, thr),
             "MRR": reciprocal_rank(s, r, thr), "P@%d" % k: precision_at_k(s, r, k, thr)} for s, r in zip(S, R)]
    return pd.DataFrame(rows)


# =====================================================================
# 11. The screening engine
# =====================================================================
DEFAULT_WEIGHTS = {"semantic": 0.45, "lexical": 0.20, "skills": 0.30, "fit": 0.05}
HYBRID_COMPONENTS = ["semantic", "lexical", "skills", "fit"]
ALL_COMPONENTS = ["semantic", "lexical", "skills", "fit", "exp_fit", "edu_fit"]


@dataclass
class DocFeatures:
    emb: np.ndarray
    bm25: sparse.csr_matrix
    strength: np.ndarray
    years: np.ndarray
    edu: np.ndarray

    def __len__(self):
        return self.emb.shape[0]


class ResumeScreener:
    SECTION_WEIGHTS = {"skills": 1.0, "experience": 0.85, "summary": 0.8, "other": 0.6}
    NICE_WEIGHT = 0.4

    def __init__(self, embedder=None, extractor=None, k1=1.5, b=0.75):
        self.embedder = embedder or Embedder(use_st=False)
        self.extractor = extractor or SkillExtractor()
        self.bm25 = BM25(k1, b)
        self.weights = dict(DEFAULT_WEIGHTS)
        self.z_stats, self.calibrator, self.role_model = None, None, None
        self.pool, self.skill_idf, self._cache = None, None, {}

    # ---------- persistence ----------
    def __getstate__(self):
        d = self.__dict__.copy()
        d["_cache"] = {}
        return d

    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path):
        return joblib.load(path)

    # ---------- resume side ----------
    def skill_strength(self, texts):
        """(n_docs, n_skills) strength in [0,1]: best section weight + small bonus when a skill appears in several sections."""
        parts = {k: [] for k in SECTION_ORDER}
        for t in texts:
            secs, _ = split_sections(t)
            for k in SECTION_ORDER:
                parts[k].append(secs.get(k, ""))
        mats = {k: self.extractor.matrix(parts[k]).toarray().astype(np.float32) for k in SECTION_ORDER}
        best = np.max([self.SECTION_WEIGHTS[k] * mats[k] for k in SECTION_ORDER], axis=0)
        count = sum(mats[k] for k in SECTION_ORDER)
        return np.where(count > 0, np.minimum(1.0, best + 0.1 * (count - 1)), 0.0).astype(np.float32)

    def _features(self, anon, proc, emb_cache=None):
        years = [estimate_years(t) for t in anon]
        return DocFeatures(
            emb=self.embedder.encode_docs(anon, cache_path=emb_cache),
            bm25=self.bm25.transform_docs(proc),
            strength=self.skill_strength(anon),
            years=np.array([np.nan if y is None else y for y in years], dtype=float),
            edu=np.array([edu_level_of(t) for t in anon]))

    def fit(self, anon_texts, proc_texts, emb_cache=None):
        """Build all indices for the resume pool (texts must already be anonymised)."""
        self.bm25.fit(proc_texts)
        self.embedder.fit(anon_texts)
        self.pool = self._features(anon_texts, proc_texts, emb_cache)
        present = (self.pool.strength > 0).sum(0)
        N = len(anon_texts)
        self.skill_idf = (np.log((N + 1) / (present + 1)) + 1).astype(np.float32)
        self._cache.clear()
        return self

    def featurize(self, raw_texts, anonymise=True):
        anon = [anonymise_text(t) if anonymise else str(t) for t in raw_texts]
        proc = [preprocess(t) for t in anon]
        return self._features(anon, proc), anon, proc

    # ---------- JD side ----------
    def parse_jd(self, jd_text):
        req = parse_jd_requirements(jd_text, self.extractor)
        w = np.zeros(len(self.extractor.skills), dtype=np.float32)
        for i in req["must_idx"]:
            w[i] = self.skill_idf[i]
        for i in req["nice_idx"]:
            w[i] = self.NICE_WEIGHT * self.skill_idf[i]
        qv, ceil = self.bm25.query(preprocess(jd_text))
        return {**req, "w": w, "qv": qv, "ceil": ceil, "q_emb": self.embedder.encode_docs([jd_text])[0],
                "must": [self.extractor.skills[i] for i in req["must_idx"]],
                "nice": [self.extractor.skills[i] for i in req["nice_idx"]]}

    def components(self, jd, f):
        """Absolute (pool-independent) component scores for every document in f."""
        n = len(f)
        sem = f.emb @ jd["q_emb"]
        lex = np.asarray(f.bm25 @ jd["qv"]).ravel() / jd["ceil"] if jd["ceil"] > 0 else np.zeros(n)
        wsum = float(jd["w"].sum())
        sk = (f.strength @ jd["w"]) / wsum if wsum > 0 else np.full(n, np.nan)
        exp_fit = (np.where(np.isnan(f.years), 0.5, np.clip(np.nan_to_num(f.years) / jd["min_years"], 0, 1))
                   if jd["min_years"] else np.full(n, np.nan))
        edu_fit = (np.where(f.edu == 0, 0.5, np.clip(f.edu / jd["edu_level"], 0, 1))
                   if jd["edu_level"] else np.full(n, np.nan))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = np.nanmean(np.vstack([exp_fit, edu_fit]), axis=0)
        return {"semantic": sem, "lexical": lex, "skills": sk, "fit": fit, "exp_fit": exp_fit, "edu_fit": edu_fit}

    def pool_for(self, jd_text):
        key = hashlib.md5(jd_text.encode("utf-8", "ignore")).hexdigest()
        if key not in self._cache:
            jd = self.parse_jd(jd_text)
            self._cache[key] = (jd, self.components(jd, self.pool))
            if len(self._cache) > 64:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]

    # ---------- scaling, hybrid score, calibration ----------
    def fit_scaling(self, comps_list):
        """Fixed affine scaling per component (mean/std over many JD x resume pairs): NOT per-query pool normalisation."""
        self.z_stats = {}
        for c in ALL_COMPONENTS:
            v = np.concatenate([x[c] for x in comps_list])
            v = v[~np.isnan(v)]
            self.z_stats[c] = (float(v.mean()), float(v.std()) or 1.0) if len(v) else (0.0, 1.0)

    def zscores(self, comp):
        return {c: np.nan_to_num((comp[c] - mu) / sd) for c, (mu, sd) in self.z_stats.items()}

    def hybrid(self, comp, weights=None):
        z, w = self.zscores(comp), weights or self.weights
        return sum(w[c] * z[c] for c in HYBRID_COMPONENTS)

    def probability(self, h):
        return self.calibrator.predict_proba(np.asarray(h).reshape(-1, 1))[:, 1] if self.calibrator is not None else None

    # ---------- ranking ----------
    def rank(self, jd_text, meta=None, top_n=10, weights=None, hard_filter=False, capacity_mult=3):
        jd, comp = self.pool_for(jd_text)
        h = self.hybrid(comp, weights)
        prob = self.probability(h)
        n = len(h)
        df = (meta.reset_index(drop=True).copy() if meta is not None else pd.DataFrame(index=range(n)))
        df["Relevance (%)"] = np.round(100 * (prob if prob is not None else 1 / (1 + np.exp(-h))), 1)
        df["Hybrid (z)"] = np.round(h, 3)
        df["Semantic (%)"] = np.round(100 * comp["semantic"], 1)
        df["Lexical (%)"] = np.round(100 * comp["lexical"], 1)
        df["Skills (%)"] = np.round(100 * np.nan_to_num(comp["skills"]), 1)
        mi = jd["must_idx"]
        hit = (self.pool.strength[:, mi] > 0) if mi else np.zeros((n, 0), dtype=bool)
        df["Must-have hit"] = [f"{int(x)}/{len(mi)}" for x in hit.sum(1)]
        exp_fail = (~np.isnan(self.pool.years)) & (self.pool.years < 0.75 * jd["min_years"]) if jd["min_years"] else np.zeros(n, bool)
        edu_fail = (self.pool.edu > 0) & (self.pool.edu < jd["edu_level"]) if jd["edu_level"] else np.zeros(n, bool)
        below = exp_fail | edu_fail
        df["Below stated minimum"] = np.where(below, "yes", "no")
        df["_idx"] = np.arange(n)
        df = df.iloc[_order(h)].reset_index(drop=True)
        df.insert(0, "Rank", df.index + 1)
        status = np.where(df["Rank"] <= top_n, "Review first",
                          np.where(df["Rank"] <= top_n * capacity_mult, "Review if capacity", "Lower priority"))
        if hard_filter:
            status = np.where(df["Below stated minimum"] == "yes", "Below stated minimum (human check)", status)
        df["Status"] = status
        sk = self.pool.strength
        names = self.extractor.skills
        df["Matched must-have"] = ""
        df["Missing must-have"] = ""
        for r in range(min(len(df), max(50, top_n * capacity_mult))):
            i = int(df.at[r, "_idx"])
            df.at[r, "Matched must-have"] = ", ".join(names[j] for j in mi if sk[i, j] > 0)
            df.at[r, "Missing must-have"] = ", ".join(names[j] for j in mi if sk[i, j] == 0)
        return df.drop(columns="_idx"), jd

    # ---------- analyse one new resume ----------
    def analyze(self, raw_text, jd_text, label="Resume"):
        f, anon, proc = self.featurize([raw_text])
        if len(proc[0].split()) < 20:
            return {"error": "Could not read enough text (it may be a scanned image). Try a text-based PDF, DOCX or paste the text."}
        jd, pool_comp = self.pool_for(jd_text)
        pool_h = self.hybrid(pool_comp)
        comp = self.components(jd, f)
        h = float(self.hybrid(comp)[0])
        prob = self.probability([h])
        st = f.strength[0]
        names = self.extractor.skills
        prof = extract_profile(raw_text, label)
        role = None
        if self.role_model is not None:
            p = self.role_model.predict_proba([proc[0]])[0]
            top = np.argsort(p)[::-1][:5]
            role = [(self.role_model.classes_[i], float(p[i])) for i in top]
        pct = 100 * float((pool_h < h).mean())
        return {"error": None, "profile": prof, "hybrid": h, "prob": None if prob is None else float(prob[0]),
                "percentile": pct, "rank": int((pool_h > h).sum()) + 1, "pool_n": len(pool_h) + 1,
                "comp": {k: (None if np.isnan(v[0]) else float(v[0])) for k, v in comp.items()},
                "must_hit": [names[i] for i in jd["must_idx"] if st[i] > 0],
                "must_miss": [names[i] for i in jd["must_idx"] if st[i] == 0],
                "nice_hit": [names[i] for i in jd["nice_idx"] if st[i] > 0],
                "nice_miss": [names[i] for i in jd["nice_idx"] if st[i] == 0],
                "skills": sorted(names[i] for i in np.where(st > 0)[0]),
                "years": None if np.isnan(f.years[0]) else float(f.years[0]), "edu_level": int(f.edu[0]),
                "jd_years": jd["min_years"], "jd_edu": jd["edu_level"], "role": role,
                "words": len(str(raw_text).split())}


def anonymise_text(t):
    return anonymise(t)
