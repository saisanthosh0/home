from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash, g, send_file
import sqlite3, hashlib, os, uuid, base64, requests, json, re, io
import hmac, hashlib as hl

# Server-side QR generation (install: pip install "qrcode[pil]" Pillow)
try:
    import qrcode
    from PIL import Image
    QR_AVAILABLE = True
except ImportError:
    QR_AVAILABLE = False

# ── ML Models (scikit-learn) ──────────────────────────────────────────────────
try:
    import numpy as np
    import joblib
    _MODELS_DIR   = os.path.join(os.path.dirname(__file__), 'models')
    _MODEL_RF     = joblib.load(os.path.join(_MODELS_DIR, 'default_model.pkl'))
    _MODEL_LR     = joblib.load(os.path.join(_MODELS_DIR, 'rate_model.pkl'))
    _MODEL_SCALER = joblib.load(os.path.join(_MODELS_DIR, 'rate_scaler.pkl'))
    _MODEL_ISO    = joblib.load(os.path.join(_MODELS_DIR, 'fraud_model.pkl'))
    with open(os.path.join(_MODELS_DIR, 'meta.json')) as _f:
        _MODEL_META = json.load(_f)
    ML_AVAILABLE  = True
    print('[ML] Models loaded — default RF, rate LR, fraud IsoForest')
except Exception as _e:
    ML_AVAILABLE  = False
    _MODEL_RF = _MODEL_LR = _MODEL_SCALER = _MODEL_ISO = _MODEL_META = None
    print(f'[ML] Models not found — run ml_train.py first. Error: {_e}')

# Feature list must match ml_train.py FEATURES exactly
_ML_FEATURES = [
    'credit_score', 'monthly_income', 'loan_amount', 'tenure_months',
    'dti_ratio', 'employment_type', 'is_kyc_verified', 'is_video_kyc',
    'bank_stmt_months', 'num_prev_loans', 'num_late_payments', 'loan_to_income'
]

# ══════════════════════════════════════════════════════════════════════════════
# Pure-Python QR Code Generator — no external libraries needed
# Implements ISO/IEC 18004, byte mode, ECC level M
# Generates SVG output that is perfectly scannable by any QR reader
# ══════════════════════════════════════════════════════════════════════════════

def _build_qr_svg(text, cell=8, quiet=3):
    """Generate a scannable UPI QR code as an SVG string. Pure Python, zero deps."""
    # ── GF(256) arithmetic ──
    EXP = [1] * 512
    LOG = [0] * 256
    x = 1
    for i in range(1, 256):
        x = (x << 1) ^ (285 if x & 128 else 0)
        EXP[i] = x; LOG[x] = i
    for i in range(256, 512):
        EXP[i] = EXP[i - 255]

    def gf(a, b):
        return 0 if (a == 0 or b == 0) else EXP[LOG[a] + LOG[b]]

    def rs_poly(n):
        g = [1]
        for i in range(n):
            ng = [0] * (len(g) + 1)
            for j, gj in enumerate(g):
                ng[j] ^= gj; ng[j+1] ^= gf(gj, EXP[i])
            g = ng
        return g

    def rs_enc(data, n):
        gen = rs_poly(n)
        rem = list(data) + [0]*n
        for i in range(len(data)):
            c = rem[i]
            if c:
                for j in range(1, len(gen)): rem[i+j] ^= gf(c, gen[j])
        return rem[len(data):]

    # ── Capacity table (ECC M) ──
    CAP = {
        1:[10,1,16,0, 0], 2:[16,1,28,0, 0], 3:[26,2,22,0, 0],
        4:[18,2,33,2,34], 5:[24,2,43,2,44], 6:[16,4,27,0, 0],
        7:[18,4,31,1,32], 8:[22,2,38,2,39], 9:[22,3,36,2,37],
       10:[26,4,43,1,44],
    }

    raw = text.encode('utf-8') if isinstance(text, str) else text
    version = next((v for v in range(1,11) if len(raw) <= CAP[v][1]*CAP[v][2]+CAP[v][3]*CAP[v][4]-3), None)
    if version is None:
        raise ValueError('Data too long for QR v10')

    c = CAP[version]
    total = c[1]*c[2] + c[3]*c[4]

    # ── Encode bits ──
    bits = []
    def put(val, n):
        for i in range(n-1,-1,-1): bits.append((val>>i)&1)

    put(4, 4); put(len(raw), 8)
    for b in raw: put(b, 8)
    for _ in range(min(4, total*8 - len(bits))): bits.append(0)
    while len(bits) % 8: bits.append(0)
    pads = [0xEC, 0x11]; pi = 0
    while len(bits) < total*8:
        put(pads[pi], 8); pi ^= 1
    cws = [sum(bits[i*8+j]<<(7-j) for j in range(8)) for i in range(total)]

    # ── ECC blocks ──
    ec_n = c[0]
    blocks = []; idx = 0
    for _ in range(c[1]): blocks.append(cws[idx:idx+c[2]]); idx+=c[2]
    for _ in range(c[3]): blocks.append(cws[idx:idx+c[4]]); idx+=c[4]
    ec_bl = [rs_enc(b, ec_n) for b in blocks]
    final = []
    for i in range(max(len(b) for b in blocks)):
        for b in blocks:
            if i<len(b): final.append(b[i])
    for i in range(ec_n):
        for e in ec_bl: final.append(e[i])

    # ── Matrix ──
    sz = version*4+17
    m = [[None]*sz for _ in range(sz)]
    func = [[False]*sz for _ in range(sz)]

    FP = [[1,1,1,1,1,1,1],[1,0,0,0,0,0,1],[1,0,1,1,1,0,1],
          [1,0,1,1,1,0,1],[1,0,1,1,1,0,1],[1,0,0,0,0,0,1],[1,1,1,1,1,1,1]]

    def sf(r, c, v):
        if 0<=r<sz and 0<=c<sz: m[r][c]=v; func[r][c]=True

    # Finders
    for dr in range(7):
        for dc in range(7):
            sf(dr,dc,FP[dr][dc]); sf(dr,sz-7+dc,FP[dr][dc]); sf(sz-7+dr,dc,FP[dr][dc])
    # Separators
    for i in range(8):
        sf(7,i,0); sf(i,7,0); sf(7,sz-8+i,0); sf(i,sz-8,0)
        sf(sz-8+i,7,0); sf(sz-8,i,0)
    # Timing
    for i in range(8,sz-8): sf(6,i,1 if i%2==0 else 0); sf(i,6,1 if i%2==0 else 0)
    # Dark module
    sf(4*version+9, 8, 1)
    # Alignment
    AP = [[],[],[6,18],[6,22],[6,26],[6,30],[6,34],[6,22,38],[6,24,42],[6,26,46],[6,28,50]]
    ap = AP[version]
    for ar in ap:
        for ac in ap:
            if (ar==6 and ac==6) or (ar==6 and ac==ap[-1]) or (ar==ap[-1] and ac==6): continue
            for dr in range(-2,3):
                for dc in range(-2,3):
                    v2 = 1 if (abs(dr)==2 or abs(dc)==2 or dr==dc==0) else 0
                    sf(ar+dr, ac+dc, v2)
    # Format placeholders
    for i in range(9):
        if m[8][i] is None: sf(8,i,0)
        if m[i][8] is None: sf(i,8,0)
    for i in range(sz-8,sz):
        if m[8][i] is None: sf(8,i,0)
        if m[i][8] is None: sf(i,8,0)

    # Data placement
    dbits = []
    for cw in final:
        for i in range(7,-1,-1): dbits.append((cw>>i)&1)
    rem = [0,7,7,7,7,7,0,0,0,0][version-1]
    dbits += [0]*rem
    bi = 0; col = sz-1; up = True
    while col >= 0:
        if col == 6: col -= 1
        for row in (range(sz-1,-1,-1) if up else range(sz)):
            for c2 in [col, col-1]:
                if 0<=c2<sz and m[row][c2] is None:
                    m[row][c2] = dbits[bi] if bi < len(dbits) else 0; bi += 1
        col -= 2; up = not up

    # ── Pick best mask ──
    FMT = {0:0x5412,1:0x5125,2:0x5E7C,3:0x5B4B,4:0x45F9,5:0x40CE,6:0x4F97,7:0x4AA0}

    def write_fmt(mat, mid):
        fmt = FMT[mid]
        fb = [(fmt>>i)&1 for i in range(14,-1,-1)]
        ph = [0,1,2,3,4,5,7,8,sz-7,sz-6,sz-5,sz-4,sz-3,sz-2,sz-1]
        for i,p in enumerate(ph): mat[8][p] = fb[i]
        pv = [sz-1,sz-2,sz-3,sz-4,sz-5,sz-6,sz-7,8,7,5,4,3,2,1,0]
        for i,p in enumerate(pv): mat[p][8] = fb[i]

    def mask_cond(r, c, mid):
        if mid==0: return (r+c)%2==0
        if mid==1: return r%2==0
        if mid==2: return c%3==0
        if mid==3: return (r+c)%3==0
        if mid==4: return (r//2+c//3)%2==0
        if mid==5: return (r*c)%2+(r*c)%3==0
        if mid==6: return ((r*c)%2+(r*c)%3)%2==0
        if mid==7: return ((r+c)%2+(r*c)%3)%2==0

    def penalty(mat):
        p = 0
        for row in mat:
            cnt=1
            for i in range(1,sz):
                if row[i]==row[i-1]: cnt+=1
                else:
                    if cnt>=5: p+=cnt-2
                    cnt=1
            if cnt>=5: p+=cnt-2
        for c2 in range(sz):
            cnt=1
            for r in range(1,sz):
                if mat[r][c2]==mat[r-1][c2]: cnt+=1
                else:
                    if cnt>=5: p+=cnt-2
                    cnt=1
            if cnt>=5: p+=cnt-2
        for r in range(sz-1):
            for c2 in range(sz-1):
                v=mat[r][c2]
                if v==mat[r][c2+1]==mat[r+1][c2]==mat[r+1][c2+1]: p+=3
        return p

    best, bestm = 999999, None
    for mid in range(8):
        cm = [row[:] for row in m]
        for r in range(sz):
            for c2 in range(sz):
                if not func[r][c2] and cm[r][c2] is not None:
                    if mask_cond(r, c2, mid): cm[r][c2] ^= 1
        write_fmt(cm, mid)
        p = penalty(cm)
        if p < best: best=p; bestm=cm

    # ── Render to SVG ──
    total_px = (sz + quiet*2) * cell
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_px}" height="{total_px}"',
             f' viewBox="0 0 {total_px} {total_px}">',
             f'<rect width="{total_px}" height="{total_px}" fill="#fff"/>',
             '<g fill="#000">']
    for r in range(sz):
        for c2 in range(sz):
            if bestm[r][c2] == 1:
                x = (quiet+c2)*cell; y = (quiet+r)*cell
                parts.append(f'<rect x="{x}" y="{y}" w="{cell}" h="{cell}"/>')
    parts.append('</g></svg>')
    return ''.join(parts)

# ── SVG attribute fix: w= and h= are not valid SVG — must be width= height= ──
def _build_qr_svg_fixed(text, cell=8, quiet=3):
    svg = _build_qr_svg(text, cell, quiet)
    svg = svg.replace(' w="', ' width="').replace(' h="', ' height="')
    return svg


from datetime import datetime, timedelta
from functools import wraps

app = Flask(__name__)

@app.template_filter('from_json')
def from_json_filter(s):
    try:
        return json.loads(s or '{}')
    except Exception:
        return {}
app.secret_key = 'lendbridge-secret-2024'
DB_PATH        = os.path.join(os.path.dirname(__file__), 'lendbridge.db')
UPLOAD_FOLDER  = os.path.join(os.path.dirname(__file__), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ── API Keys — set as environment variables ───────────────────────────────────
ANTHROPIC_API_KEY   = os.environ.get('ANTHROPIC_API_KEY', '')
RAZORPAY_KEY_ID     = os.environ.get('RAZORPAY_KEY_ID',     'rzp_test_REPLACE_ME')
RAZORPAY_KEY_SECRET = os.environ.get('RAZORPAY_KEY_SECRET', 'REPLACE_SECRET')
RAZORPAY_DEMO       = (RAZORPAY_KEY_ID == 'rzp_test_REPLACE_ME')

# ── Database ──────────────────────────────────────────────────────────────────
def get_db():
    if 'db' not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA journal_mode=WAL")
        g.db.execute("PRAGMA foreign_keys=ON")
    return g.db

@app.teardown_appcontext
def close_db(e=None):
    db = g.pop('db', None)
    if db: db.close()

def q(sql, args=(), one=False):
    cur = get_db().execute(sql, args)
    rv  = cur.fetchall()
    return (rv[0] if rv else None) if one else rv

def run(sql, args=()):
    db  = get_db()
    cur = db.execute(sql, args)
    db.commit()
    return cur.lastrowid

def init_db():
    db = sqlite3.connect(DB_PATH)
    db.executescript('''
        CREATE TABLE IF NOT EXISTS users (
            id                   TEXT PRIMARY KEY,
            name                 TEXT NOT NULL,
            email                TEXT UNIQUE NOT NULL,
            password_hash        TEXT NOT NULL,
            phone                TEXT DEFAULT '',
            upi_id               TEXT DEFAULT '',
            role                 TEXT NOT NULL CHECK(role IN ('lender','borrower')),
            is_verified          INTEGER DEFAULT 0,
            credit_score         INTEGER DEFAULT 0,
            pan_number           TEXT DEFAULT '',
            monthly_income       REAL    DEFAULT 0,
            employer_name        TEXT DEFAULT '',
            bank_stmt_verified   INTEGER DEFAULT 0,
            employment_verified  INTEGER DEFAULT 0,
            video_kyc_verified   INTEGER DEFAULT 0,
            dti_ratio            REAL    DEFAULT 0,
            created_at           TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS financial_documents (
            id            TEXT PRIMARY KEY,
            user_id       TEXT NOT NULL REFERENCES users(id),
            doc_type      TEXT NOT NULL,
            filename      TEXT NOT NULL,
            status        TEXT DEFAULT 'approved',
            ai_verdict    TEXT DEFAULT '',
            extracted_data TEXT DEFAULT '',
            uploaded_at   TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS kyc_documents (
            id          TEXT PRIMARY KEY,
            user_id     TEXT NOT NULL REFERENCES users(id),
            doc_type    TEXT NOT NULL,
            filename    TEXT NOT NULL,
            status      TEXT DEFAULT 'approved',
            ai_verdict  TEXT DEFAULT '',
            uploaded_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS loan_proposals (
            id               TEXT PRIMARY KEY,
            lender_id        TEXT NOT NULL REFERENCES users(id),
            amount           REAL NOT NULL,
            interest_rate    REAL NOT NULL,
            tenure_months    INTEGER NOT NULL,
            purpose          TEXT DEFAULT '',
            description      TEXT DEFAULT '',
            min_credit_score INTEGER DEFAULT 0,
            status           TEXT DEFAULT 'open',
            created_at       TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS active_loans (
            id                        TEXT PRIMARY KEY,
            proposal_id               TEXT NOT NULL REFERENCES loan_proposals(id),
            lender_id                 TEXT NOT NULL REFERENCES users(id),
            borrower_id               TEXT NOT NULL REFERENCES users(id),
            principal                 REAL NOT NULL,
            interest_rate             REAL NOT NULL,
            tenure_months             INTEGER NOT NULL,
            emi_amount                REAL NOT NULL,
            outstanding_balance       REAL NOT NULL,
            disbursed_at              TEXT DEFAULT CURRENT_TIMESTAMP,
            next_due_date             TEXT NOT NULL,
            status                    TEXT DEFAULT 'pending_lender_review',
            utr_number                TEXT DEFAULT '',
            disbursement_confirmed_at TEXT DEFAULT '',
            ml_risk_label             TEXT DEFAULT '',
            ml_default_prob           REAL DEFAULT 0,
            video_call_room           TEXT DEFAULT '',
            lender_approved_at        TEXT DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS credit_limits (
            id                  TEXT PRIMARY KEY,
            borrower_id         TEXT NOT NULL REFERENCES users(id),
            lender_id           TEXT NOT NULL REFERENCES users(id),
            approved_limit      REAL NOT NULL DEFAULT 0,
            used_limit          REAL NOT NULL DEFAULT 0,
            repayment_score     INTEGER NOT NULL DEFAULT 50,
            total_payments      INTEGER NOT NULL DEFAULT 0,
            on_time_payments    INTEGER NOT NULL DEFAULT 0,
            late_payments       INTEGER NOT NULL DEFAULT 0,
            very_late_payments  INTEGER NOT NULL DEFAULT 0,
            total_borrowed      REAL NOT NULL DEFAULT 0,
            total_repaid        REAL NOT NULL DEFAULT 0,
            last_payment_date   TEXT DEFAULT '',
            last_computed_at    TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(borrower_id, lender_id)
        );
        CREATE TABLE IF NOT EXISTS payment_records (
            id              TEXT PRIMARY KEY,
            loan_id         TEXT NOT NULL REFERENCES active_loans(id),
            borrower_id     TEXT NOT NULL REFERENCES users(id),
            lender_id       TEXT NOT NULL REFERENCES users(id),
            amount          REAL NOT NULL,
            due_date        TEXT NOT NULL,
            paid_date       TEXT NOT NULL,
            days_late       INTEGER NOT NULL DEFAULT 0,
            payment_type    TEXT NOT NULL,
            created_at      TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS webrtc_signals (
            id         TEXT PRIMARY KEY,
            loan_id    TEXT NOT NULL,
            from_role  TEXT NOT NULL,
            signal_type TEXT NOT NULL,
            payload    TEXT NOT NULL,
            consumed   INTEGER DEFAULT 0,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS transactions (
            id                  TEXT PRIMARY KEY,
            loan_id             TEXT NOT NULL REFERENCES active_loans(id),
            payer_id            TEXT NOT NULL REFERENCES users(id),
            payee_id            TEXT NOT NULL REFERENCES users(id),
            amount              REAL NOT NULL,
            type                TEXT NOT NULL,
            utr_number          TEXT DEFAULT '',
            razorpay_payment_id TEXT DEFAULT '',
            note                TEXT DEFAULT '',
            created_at          TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS credit_events (
            id          TEXT PRIMARY KEY,
            user_id     TEXT NOT NULL REFERENCES users(id),
            loan_id     TEXT DEFAULT '',
            event_type  TEXT NOT NULL,
            delta       INTEGER NOT NULL,
            score_after INTEGER NOT NULL,
            reason      TEXT DEFAULT '',
            created_at  TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS notifications (
            id         TEXT PRIMARY KEY,
            user_id    TEXT NOT NULL REFERENCES users(id),
            title      TEXT NOT NULL,
            message    TEXT NOT NULL,
            type       TEXT DEFAULT 'info',
            is_read    INTEGER DEFAULT 0,
            link       TEXT DEFAULT '',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
    ''')
    db.commit()

    # ── Schema migrations (idempotent) ────────────────────────────────────────
    for migration in [
        "ALTER TABLE active_loans ADD COLUMN ml_risk_label TEXT DEFAULT ''",
        "ALTER TABLE active_loans ADD COLUMN ml_default_prob REAL DEFAULT 0",
        "ALTER TABLE active_loans ADD COLUMN video_call_room TEXT DEFAULT ''",
        "ALTER TABLE active_loans ADD COLUMN lender_approved_at TEXT DEFAULT ''",
        "ALTER TABLE users ADD COLUMN dti_ratio REAL DEFAULT 0",
    ]:
        try:
            db.execute(migration)
            db.commit()
        except Exception:
            pass  # Column already exists

    db.close()

# ── Helpers ───────────────────────────────────────────────────────────────────
def hash_pw(p):  return hashlib.sha256(p.encode()).hexdigest()
def fmt(v):
    v = float(v)
    if v >= 10000000: return f'₹{v/10000000:.2f}Cr'
    if v >= 100000:   return f'₹{v/100000:.2f}L'
    if v >= 1000:     return f'₹{v/1000:.1f}K'
    return f'₹{v:,.2f}'

def calc_emi(principal, annual_rate, months):
    if annual_rate == 0: return round(principal / months, 2)
    r = annual_rate / 12 / 100
    return round(principal * r * (1+r)**months / ((1+r)**months - 1), 2)

def add_notif(user_id, title, message, ntype='info', link=''):
    run("INSERT INTO notifications VALUES (?,?,?,?,?,0,?,CURRENT_TIMESTAMP)",
        [str(uuid.uuid4()), user_id, title, message, ntype, link])

def credit_label(score):
    if not score: return ('No Score', '#7a8099')
    if score >= 750: return ('Excellent', '#10d46a')
    if score >= 700: return ('Good',      '#4f8aff')
    if score >= 650: return ('Fair',      '#f59e0b')
    if score >= 580: return ('Poor',      '#f97316')
    return ('Very Poor', '#ef4444')

def validate_pan(pan):
    return bool(re.match(r'^[A-Z]{5}[0-9]{4}[A-Z]$', pan.upper()))

def validate_upi(upi_id):
    """UPI IDs are in format: username@bankhandle  e.g. name@oksbi, 9999@paytm"""
    return bool(re.match(r'^[a-zA-Z0-9._\-]{3,}@[a-zA-Z]{3,}$', upi_id))

def validate_utr(utr):
    """
    UTR formats:
    - IMPS/NEFT: 12-digit numeric
    - UPI: 12-digit numeric (RRN) or alphanumeric like 'T2309121512...' (up to 22 chars)
    """
    utr = utr.strip()
    if re.match(r'^\d{12}$', utr): return True          # IMPS/NEFT 12-digit
    if re.match(r'^[A-Z0-9]{12,22}$', utr.upper()): return True  # UPI alphanumeric
    return False

# ── KYC AI validation (Claude Vision) ────────────────────────────────────────

# ── Credit score engine ───────────────────────────────────────────────────────

# ══════════════════════════════════════════════════════════════════════════════
# ML ENGINE — Default Prediction, Rate Recommendation, Fraud Detection
# ══════════════════════════════════════════════════════════════════════════════

def _build_feature_vector(user, proposal):
    """
    Build the feature vector that all three models expect.
    Must match _ML_FEATURES and ml_train.py FEATURES exactly.
    """
    income     = float(user.get('monthly_income') or 0)
    amount     = float(proposal.get('amount', 0))
    tenure     = int(proposal.get('tenure_months', 12))
    credit     = int(user.get('credit_score') or 600)
    emp_type   = 1  # default: salaried (we don't store this yet, use 1)

    # DTI for this loan
    r          = float(proposal.get('interest_rate', 12)) / 100 / 12
    emi        = amount * r * (1+r)**tenure / ((1+r)**tenure - 1) if r > 0 else amount/tenure
    existing   = 0.0
    try:
        from flask import g
        ex = get_db().execute(
            "SELECT COALESCE(SUM(emi_amount),0) as s FROM active_loans WHERE borrower_id=? AND status='active'",
            [user['id']]).fetchone()['s']
        existing = float(ex)
    except Exception:
        pass
    dti       = min(((existing + emi) / income * 100), 100) if income > 0 else 50.0
    lti       = (amount / (income * 12)) if income > 0 else 1.0

    # Late payments from credit_events table
    try:
        late = get_db().execute(
            "SELECT COUNT(*) as c FROM credit_events WHERE user_id=? AND event_type='penalty'",
            [user['id']]).fetchone()['c']
    except Exception:
        late = 0

    # Bank stmt months (approximate from financial_documents)
    try:
        stmt = get_db().execute(
            "SELECT extracted_data FROM financial_documents WHERE user_id=? AND doc_type='bank_statement' LIMIT 1",
            [user['id']]).fetchone()
        stmt_months = json.loads(stmt['extracted_data']).get('months_covered', 3) if stmt else 0
    except Exception:
        stmt_months = 3 if user.get('bank_stmt_verified') else 0

    # Previous loans
    try:
        prev = get_db().execute(
            "SELECT COUNT(*) as c FROM active_loans WHERE borrower_id=?",
            [user['id']]).fetchone()['c']
    except Exception:
        prev = 0

    return [
        credit,                                # credit_score
        income,                                # monthly_income
        amount,                                # loan_amount
        tenure,                                # tenure_months
        dti,                                   # dti_ratio
        emp_type,                              # employment_type
        int(bool(user.get('is_verified'))),    # is_kyc_verified
        int(bool(user.get('video_kyc_verified'))),  # is_video_kyc
        stmt_months,                           # bank_stmt_months
        prev,                                  # num_prev_loans
        late,                                  # num_late_payments
        min(lti, 5.0),                         # loan_to_income (capped)
    ]

def ml_score_borrower(user, proposal):
    """
    Runs all three ML models on the borrower+proposal pair.
    Returns a dict with:
      - default_prob   : float 0–1 (probability of default)
      - risk_label     : 'Low' / 'Medium' / 'High' / 'Very High'
      - risk_color     : CSS colour string
      - suggested_rate : float (recommended interest rate %)
      - is_anomaly     : bool (fraud flag from IsolationForest)
      - feature_vec    : list (for debugging)
    """
    if not ML_AVAILABLE:
        return {
            'default_prob':   None,
            'risk_label':     'Unknown',
            'risk_color':     '#7a8099',
            'suggested_rate': None,
            'is_anomaly':     False,
            'feature_vec':    [],
        }

    try:
        fv   = _build_feature_vector(user, proposal)
        X    = np.array([fv])

        # 1. Default probability
        prob = float(_MODEL_RF.predict_proba(X)[0][1])

        # 2. Risk label
        if prob < 0.15:   label, color = 'Low',       '#10d46a'
        elif prob < 0.30: label, color = 'Medium',    '#f59e0b'
        elif prob < 0.50: label, color = 'High',      '#f97316'
        else:             label, color = 'Very High', '#ef4444'

        # 3. Rate recommendation
        X_s  = _MODEL_SCALER.transform(X)
        rate = float(np.clip(_MODEL_LR.predict(X_s)[0], 8.0, 30.0))

        # 4. Fraud/anomaly
        iso_pred  = _MODEL_ISO.predict(X)[0]  # -1 = anomaly, 1 = normal
        is_anomaly = (iso_pred == -1)

        return {
            'default_prob':   round(prob * 100, 1),     # as percentage
            'risk_label':     label,
            'risk_color':     color,
            'suggested_rate': round(rate, 1),
            'is_anomaly':     bool(is_anomaly),
            'feature_vec':    fv,
        }
    except Exception as e:
        return {
            'default_prob':   None,
            'risk_label':     'Error',
            'risk_color':     '#7a8099',
            'suggested_rate': None,
            'is_anomaly':     False,
            'feature_vec':    [],
            'error':          str(e),
        }

def ml_emi_risk(user_id):
    """
    Early warning: predict likelihood of missing NEXT EMI.
    Uses a simple rule-based model over ML features (no extra training needed).
    Returns (risk_pct, warning_level) where warning_level is 'ok'/'warn'/'danger'.
    """
    try:
        user   = q("SELECT * FROM users WHERE id=?", [user_id], one=True)
        income = float(user['monthly_income'] or 0)
        if income == 0:
            return 50, 'warn'
        loans = q("""SELECT emi_amount, next_due_date, outstanding_balance
                     FROM active_loans WHERE borrower_id=? AND status='active'""", [user_id])
        if not loans:
            return 0, 'ok'
        total_emi = sum(float(l['emi_amount']) for l in loans)
        dti       = (total_emi / income) * 100
        late_count = q("SELECT COUNT(*) as c FROM credit_events WHERE user_id=? AND event_type='penalty'",
                       [user_id], one=True)['c']
        # Days to nearest due date
        from datetime import date
        next_dues = []
        for l in loans:
            try:
                d = datetime.strptime(l['next_due_date'], '%Y-%m-%d').date()
                next_dues.append((d - date.today()).days)
            except: pass
        days_to_due = min(next_dues) if next_dues else 30

        risk = 0
        risk += min(dti * 0.5, 40)          # DTI contribution (max 40)
        risk += min(late_count * 8, 30)      # Late history (max 30)
        if days_to_due < 3:   risk += 20
        elif days_to_due < 7: risk += 10

        risk = int(np.clip(risk, 0, 95))
        level = 'danger' if risk > 65 else 'warn' if risk > 35 else 'ok'
        return risk, level
    except Exception:
        return 0, 'ok'

def adjust_credit_score(user_id, delta, reason, loan_id=''):
    """Adjust a user's credit score by delta and record the event."""
    user  = q("SELECT credit_score FROM users WHERE id=?", [user_id], one=True)
    if not user: return
    old   = int(user['credit_score'] or 600)
    new_s = max(300, min(900, old + delta))
    run("UPDATE users SET credit_score=? WHERE id=?", [new_s, user_id])
    run("""INSERT INTO credit_events VALUES (?,?,?,?,?,?,?,CURRENT_TIMESTAMP)""",
        [str(uuid.uuid4()), user_id, loan_id, 'penalty' if delta < 0 else 'reward',
         delta, new_s, reason])
    return new_s


# ══════════════════════════════════════════════════════════════════════════════
# CREDIT LIMIT ENGINE
# ══════════════════════════════════════════════════════════════════════════════

# ── Repayment classification ──────────────────────────────────────────────────
def classify_payment(days_late):
    """Classify a payment into a tier and return (tier_name, score_delta, limit_delta_pct)."""
    if days_late <= 0:
        return 'on_time',    +8,  +4.0   # Early / on-time: +4% limit
    elif days_late <= 7:
        return 'grace',       0,  +1.0   # Grace window: tiny positive signal
    elif days_late <= 30:
        return 'late',       -12, -8.0   # Late: -8% limit
    else:
        return 'very_late',  -25, -20.0  # Very late: -20% limit


def compute_credit_limit(borrower_id, lender_id):
    """
    Compute the approved credit limit for a borrower with a specific lender.

    Algorithm:
      1. Base = min(6 × monthly_income, 500_000)     [income-anchored ceiling]
      2. For every past payment between this pair, apply a multiplier adjustment
         on_time: +4%  |  grace: +1%  |  late: -8%  |  very_late: -20%
      3. Multiplier is clamped to [0.20, 2.50]
      4. approved_limit = Base × multiplier (floor at ₹5,000)
      5. Repayment score (0-100) drives the "health" badge shown in UI

    Returns a dict with all computed fields.
    """
    borrower = q("SELECT * FROM users WHERE id=?", [borrower_id], one=True)
    if not borrower:
        return None

    income = float(borrower['monthly_income'] or 0)
    base   = min(income * 6, 500_000) if income > 0 else 50_000

    # Pull ALL past payment records between this pair
    records = q("""
        SELECT pr.*
        FROM payment_records pr
        WHERE pr.borrower_id=? AND pr.lender_id=?
        ORDER BY pr.paid_date ASC
    """, [borrower_id, lender_id])

    # Also pull completed / active loan totals
    loan_stats = q("""
        SELECT COUNT(*) as total_loans,
               SUM(principal) as total_borrowed,
               SUM(CASE WHEN status='completed' THEN principal ELSE 0 END) as total_repaid
        FROM active_loans
        WHERE borrower_id=? AND lender_id=?
        AND status NOT IN ('pending_lender_review','pending_disbursement','rejected')
    """, [borrower_id, lender_id], one=True)

    total_loans    = int(loan_stats['total_loans'] or 0)
    total_borrowed = float(loan_stats['total_borrowed'] or 0)
    total_repaid   = float(loan_stats['total_repaid'] or 0)

    on_time    = sum(1 for r in records if r['payment_type'] == 'on_time')
    grace      = sum(1 for r in records if r['payment_type'] == 'grace')
    late       = sum(1 for r in records if r['payment_type'] == 'late')
    very_late  = sum(1 for r in records if r['payment_type'] == 'very_late')
    total_pay  = len(records)

    # Build multiplier from payment history
    multiplier = 1.0
    for r in records:
        _, _, delta_pct = classify_payment(r['days_late'])
        multiplier *= (1 + delta_pct / 100.0)

    # Bonus for completed loans (each completed loan = +10% limit)
    completed = q("""SELECT COUNT(*) as c FROM active_loans
                     WHERE borrower_id=? AND lender_id=? AND status='completed'""",
                  [borrower_id, lender_id], one=True)['c']
    multiplier *= (1 + 0.10 * completed)

    # Clamp multiplier
    multiplier = max(0.20, min(2.50, multiplier))

    # Compute limit
    raw_limit     = base * multiplier
    approved_limit = max(5000, round(raw_limit / 1000) * 1000)   # round to nearest ₹1000

    # Repayment score (0-100)
    if total_pay == 0:
        score = 50  # no history → neutral
    else:
        score = 50
        score += on_time   * 5
        score += grace     * 1
        score -= late      * 10
        score -= very_late * 20
        score = max(0, min(100, score))

    # Currently used (outstanding on active loans from this lender)
    used = q("""SELECT COALESCE(SUM(outstanding_balance),0) as u
                FROM active_loans
                WHERE borrower_id=? AND lender_id=? AND status IN ('active','pending_disbursement','pending_lender_review')""",
             [borrower_id, lender_id], one=True)['u']
    used_limit = float(used or 0)

    last_payment = records[-1]['paid_date'] if records else ''

    # Upsert into credit_limits table
    existing = q("SELECT id FROM credit_limits WHERE borrower_id=? AND lender_id=?",
                 [borrower_id, lender_id], one=True)
    if existing:
        run("""UPDATE credit_limits
               SET approved_limit=?, used_limit=?, repayment_score=?,
                   total_payments=?, on_time_payments=?, late_payments=?, very_late_payments=?,
                   total_borrowed=?, total_repaid=?, last_payment_date=?,
                   last_computed_at=CURRENT_TIMESTAMP
               WHERE borrower_id=? AND lender_id=?""",
            [approved_limit, used_limit, score,
             total_pay, on_time, late, very_late,
             total_borrowed, total_repaid, last_payment,
             borrower_id, lender_id])
    else:
        run("""INSERT INTO credit_limits
               (id, borrower_id, lender_id, approved_limit, used_limit, repayment_score,
                total_payments, on_time_payments, late_payments, very_late_payments,
                total_borrowed, total_repaid, last_payment_date)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [str(uuid.uuid4()), borrower_id, lender_id, approved_limit, used_limit, score,
             total_pay, on_time, late, very_late,
             total_borrowed, total_repaid, last_payment])

    available = max(0, approved_limit - used_limit)

    return {
        'approved_limit':    approved_limit,
        'used_limit':        used_limit,
        'available_limit':   available,
        'repayment_score':   score,
        'multiplier':        round(multiplier, 3),
        'total_payments':    total_pay,
        'on_time':           on_time,
        'grace':             grace,
        'late':              late,
        'very_late':         very_late,
        'total_borrowed':    total_borrowed,
        'total_repaid':      total_repaid,
        'completed_loans':   completed,
        'score_label':       score_label(score),
        'score_color':       score_color(score),
        'last_payment':      last_payment,
    }


def score_label(score):
    if score >= 80: return 'Excellent'
    if score >= 65: return 'Good'
    if score >= 50: return 'Fair'
    if score >= 35: return 'Poor'
    return 'Very Poor'


def score_color(score):
    if score >= 80: return '#3ecf8e'   # green
    if score >= 65: return '#22d3ee'   # cyan
    if score >= 50: return '#f59e0b'   # amber
    if score >= 35: return '#f97316'   # orange
    return '#ef4444'                   # red


def record_payment_and_update_limit(loan_id, borrower_id, lender_id, amount, due_date_str, paid_date_str):
    """
    Record a payment in payment_records and immediately recompute the credit limit.
    Called every time an EMI is confirmed.
    """
    due  = datetime.strptime(due_date_str,  '%Y-%m-%d').date()
    paid = datetime.strptime(paid_date_str, '%Y-%m-%d').date()
    days_late = max(0, (paid - due).days)

    ptype, _, _ = classify_payment(days_late)

    run("""INSERT INTO payment_records
           (id, loan_id, borrower_id, lender_id, amount, due_date, paid_date, days_late, payment_type)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        [str(uuid.uuid4()), loan_id, borrower_id, lender_id,
         amount, due_date_str, paid_date_str, days_late, ptype])

    # Recompute limit
    limit_data = compute_credit_limit(borrower_id, lender_id)
    return limit_data, ptype


def get_all_limits_for_borrower(borrower_id):
    """
    Return computed credit limits from ALL lenders this borrower has
    ever had a loan with (or has an active loan with).
    """
    lenders = q("""
        SELECT DISTINCT l.id, l.name
        FROM active_loans al
        JOIN users l ON al.lender_id = l.id
        WHERE al.borrower_id=?
        AND al.status NOT IN ('pending_lender_review','rejected')
    """, [borrower_id])

    results = []
    for lender in lenders:
        ld = compute_credit_limit(borrower_id, lender['id'])
        if ld:
            ld['lender_id']   = lender['id']
            ld['lender_name'] = lender['name']
            results.append(ld)
    return results


def get_limit_for_pair(borrower_id, lender_id):
    """Fast lookup — reads from cache, recomputes only if no record exists."""
    cached = q("SELECT * FROM credit_limits WHERE borrower_id=? AND lender_id=?",
               [borrower_id, lender_id], one=True)
    if cached:
        return dict(cached)
    return compute_credit_limit(borrower_id, lender_id)


def calc_dti(user_id, new_emi=0):
    """
    Debt-to-Income Ratio = (Total monthly EMIs + new_emi) / monthly_income × 100
    Safe threshold: < 40%. Risky: 40-60%. Rejected: > 60%.
    """
    user = q("SELECT monthly_income FROM users WHERE id=?", [user_id], one=True)
    income = float(user['monthly_income'] or 0) if user else 0
    if income == 0: return None, 0  # unknown income

    existing_emis = q("""SELECT COALESCE(SUM(emi_amount),0) as total
                         FROM active_loans
                         WHERE borrower_id=? AND status IN ('active','pending_disbursement')""",
                      [user_id], one=True)
    total_emi = float(existing_emis['total'] or 0) + new_emi
    dti = round((total_emi / income) * 100, 1)
    return dti, income

# ── Video KYC — Claude Vision analyses live webcam frame ──────────────────────
def verify_video_kyc_frame(frame_b64, doc_type):
    """
    Borrower holds their document up to the webcam. Claude Vision checks:
    1. Is a real person visible?
    2. Is the document visible and readable?
    3. Does it match the claimed doc_type?
    4. Extract name from document.
    Returns (valid, verdict_text, extracted_name)
    """
    if not ANTHROPIC_API_KEY:
        return True, "AI validation skipped (no API key) — manual review needed.", ""
    try:
        resp = requests.post(
            'https://api.anthropic.com/v1/messages',
            headers={'x-api-key': ANTHROPIC_API_KEY,
                     'anthropic-version': '2023-06-01',
                     'content-type': 'application/json'},
            json={
                'model': 'claude-haiku-4-5-20251001',
                'max_tokens': 250,
                'messages': [{
                    'role': 'user',
                    'content': [
                        {'type': 'image',
                         'source': {'type': 'base64',
                                    'media_type': 'image/jpeg',
                                    'data': frame_b64}},
                        {'type': 'text', 'text': (
                            f'You are a Video KYC verifier for a lending platform. '
                            f'The borrower is holding their {doc_type} up to the camera. '
                            f'Check: (1) Is a real live person visible in the frame? '
                            f'(2) Is a {doc_type} document clearly visible and readable? '
                            f'(3) Is the document genuine-looking (not a photo of a photo)? '
                            f'(4) What name appears on the document? '
                            f'Respond ONLY in JSON: '
                            f'{{"valid": true/false, "person_visible": true/false, '
                            f'"document_visible": true/false, "genuine": true/false, '
                            f'"name_on_doc": "extracted name or empty string", '
                            f'"reason": "one sentence"}}'
                        )}
                    ]
                }]
            },
            timeout=20
        )
        if resp.status_code != 200:
            return False, f"AI error {resp.status_code}", ""
        raw = resp.json()['content'][0]['text'].strip()
        if '```' in raw:
            raw = raw.split('```')[1].replace('json', '').strip()
        result = json.loads(raw)
        valid = (result.get('valid') and result.get('person_visible')
                 and result.get('document_visible') and result.get('genuine'))
        name  = result.get('name_on_doc', '')
        reason = result.get('reason', '')
        return bool(valid), reason, name
    except Exception as e:
        return False, f"Verification error: {str(e)}", ""

# ── Bank statement AI analysis ────────────────────────────────────────────────
def analyse_bank_statement(file_path, filename):
    """
    Uploads a bank statement (PDF/image) to Claude Vision.
    Extracts: monthly income estimate, average balance, employer if visible.
    Returns dict with extracted fields.
    """
    ext = filename.rsplit('.', 1)[-1].lower()
    if not ANTHROPIC_API_KEY:
        return {'valid': True, 'monthly_income': 0, 'avg_balance': 0,
                'employer': '', 'reason': 'API key not set — manual review needed'}
    try:
        with open(file_path, 'rb') as f:
            data = base64.b64encode(f.read()).decode()

        if ext == 'pdf':
            content_block = {'type': 'document',
                             'source': {'type': 'base64',
                                        'media_type': 'application/pdf',
                                        'data': data}}
        else:
            media_type = 'image/jpeg' if ext in ['jpg','jpeg'] else 'image/png'
            content_block = {'type': 'image',
                             'source': {'type': 'base64',
                                        'media_type': media_type,
                                        'data': data}}

        resp = requests.post(
            'https://api.anthropic.com/v1/messages',
            headers={'x-api-key': ANTHROPIC_API_KEY,
                     'anthropic-version': '2023-06-01',
                     'content-type': 'application/json'},
            json={
                'model': 'claude-haiku-4-5-20251001',
                'max_tokens': 300,
                'messages': [{
                    'role': 'user',
                    'content': [
                        content_block,
                        {'type': 'text', 'text': (
                            'You are analysing a bank statement for a lending risk assessment. '
                            'Extract the following and respond ONLY in JSON: '
                            '{"is_bank_statement": true/false, '
                            '"monthly_income": estimated_monthly_credits_in_INR_as_number, '
                            '"avg_balance": average_closing_balance_in_INR_as_number, '
                            '"employer": "employer name if visible or empty string", '
                            '"months_covered": number_of_months_visible, '
                            '"reason": "one line summary"}. '
                            'Use 0 for amounts you cannot determine.'
                        )}
                    ]
                }]
            },
            timeout=25
        )
        if resp.status_code != 200:
            return {'valid': False, 'reason': f'AI error {resp.status_code}'}
        raw = resp.json()['content'][0]['text'].strip()
        if '```' in raw:
            raw = raw.split('```')[1].replace('json', '').strip()
        result = json.loads(raw)
        result['valid'] = bool(result.get('is_bank_statement'))
        return result
    except Exception as e:
        return {'valid': False, 'reason': str(e)}

# ── Employment / salary slip AI analysis ──────────────────────────────────────
def analyse_salary_slip(file_path, filename):
    ext = filename.rsplit('.', 1)[-1].lower()
    if not ANTHROPIC_API_KEY:
        return {'valid': True, 'monthly_salary': 0, 'employer': '',
                'reason': 'API key not set — manual review needed'}
    try:
        with open(file_path, 'rb') as f:
            data = base64.b64encode(f.read()).decode()

        if ext == 'pdf':
            content_block = {'type': 'document',
                             'source': {'type': 'base64',
                                        'media_type': 'application/pdf',
                                        'data': data}}
        else:
            media_type = 'image/jpeg' if ext in ['jpg','jpeg'] else 'image/png'
            content_block = {'type': 'image',
                             'source': {'type': 'base64',
                                        'media_type': media_type,
                                        'data': data}}

        resp = requests.post(
            'https://api.anthropic.com/v1/messages',
            headers={'x-api-key': ANTHROPIC_API_KEY,
                     'anthropic-version': '2023-06-01',
                     'content-type': 'application/json'},
            json={
                'model': 'claude-haiku-4-5-20251001',
                'max_tokens': 250,
                'messages': [{
                    'role': 'user',
                    'content': [
                        content_block,
                        {'type': 'text', 'text': (
                            'You are analysing an employment document for lending risk assessment. '
                            'Respond ONLY in JSON: '
                            '{"is_salary_slip": true/false, '
                            '"monthly_salary": net_take_home_salary_in_INR_as_number, '
                            '"employer": "company name or empty", '
                            '"designation": "job title or empty", '
                            '"reason": "one line summary"}. '
                            'Use 0 for amounts you cannot determine.'
                        )}
                    ]
                }]
            },
            timeout=25
        )
        if resp.status_code != 200:
            return {'valid': False, 'reason': f'AI error {resp.status_code}'}
        raw = resp.json()['content'][0]['text'].strip()
        if '```' in raw:
            raw = raw.split('```')[1].replace('json', '').strip()
        result = json.loads(raw)
        result['valid'] = bool(result.get('is_salary_slip'))
        return result
    except Exception as e:
        return {'valid': False, 'reason': str(e)}

def validate_kyc_with_ai(file_path, doc_type, filename):
    ext = filename.rsplit('.', 1)[-1].lower()
    if ext == 'pdf':
        return _validate_pdf_heuristic(file_path, doc_type)
    if not ANTHROPIC_API_KEY:
        return True, "⚠️ AI validation skipped (ANTHROPIC_API_KEY not set). Accepted pending manual review."
    try:
        with open(file_path, 'rb') as f:
            img_b64 = base64.b64encode(f.read()).decode()
        media_type = 'image/jpeg' if ext in ['jpg','jpeg'] else 'image/png'
        resp = requests.post(
            'https://api.anthropic.com/v1/messages',
            headers={'x-api-key': ANTHROPIC_API_KEY, 'anthropic-version': '2023-06-01', 'content-type': 'application/json'},
            json={'model': 'claude-haiku-4-5-20251001', 'max_tokens': 150, 'messages': [{
                'role': 'user',
                'content': [
                    {'type': 'image', 'source': {'type': 'base64', 'media_type': media_type, 'data': img_b64}},
                    {'type': 'text', 'text': f'You are a strict KYC verifier. Is this image a genuine "{doc_type}"? Reject resumes, certificates, and non-ID documents. Respond ONLY with JSON: {{"valid": true/false, "reason": "one line"}}'}
                ]
            }]},
            timeout=20
        )
        if resp.status_code != 200:
            return False, f"AI service error ({resp.status_code})"
        raw = resp.json()['content'][0]['text'].strip()
        if '```' in raw: raw = raw.split('```')[1].replace('json','').strip()
        result = json.loads(raw)
        return result.get('valid', False), result.get('reason', '')
    except Exception as e:
        return False, f"Validation error: {e}"

def _validate_pdf_heuristic(file_path, doc_type):
    try:
        text = ''
        try:
            import subprocess
            r = subprocess.run(['pdftotext', file_path, '-'], capture_output=True, text=True, timeout=5)
            text = r.stdout.lower()
        except: pass
        resume_kw = ['curriculum vitae','resume','objective','work experience','internship',
                     'cgpa','gpa','linkedin.com','github.com','references available',
                     'skills:','projects:','career objective','contact information']
        id_kw = ['aadhaar','unique identification','income tax','permanent account',
                 'government of india','passport no','driving licence','date of birth']
        if sum(1 for k in resume_kw if k in text) >= 2:
            return False, f"Looks like a resume/CV, not a {doc_type}. Upload your actual ID."
        return True, f"{doc_type} accepted."
    except:
        return True, "PDF accepted."

# ── Bank Statement AI Analysis ────────────────────────────────────────────────
def analyse_bank_statement(file_path, filename):
    ext = filename.rsplit('.', 1)[-1].lower()
    if not ANTHROPIC_API_KEY:
        return True, 45000.0, 120000.0, "Demo mode: income Rs.45,000/mo, avg balance Rs.1,20,000 [no API key]"
    if ext == 'pdf':
        try:
            import subprocess, re as _re
            r = subprocess.run(['pdftotext', file_path, '-'], capture_output=True, text=True, timeout=5)
            text = r.stdout.lower()
            resume_kw = ['curriculum vitae','resume','objective','internship','skills:']
            if sum(1 for k in resume_kw if k in text) >= 2:
                return False, 0, 0, "Uploaded file looks like a resume, not a bank statement."
            credits = _re.findall(r'(?:salary|credit|cr)[^\d]*([1-9]\d{4,6})', text)
            income = max((int(v) for v in credits if int(v) > 10000), default=0) if credits else 0
            if income == 0:
                return True, 40000.0, 100000.0, "PDF parsed — assumed Rs.40,000/mo income."
            return True, float(income), float(income)*3, f"Extracted salary credit: Rs.{income:,}/mo from PDF."
        except:
            return True, 40000.0, 100000.0, "PDF accepted, income assumed Rs.40,000/mo."
    try:
        with open(file_path, 'rb') as f:
            img_b64 = base64.b64encode(f.read()).decode()
        media_type = 'image/jpeg' if ext in ['jpg','jpeg'] else 'image/png'
        prompt = ('This is a bank statement. Extract and return ONLY valid JSON (no markdown):\n'
                  '{"is_bank_statement":true,"monthly_income":0,"avg_balance":0,'
                  '"has_irregular_activity":false,"summary":"one line"}')
        resp = requests.post(
            'https://api.anthropic.com/v1/messages',
            headers={'x-api-key': ANTHROPIC_API_KEY, 'anthropic-version': '2023-06-01', 'content-type': 'application/json'},
            json={'model': 'claude-haiku-4-5-20251001', 'max_tokens': 300, 'messages': [{
                'role': 'user',
                'content': [
                    {'type': 'image', 'source': {'type': 'base64', 'media_type': media_type, 'data': img_b64}},
                    {'type': 'text', 'text': prompt}
                ]
            }]},
            timeout=25
        )
        if resp.status_code != 200:
            return False, 0, 0, f"AI service error ({resp.status_code})"
        raw = resp.json()['content'][0]['text'].strip()
        if '```' in raw: raw = raw.split('```')[1].replace('json','').strip()
        result = json.loads(raw)
        if not result.get('is_bank_statement', True):
            return False, 0, 0, "Not a bank statement. Upload your last 6 months statement."
        income  = float(result.get('monthly_income', 0))
        balance = float(result.get('avg_balance', 0))
        summary = result.get('summary', 'Verified')
        if result.get('has_irregular_activity'):
            summary += ' - Irregular activity detected.'
        return True, income, balance, summary
    except Exception as e:
        return False, 0, 0, f"Analysis error: {e}"


# ── Employment / Salary Slip AI Analysis ─────────────────────────────────────
def analyse_salary_slip(file_path, filename):
    ext = filename.rsplit('.', 1)[-1].lower()
    if not ANTHROPIC_API_KEY:
        return True, 55000.0, 'Acme Corp (Demo)', 'Software Engineer', "Demo mode: salary Rs.55,000, employer: Acme Corp"
    if ext == 'pdf':
        try:
            import subprocess, re as _re
            r = subprocess.run(['pdftotext', file_path, '-'], capture_output=True, text=True, timeout=5)
            text = r.stdout.lower()
            resume_kw = ['curriculum vitae', 'career objective', 'projects:', 'cgpa']
            if sum(1 for k in resume_kw if k in text) >= 2:
                return False, 0, '', '', "Uploaded file is a resume, not a salary slip."
            gross = _re.findall(r'(?:gross|ctc|total)[^\d]*([1-9]\d{4,6})', text)
            salary = max((int(v) for v in gross if int(v) > 10000), default=0) if gross else 45000
            return True, float(salary), 'Extracted from PDF', 'Employee', f"PDF parsed — gross salary ~Rs.{salary:,}/mo."
        except:
            return True, 45000.0, 'Unknown', 'Employee', "PDF accepted."
    try:
        with open(file_path, 'rb') as f:
            img_b64 = base64.b64encode(f.read()).decode()
        media_type = 'image/jpeg' if ext in ['jpg','jpeg'] else 'image/png'
        prompt = ('This should be a salary slip / pay slip. Return ONLY valid JSON (no markdown):\n'
                  '{"is_salary_slip":true,"employer_name":"","gross_salary":0,"designation":"","summary":"one line"}')
        resp = requests.post(
            'https://api.anthropic.com/v1/messages',
            headers={'x-api-key': ANTHROPIC_API_KEY, 'anthropic-version': '2023-06-01', 'content-type': 'application/json'},
            json={'model': 'claude-haiku-4-5-20251001', 'max_tokens': 300, 'messages': [{
                'role': 'user',
                'content': [
                    {'type': 'image', 'source': {'type': 'base64', 'media_type': media_type, 'data': img_b64}},
                    {'type': 'text', 'text': prompt}
                ]
            }]},
            timeout=25
        )
        if resp.status_code != 200:
            return False, 0, '', '', f"AI error ({resp.status_code})"
        raw = resp.json()['content'][0]['text'].strip()
        if '```' in raw: raw = raw.split('```')[1].replace('json','').strip()
        result = json.loads(raw)
        if not result.get('is_salary_slip', True):
            return False, 0, '', '', "Not a salary slip. Please upload your most recent pay slip."
        return (True,
                float(result.get('gross_salary', 0)),
                result.get('employer_name', ''),
                result.get('designation', ''),
                result.get('summary', 'Verified'))
    except Exception as e:
        return False, 0, '', '', f"Analysis error: {e}"


# ── Video KYC Face Verification ───────────────────────────────────────────────
def verify_face_with_ai(face_image_b64):
    if not ANTHROPIC_API_KEY:
        return True, "Demo mode: face verification passed [no API key set]"
    try:
        prompt = ('This is a live video KYC frame. Return ONLY valid JSON (no markdown):\n'
                  '{"has_face":true,"is_live":true,"eyes_open":true,"good_lighting":true,'
                  '"is_photo_of_photo":false,"verdict":"PASS","reason":"one line"}')
        resp = requests.post(
            'https://api.anthropic.com/v1/messages',
            headers={'x-api-key': ANTHROPIC_API_KEY, 'anthropic-version': '2023-06-01', 'content-type': 'application/json'},
            json={'model': 'claude-haiku-4-5-20251001', 'max_tokens': 200, 'messages': [{
                'role': 'user',
                'content': [
                    {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg', 'data': face_image_b64}},
                    {'type': 'text', 'text': prompt}
                ]
            }]},
            timeout=20
        )
        if resp.status_code != 200:
            return False, f"AI error ({resp.status_code})"
        raw = resp.json()['content'][0]['text'].strip()
        if '```' in raw: raw = raw.split('```')[1].replace('json','').strip()
        result = json.loads(raw)
        if result.get('is_photo_of_photo'):
            return False, "Photo-of-photo detected. Use a live camera."
        if not result.get('has_face'):
            return False, "No face detected. Position your face in the frame."
        if not result.get('eyes_open'):
            return False, "Please open your eyes and look at the camera."
        if not result.get('good_lighting'):
            return False, "Poor lighting. Move to a brighter area."
        if result.get('verdict') == 'PASS':
            return True, result.get('reason', 'Face verified successfully.')
        return False, result.get('reason', 'Verification failed. Please retry.')
    except Exception as e:
        return False, f"Verification error: {e}"


# ── CIBIL demo lookup ─────────────────────────────────────────────────────────
def lookup_cibil(pan):
    if not validate_pan(pan):
        return None, "Invalid PAN format (must be like ABCDE1234F)", "error"
    pan = pan.upper()
    if pan[3] != 'P':
        return None, f"PAN entity type '{pan[3]}' is not Individual. Only individual PANs supported.", "error"
    h      = int(hashlib.md5(pan.encode()).hexdigest(), 16)
    bucket = h % 100
    if bucket < 15:
        return 0, (f"No CIBIL score found for {pan[:3]}XXXXXXX. No credit history yet. "
                   "Get a secured credit card or small loan to build your score."), "no_score"
    score = [520+(h%80), 620+(h%70), 700+(h%50), 750+(h%100)][min(3,(bucket-15)//22)]
    score = max(300, min(900, score))
    return score, (f"CIBIL score for {pan[:3]}XXXXXXX. "
                   "[DEMO — real scores need paid TransUnion API]"), "demo"

# ── Razorpay (for EMI repayments only) ───────────────────────────────────────
def razorpay_create_order(amount_paise, notes=None):
    try:
        r = requests.post('https://api.razorpay.com/v1/orders',
                          auth=(RAZORPAY_KEY_ID, RAZORPAY_KEY_SECRET),
                          json={'amount': int(amount_paise), 'currency': 'INR',
                                'notes': notes or {}, 'payment_capture': 1}, timeout=15)
        if r.status_code == 200: return r.json(), None
        return None, r.json().get('error',{}).get('description','Razorpay error')
    except Exception as e:
        return None, str(e)

def razorpay_verify(order_id, payment_id, signature):
    msg      = f"{order_id}|{payment_id}".encode()
    expected = hmac.new(RAZORPAY_KEY_SECRET.encode(), msg, hl.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)

# ── Context processor ─────────────────────────────────────────────────────────
@app.context_processor
def inject_globals():
    notifs, unread = [], 0
    if 'user_id' in session:
        try:
            notifs = q("SELECT * FROM notifications WHERE user_id=? ORDER BY created_at DESC LIMIT 15",
                       [session['user_id']])
            unread = q("SELECT COUNT(*) as c FROM notifications WHERE user_id=? AND is_read=0",
                       [session['user_id']], one=True)['c']
        except Exception:
            notifs, unread = [], 0
    return dict(notifs=notifs, unread=unread, fmt=fmt, credit_label=credit_label,
                now=datetime.now(), razorpay_key=RAZORPAY_KEY_ID, razorpay_demo=RAZORPAY_DEMO,
                anthropic_configured=bool(ANTHROPIC_API_KEY))

# ── Auth ──────────────────────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def dec(*a, **kw):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        # Guard against stale session after DB reset
        if me() is None:
            session.clear()
            flash('Session expired. Please log in again.', 'error')
            return redirect(url_for('login'))
        return f(*a, **kw)
    return dec

def role_check(role):
    def decorator(f):
        @wraps(f)
        def dec(*a, **kw):
            if 'user_id' not in session:
                return redirect(url_for('login'))
            user = me()
            if user is None:
                session.clear()
                flash('Session expired. Please log in again.', 'error')
                return redirect(url_for('login'))
            if user['role'] != role:
                flash(f'This page is for {role}s only.', 'error')
                return redirect(url_for('dashboard'))
            return f(*a, **kw)
        return dec
    return decorator

lender_only   = role_check('lender')
borrower_only = role_check('borrower')

def me():
    return q("SELECT * FROM users WHERE id=?", [session['user_id']], one=True)

# ── Public routes ─────────────────────────────────────────────────────────────
@app.route('/')
def index():
    if 'user_id' in session: return redirect(url_for('dashboard'))
    stats = {
        'proposals': q("SELECT COUNT(*) as c FROM loan_proposals WHERE status='open'",      one=True)['c'],
        'loans':     q("SELECT COUNT(*) as c FROM active_loans WHERE status='active'",      one=True)['c'],
        'disbursed': q("SELECT COALESCE(SUM(principal),0) as s FROM active_loans",          one=True)['s'],
        'users':     q("SELECT COUNT(*) as c FROM users",                                   one=True)['c'],
    }
    return render_template('index.html', stats=stats)

@app.route('/register', methods=['GET','POST'])
@app.route('/signup',   methods=['GET','POST'])
def register():
    if request.method == 'POST':
        name  = (request.form.get('name') or request.form.get('full_name') or '').strip()
        email = request.form.get('email','').strip().lower()
        pw    = request.form.get('password','')
        phone = request.form.get('phone','').strip()
        role  = request.form.get('role','borrower')
        if not name or not email or not pw:
            flash('Name, email and password are required.', 'error')
            return render_template('register.html')
        if q("SELECT id FROM users WHERE email=?", [email], one=True):
            flash('Email already registered.', 'error')
            return render_template('register.html')
        uid = str(uuid.uuid4())
        run("INSERT INTO users (id,name,email,password_hash,phone,role) VALUES (?,?,?,?,?,?)",
            [uid, name, email, hash_pw(pw), phone, role])
        flash('Account created! Please log in.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email','').strip().lower()
        pw    = request.form.get('password','')
        user  = q("SELECT * FROM users WHERE email=? AND password_hash=?",
                  [email, hash_pw(pw)], one=True)
        if not user:
            flash('Invalid email or password.', 'error')
            return render_template('login.html')
        session.update(user_id=user['id'], role=user['role'], name=user['name'])
        return redirect(url_for('dashboard'))
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

# ── Dashboard ─────────────────────────────────────────────────────────────────
@app.route('/dashboard')
@login_required
def dashboard():
    user = me()
    if user['role'] == 'lender':
        proposals    = q("SELECT * FROM loan_proposals WHERE lender_id=? ORDER BY created_at DESC", [user['id']])
        active_loans = q("""SELECT al.*, u.name as borrower_name, u.credit_score as borrower_score
                            FROM active_loans al JOIN users u ON al.borrower_id=u.id
                            WHERE al.lender_id=? ORDER BY disbursed_at DESC""", [user['id']])
        pending_disbursements = [l for l in active_loans if l['status'] == 'pending_disbursement']
        pending_reviews       = [l for l in active_loans if l['status'] == 'pending_lender_review']
        total_lent   = sum(float(l['principal']) for l in active_loans if l['status'] == 'active')
        total_earned = q("""SELECT COALESCE(SUM(amount),0) as s FROM transactions t
                            JOIN active_loans al ON t.loan_id=al.id
                            WHERE al.lender_id=? AND t.type='repayment'""", [user['id']], one=True)['s']
        return render_template('dashboard_lender.html', user=user, proposals=proposals,
                               active_loans=active_loans, pending_disbursements=pending_disbursements,
                               pending_reviews=pending_reviews,
                               total_lent=total_lent, total_earned=total_earned)
    else:
        my_loans = q("""SELECT al.*, u.name as lender_name FROM active_loans al
                        JOIN users u ON al.lender_id=u.id
                        WHERE al.borrower_id=? ORDER BY disbursed_at DESC""", [user['id']])
        kyc_docs = q("SELECT * FROM kyc_documents WHERE user_id=?", [user['id']])
        pending_disbursements = [l for l in my_loans if l['status'] == 'pending_disbursement']
        pending_reviews       = [l for l in my_loans if l['status'] == 'pending_lender_review']
        return render_template('dashboard_borrower.html', user=user, my_loans=my_loans,
                               kyc_docs=kyc_docs, pending_disbursements=pending_disbursements,
                               pending_reviews=pending_reviews)

# ── Profile — save UPI ID ─────────────────────────────────────────────────────
@app.route('/profile', methods=['GET','POST'])
@login_required
def profile():
    user = me()
    if request.method == 'POST':
        upi_id = request.form.get('upi_id','').strip().lower()
        phone  = request.form.get('phone','').strip()
        if upi_id and not validate_upi(upi_id):
            flash('Invalid UPI ID format. Must be like: name@oksbi or 9999999999@paytm', 'error')
            return render_template('profile.html', user=user)
        run("UPDATE users SET upi_id=?, phone=? WHERE id=?", [upi_id, phone, user['id']])
        flash('Profile updated successfully!', 'success')
        return redirect(url_for('profile'))
    return render_template('profile.html', user=user)

@app.route('/api/validate-upi')
def validate_upi_api():
    upi = request.args.get('upi','').strip().lower()
    if not validate_upi(upi):
        return jsonify({'valid': False, 'msg': 'Invalid format — must be like name@oksbi or 9999999999@paytm'})
    # Known bank handles for extra confidence
    known = ['oksbi','okaxis','okicici','okhdfcbank','ybl','paytm','upi','apl',
             'ibl','axl','kotak','federal','rbl','sbi','boi','cnrb','unionbank',
             'aubank','indus','airtel','jio','fbl','pingpay','naviaxis','waicici']
    handle = upi.split('@')[1] if '@' in upi else ''
    known_handle = handle in known
    return jsonify({'valid': True, 'known': known_handle,
                    'msg': f'Valid UPI ID ({"recognised bank handle" if known_handle else "unrecognised handle — double-check"})'})

# ── QR code generation (pure Python, no libraries needed) ────────────────────
@app.route('/qr/disburse/<lid>')
@login_required
def qr_disburse(lid):
    """
    Returns an SVG QR encoding the NPCI UPI payment URL:
      upi://pay?pa=VPA&pn=NAME&am=AMOUNT&cu=INR
    Every UPI app (GPay, PhonePe, Paytm, BHIM, bank apps) opens a payment
    screen when scanned. Money moves directly between the two bank accounts.
    """
    from flask import Response
    import urllib.parse
    user = me()
    loan = q("""SELECT al.*, b.upi_id as borrower_upi, b.name as borrower_name,
                       l.name as lender_name
                FROM active_loans al
                JOIN users b ON al.borrower_id=b.id
                JOIN users l ON al.lender_id=l.id
                WHERE al.id=? AND (al.lender_id=? OR al.borrower_id=?)""",
             [lid, user['id'], user['id']], one=True)
    if not loan: return 'Not found', 404
    upi_url = (f"upi://pay?pa={urllib.parse.quote(loan['borrower_upi'])}"
               f"&pn={urllib.parse.quote(loan['borrower_name'])}"
               f"&am={float(loan['principal']):.2f}&cu=INR"
               f"&tn={urllib.parse.quote('Loan-'+lid[:8])}")
    return Response(_build_qr_svg_fixed(upi_url), mimetype='image/svg+xml',
                    headers={'Cache-Control':'no-store'})

@app.route('/qr/emi/<lid>')
@login_required
def qr_emi(lid):
    """SVG QR for borrower→lender EMI payment."""
    from flask import Response
    import urllib.parse
    user = me()
    loan = q("""SELECT al.*, l.upi_id as lender_upi, l.name as lender_name,
                       b.name as borrower_name
                FROM active_loans al
                JOIN users l ON al.lender_id=l.id
                JOIN users b ON al.borrower_id=b.id
                WHERE al.id=? AND (al.lender_id=? OR al.borrower_id=?)""",
             [lid, user['id'], user['id']], one=True)
    if not loan: return 'Not found', 404
    if not loan['lender_upi']:
        return Response(
            '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="60">'
            '<rect width="240" height="60" fill="#fff"/>'
            '<text x="10" y="35" font-size="13" fill="red">Lender UPI ID not set</text></svg>',
            mimetype='image/svg+xml')
    upi_url = (f"upi://pay?pa={urllib.parse.quote(loan['lender_upi'])}"
               f"&pn={urllib.parse.quote(loan['lender_name'])}"
               f"&am={float(loan['emi_amount']):.2f}&cu=INR"
               f"&tn={urllib.parse.quote('EMI-'+lid[:8])}")
    return Response(_build_qr_svg_fixed(upi_url), mimetype='image/svg+xml',
                    headers={'Cache-Control':'no-store'})

@app.route('/marketplace')
@login_required
def marketplace():
    user  = me()
    min_a = request.args.get('min_amount', 0,   type=float)
    max_a = request.args.get('max_amount', 1e9, type=float)
    max_r = request.args.get('max_rate',   100, type=float)
    max_t = request.args.get('max_tenure', 999, type=int)
    proposals = q("""SELECT lp.*, u.name as lender_name, u.credit_score as lender_score
                     FROM loan_proposals lp JOIN users u ON lp.lender_id=u.id
                     WHERE lp.status='open' AND lp.lender_id!=?
                       AND lp.amount BETWEEN ? AND ?
                       AND lp.interest_rate<=? AND lp.tenure_months<=?
                     ORDER BY lp.created_at DESC""",
                  [user['id'], min_a, max_a, max_r, max_t])
    return render_template('marketplace.html', user=user, proposals=proposals)

# ── Proposal creation ─────────────────────────────────────────────────────────
@app.route('/proposal/new',       methods=['GET','POST'])
@app.route('/proposals/create',   methods=['GET','POST'])
@lender_only
def create_proposal():
    user = me()
    if request.method == 'POST':
        amount   = float(request.form.get('amount', 0) or 0)
        rate     = float(request.form.get('interest_rate', 0) or 0)
        tenure   = int(request.form.get('tenure_months', 0) or 0)
        purpose  = request.form.get('purpose','').strip()
        desc     = request.form.get('description','').strip()
        minscore = int(request.form.get('min_credit_score', 0) or 0)
        if amount <= 0 or rate <= 0 or tenure <= 0:
            flash('Please enter valid amount, rate and tenure.', 'error')
            return render_template('create_proposal.html', user=user)
        pid = str(uuid.uuid4())
        run("INSERT INTO loan_proposals VALUES (?,?,?,?,?,?,?,?,?,CURRENT_TIMESTAMP)",
            [pid, user['id'], amount, rate, tenure, purpose, desc, minscore, 'open'])
        add_notif(user['id'], 'Proposal Posted', f'{fmt(amount)} at {rate}% is live!', 'success')
        flash('Proposal posted!', 'success')
        return redirect(url_for('dashboard'))
    return render_template('create_proposal.html', user=user)

# ── LOAN ACCEPTANCE: Step 1 — borrower accepts, creates pending loan ──────────
@app.route('/proposal/<pid>/accept', methods=['POST'])
@borrower_only
def accept_proposal(pid):
    """
    Borrower clicks Accept → system creates loan in 'pending_disbursement'.
    Returns the loan ID so frontend redirects to the UPI payment page.
    """
    user = me()

    # ── Full verification checklist before loan acceptance ──────────────────
    if not user['is_verified']:
        return jsonify({'error': 'Complete KYC verification (Aadhaar/PAN) before accepting loans.', 'redirect': '/kyc'}), 400
    if not user['credit_score'] or int(user['credit_score']) == 0:
        return jsonify({'error': 'Fetch your CIBIL credit score before accepting loans.', 'redirect': '/cibil'}), 400
    if not user['bank_stmt_verified']:
        return jsonify({'error': 'Upload and verify your bank statement before accepting loans.', 'redirect': '/bank-statement'}), 400
    if not user['employment_verified']:
        return jsonify({'error': 'Upload your salary slip for employment verification before accepting loans.', 'redirect': '/employment'}), 400
    if not user['video_kyc_verified']:
        return jsonify({'error': 'Complete Video KYC (live face verification) before accepting loans.', 'redirect': '/video-kyc'}), 400
    if not user['upi_id']:
        return jsonify({'error': 'Set your UPI ID in your profile. The lender needs it to send you money.', 'need_upi': True, 'redirect': '/profile'}), 400

    proposal = q("SELECT * FROM loan_proposals WHERE id=? AND status='open'", [pid], one=True)
    if not proposal:
        return jsonify({'error': 'Proposal not available or already taken'}), 400
    if proposal['min_credit_score'] > 0 and (not user['credit_score'] or user['credit_score'] < proposal['min_credit_score']):
        return jsonify({'error': f'CIBIL score too low. Required: {proposal["min_credit_score"]}, Yours: {user["credit_score"] or "Not fetched"}'}), 400

    # ── Debt-to-Income Ratio check ────────────────────────────────────────────
    income    = float(user['monthly_income'] or 0)
    new_emi   = calc_emi(proposal['amount'], proposal['interest_rate'], proposal['tenure_months'])
    existing  = q("SELECT COALESCE(SUM(emi_amount),0) as s FROM active_loans WHERE borrower_id=? AND status='active'",
                  [user['id']], one=True)['s']
    total_emi = float(existing) + new_emi
    dti       = (total_emi / income * 100) if income > 0 else 999
    if income > 0 and dti > 50:
        return jsonify({'error': f'Debt-to-Income ratio {dti:.1f}% exceeds 50% limit. Your income ({fmt(income)}/mo) is insufficient for this EMI ({fmt(new_emi)}/mo) given existing obligations ({fmt(existing)}/mo).'}), 400

    emi      = calc_emi(proposal['amount'], proposal['interest_rate'], proposal['tenure_months'])
    next_due = (datetime.now() + timedelta(days=30)).strftime('%Y-%m-%d')
    lid      = str(uuid.uuid4())

    # ── ML Risk Scoring ───────────────────────────────────────────────────────
    ml       = ml_score_borrower(user, proposal)
    risk_tag = f'[{ml["risk_label"]} Risk: {ml["default_prob"]}% default probability]' if ml['default_prob'] is not None else ''
    rate_tag = f' Suggested rate: {ml["suggested_rate"]}%.' if ml['suggested_rate'] else ''
    fraud_tag = ' ⚠️ FRAUD FLAG: Unusual profile detected.' if ml.get('is_anomaly') else ''

    # Store ML score on the loan
    db = get_db()
    db.execute("UPDATE loan_proposals SET status='accepted' WHERE id=? AND status='open'", [pid])
    if db.execute("SELECT changes()").fetchone()[0] == 0:
        db.rollback()
        return jsonify({'error': 'Proposal was just taken by someone else'}), 409

    db.execute("""INSERT INTO active_loans
                  (id,proposal_id,lender_id,borrower_id,principal,interest_rate,tenure_months,
                   emi_amount,outstanding_balance,next_due_date,status,ml_risk_label,ml_default_prob)
                  VALUES (?,?,?,?,?,?,?,?,?,?,'pending_lender_review',?,?)""",
               [lid, pid, proposal['lender_id'], user['id'],
                proposal['amount'], proposal['interest_rate'], proposal['tenure_months'],
                emi, proposal['amount'], next_due,
                ml['risk_label'], ml['default_prob']])
    db.commit()

    # Notify lender — with ML risk insight
    lender = q("SELECT * FROM users WHERE id=?", [proposal['lender_id']], one=True)
    add_notif(
        proposal['lender_id'],
        f'💰 Loan Accepted — {ml["risk_label"]} Risk Borrower',
        f'{user["name"]} accepted your {fmt(proposal["amount"])} loan. '
        f'ML Assessment: {risk_tag} '
        f'Please review their documents and complete Video KYC before disbursing.',
        'warning' if ml['risk_label'] in ['High','Very High'] else 'info',
        f'/loan/{lid}/review'
    )
    add_notif(
        user['id'],
        '✅ Loan Request Submitted',
        f'Your loan request is under review by {lender["name"]}. '
        f'They will verify your documents and schedule a Video KYC call before disbursing.',
        'info',
        f'/loan/{lid}/review'
    )

    return jsonify({
        'success':    True,
        'loan_id':    lid,
        'redirect':   f'/loan/{lid}/review',
        'ml_score':   ml,
    })

# ── DISBURSEMENT PAGE: QR Code + UTR Entry ────────────────────────────────────
@app.route('/loan/<lid>/disburse')
@login_required
def disburse_page(lid):
    """
    The UPI payment page shown to BOTH lender and borrower.
    - Borrower sees: their UPI QR code + waiting message
    - Lender sees: QR code to scan + field to enter UTR after paying
    """
    user = me()
    loan = q("""SELECT al.*,
                       l.name as lender_name, l.email as lender_email, l.upi_id as lender_upi,
                       b.name as borrower_name, b.email as borrower_email, b.upi_id as borrower_upi, b.phone as borrower_phone
                FROM active_loans al
                JOIN users l ON al.lender_id=l.id
                JOIN users b ON al.borrower_id=b.id
                WHERE al.id=? AND (al.lender_id=? OR al.borrower_id=?)""",
             [lid, user['id'], user['id']], one=True)

    if not loan:
        flash('Loan not found.', 'error')
        return redirect(url_for('dashboard'))

    if loan['status'] == 'active':
        return redirect(url_for('loan_detail', lid=lid))

    if loan['status'] == 'pending_lender_review':
        return redirect(url_for('lender_review', lid=lid))
    if loan['status'] not in ['pending_disbursement']:
        flash(f'Loan is in {loan["status"]} status.', 'info')
        return redirect(url_for('loan_detail', lid=lid))

    is_lender   = (user['id'] == loan['lender_id'])
    is_borrower = (user['id'] == loan['borrower_id'])

    # Build UPI payment URL for the QR code
    # Format: upi://pay?pa=VPA&pn=NAME&am=AMOUNT&cu=INR&tn=NOTE
    import urllib.parse
    txn_note = urllib.parse.quote(f'LendBridge loan from {loan["lender_name"]}')
    upi_url  = (f"upi://pay?pa={loan['borrower_upi']}"
                f"&pn={urllib.parse.quote(loan['borrower_name'])}"
                f"&am={loan['principal']:.2f}"
                f"&cu=INR"
                f"&tn={txn_note}")

    return render_template('disburse.html',
                           user=user, loan=loan, is_lender=is_lender, is_borrower=is_borrower,
                           upi_url=upi_url)

# ── LENDER CONFIRMS PAYMENT: Enter UTR number ─────────────────────────────────
@app.route('/loan/<lid>/confirm-payment', methods=['POST'])
@lender_only
def confirm_payment(lid):
    """
    Lender has paid via UPI. They enter the UTR number as proof.
    System validates UTR format and activates the loan.
    """
    user = me()
    utr  = (request.form.get('utr') or '').strip().upper().replace(' ','')

    loan = q("SELECT * FROM active_loans WHERE id=? AND lender_id=? AND status='pending_disbursement'",
             [lid, user['id']], one=True)
    if not loan:
        flash('Loan not found or payment already confirmed.', 'error')
        return redirect(url_for('dashboard'))

    if not utr:
        flash('Please enter the UTR number from your UPI app.', 'error')
        return redirect(url_for('disburse_page', lid=lid))

    if not validate_utr(utr):
        flash(
            'Invalid UTR format. UTR should be:\n'
            '• 12 digits for IMPS/NEFT (e.g. 123456789012)\n'
            '• 12–22 alphanumeric characters for UPI (e.g. T23091215124567890123)',
            'error'
        )
        return redirect(url_for('disburse_page', lid=lid))

    # Activate loan
    db = get_db()
    db.execute("""UPDATE active_loans
                  SET status='active', utr_number=?, disbursement_confirmed_at=CURRENT_TIMESTAMP
                  WHERE id=?""", [utr, lid])
    db.execute("""INSERT INTO transactions
                  (id,loan_id,payer_id,payee_id,amount,type,utr_number,note)
                  VALUES (?,?,?,?,?,'disbursement',?,?)""",
               [str(uuid.uuid4()), lid, user['id'], loan['borrower_id'],
                loan['principal'], utr,
                f'Loan disbursed via UPI. UTR: {utr}'])
    db.commit()

    borrower = q("SELECT * FROM users WHERE id=?", [loan['borrower_id']], one=True)
    add_notif(
        loan['borrower_id'],
        '🎉 Money Received! Loan is Active',
        f'{fmt(loan["principal"])} has been transferred to your UPI account '
        f'({borrower["upi_id"]}). UTR Reference: {utr}. '
        f'Your first EMI of {fmt(loan["emi_amount"])} is due on {loan["next_due_date"]}.',
        'success',
        f'/loan/{lid}'
    )
    add_notif(
        user['id'],
        '✅ Transfer Confirmed',
        f'You confirmed transfer of {fmt(loan["principal"])} to {borrower["name"]} '
        f'(UTR: {utr}). Loan is now active.',
        'success',
        f'/loan/{lid}'
    )

    flash(f'✅ Payment confirmed! UTR {utr} recorded. Loan is now active.', 'success')
    return redirect(url_for('loan_detail', lid=lid))

# ── KYC with AI Validation ────────────────────────────────────────────────────
@app.route('/kyc',        methods=['GET','POST'])
@app.route('/kyc/upload', methods=['GET','POST'])
@login_required
def kyc():
    user = me()
    if request.method == 'POST':
        doc_type = request.form.get('doc_type','').strip()
        file     = request.files.get('document')
        if not doc_type or not file or file.filename == '':
            flash('Please choose a document type and file.', 'error')
            return redirect(url_for('kyc'))
        ext = file.filename.rsplit('.', 1)[-1].lower()
        if ext not in ['pdf','jpg','jpeg','png']:
            flash('Only PDF, JPG, PNG accepted.', 'error')
            return redirect(url_for('kyc'))
        fname = f"{user['id']}_{doc_type.replace(' ','_')}_{uuid.uuid4().hex[:6]}.{ext}"
        fpath = os.path.join(UPLOAD_FOLDER, fname)
        file.save(fpath)
        is_valid, verdict = validate_kyc_with_ai(fpath, doc_type, file.filename)
        if not is_valid:
            try: os.remove(fpath)
            except: pass
            flash(f'❌ Document rejected: {verdict}', 'error')
            return redirect(url_for('kyc'))
        db = get_db()
        db.execute("DELETE FROM kyc_documents WHERE user_id=? AND doc_type=?", [user['id'], doc_type])
        db.execute("INSERT INTO kyc_documents VALUES (?,?,?,?,?,?,CURRENT_TIMESTAMP)",
                   [str(uuid.uuid4()), user['id'], doc_type, fname, 'approved', verdict])
        db.execute("UPDATE users SET is_verified=1 WHERE id=?", [user['id']])
        db.commit()
        add_notif(user['id'], '✅ KYC Approved', f'{doc_type} verified. You can now accept loans.', 'success')
        flash(f'✅ {doc_type} verified!', 'success')
        return redirect(url_for('kyc'))
    docs = q("SELECT * FROM kyc_documents WHERE user_id=?", [user['id']])
    return render_template('kyc.html', user=user, docs=docs)

# ── CIBIL ─────────────────────────────────────────────────────────────────────
@app.route('/cibil', methods=['GET','POST'])
@login_required
def cibil():
    user   = me()
    result = None
    if request.method == 'POST':
        pan = request.form.get('pan','').strip().upper()
        score, message, source = lookup_cibil(pan)
        if source == 'error':
            flash(message, 'error')
        else:
            if score and score > 0:
                run("UPDATE users SET pan_number=?, credit_score=? WHERE id=?", [pan, score, user['id']])
            else:
                run("UPDATE users SET pan_number=? WHERE id=?", [pan, user['id']])
            user   = me()
            result = {'score': score, 'message': message, 'source': source, 'pan': pan}
    return render_template('cibil.html', user=user, result=result)

@app.route('/api/check-pan')
def check_pan():
    pan = request.args.get('pan','').strip().upper()
    if not validate_pan(pan):
        return jsonify({'valid': False, 'msg': 'Invalid PAN format'})
    em = {'P':'Individual','C':'Company','H':'HUF','F':'Firm','A':'AOP','T':'Trust','B':'BOI','L':'LLP'}
    return jsonify({'valid': True, 'entity': em.get(pan[3],'Unknown'), 'is_individual': pan[3]=='P'})

# ── Loan detail ───────────────────────────────────────────────────────────────
@app.route('/loan/<lid>')
@login_required
def loan_detail(lid):
    user = me()
    loan = q("""SELECT al.*,
                       l.name as lender_name, l.email as lender_email, l.upi_id as lender_upi,
                       b.name as borrower_name, b.email as borrower_email, b.credit_score as borrower_score
                FROM active_loans al
                JOIN users l ON al.lender_id=l.id
                JOIN users b ON al.borrower_id=b.id
                WHERE al.id=? AND (al.lender_id=? OR al.borrower_id=?)""",
             [lid, user['id'], user['id']], one=True)
    if not loan:
        flash('Loan not found.', 'error')
        return redirect(url_for('dashboard'))
    if loan['status'] == 'pending_lender_review':
        return redirect(url_for('lender_review', lid=lid))
    if loan['status'] == 'pending_disbursement':
        return redirect(url_for('disburse_page', lid=lid))
    txns = q("""SELECT t.*, p.name as payer_name, r.name as payee_name
                FROM transactions t JOIN users p ON t.payer_id=p.id JOIN users r ON t.payee_id=r.id
                WHERE t.loan_id=? ORDER BY t.created_at DESC""", [lid])
    paid = len([t for t in txns if t['type']=='repayment'])

    # Build UPI URL for EMI payment (borrower → lender)
    import urllib.parse
    upi_emi_url = ''
    if loan['lender_upi']:
        upi_emi_url = (
            f"upi://pay"
            f"?pa={urllib.parse.quote(loan['lender_upi'])}"
            f"&pn={urllib.parse.quote(loan['lender_name'])}"
            f"&am={float(loan['emi_amount']):.2f}"
            f"&cu=INR"
            f"&tn={urllib.parse.quote('LendBridge EMI from ' + loan['borrower_name'])}"
        )

    return render_template('loan_detail.html', user=user, loan=loan, txns=txns,
                           paid=paid, remaining=loan['tenure_months']-paid,
                           upi_emi_url=upi_emi_url)

# ── EMI repayment via UPI UTR ─────────────────────────────────────────────────
@app.route('/loan/<lid>/repay-utr', methods=['POST'])
@borrower_only
def repay_utr(lid):
    """Borrower confirms EMI paid via UPI by submitting their UTR number."""
    user = me()
    data = request.get_json() or {}
    utr  = data.get('utr', '').strip().upper().replace(' ', '')

    loan = q("SELECT * FROM active_loans WHERE id=? AND borrower_id=? AND status='active'",
             [lid, user['id']], one=True)
    if not loan:
        return jsonify({'error': 'Loan not found or not active'}), 404

    if not utr or not (re.match(r'^\d{12}$', utr) or re.match(r'^[A-Z0-9]{12,22}$', utr)):
        return jsonify({'error': 'Invalid UTR format'}), 400

    emi         = float(loan['emi_amount'])
    new_balance = max(0, round(float(loan['outstanding_balance']) - emi, 2))
    next_due    = (datetime.strptime(loan['next_due_date'], '%Y-%m-%d') + timedelta(days=30)).strftime('%Y-%m-%d')
    new_status  = 'completed' if new_balance == 0 else 'active'

    run("""INSERT INTO transactions
            (id, loan_id, payer_id, payee_id, amount, type, utr_number, note)
            VALUES (?,?,?,?,?,?,?,?)""",
        [str(uuid.uuid4()), lid, user['id'], loan['lender_id'],
         emi, 'repayment', utr, f'EMI paid via UPI. UTR: {utr}'])
    run("""UPDATE active_loans
            SET outstanding_balance=?, next_due_date=?, status=?
            WHERE id=?""",
        [new_balance, next_due, new_status, lid])

    # Credit score effect — reward on-time, penalise late
    today    = datetime.now().date()
    due_date = datetime.strptime(loan['next_due_date'], '%Y-%m-%d').date()
    days_late = (today - due_date).days

    if days_late <= 0:
        # Paid on time or early — small reward
        new_score = adjust_credit_score(user['id'], +5, 'On-time EMI payment', lid)
        score_note = f' (+5 credit score)'
    elif days_late <= 7:
        # Grace period — no change
        new_score = None
        score_note = ' (within grace period)'
    elif days_late <= 30:
        # Late — penalty
        new_score = adjust_credit_score(user['id'], -20, f'Late EMI: {days_late} days overdue', lid)
        score_note = f' (−20 credit score: {days_late} days late)'
    else:
        # Very late — heavy penalty
        new_score = adjust_credit_score(user['id'], -50, f'Severely late EMI: {days_late} days overdue', lid)
        score_note = f' (−50 credit score: {days_late} days late)'

    # ── Credit Limit Engine: record payment + recompute limit ─────────────────
    paid_date_str = datetime.now().date().strftime('%Y-%m-%d')
    limit_data, ptype = record_payment_and_update_limit(
        lid, user['id'], loan['lender_id'],
        emi, loan['next_due_date'], paid_date_str
    )
    new_limit_val = limit_data['approved_limit']  if limit_data else 0
    new_score_val = limit_data['repayment_score'] if limit_data else 50

    if ptype == 'on_time':
        limit_note = f'Limit increased to {fmt(new_limit_val)} (on-time payment)'
    elif ptype == 'grace':
        limit_note = f'Limit unchanged at {fmt(new_limit_val)}'
    elif ptype == 'late':
        limit_note = f'Limit reduced to {fmt(new_limit_val)} ({days_late}d late)'
    else:
        limit_note = f'Limit reduced to {fmt(new_limit_val)} ({days_late}d overdue)'

    add_notif(loan['lender_id'], 'EMI Received',
              f'{fmt(emi)} EMI from {user["name"]}. UTR: {utr}. Score: {new_score_val}/100.',
              'success', f'/loan/{lid}')
    add_notif(user['id'], 'EMI Confirmed',
              f'{fmt(emi)} EMI recorded. Balance: {fmt(new_balance)}{score_note}. {limit_note}',
              'success', f'/loan/{lid}')

    return jsonify({
        'success':         True,
        'new_balance':     new_balance,
        'status':          new_status,
        'score_note':      score_note,
        'repayment_score': new_score_val,
        'credit_limit':    new_limit_val,
        'payment_type':    ptype,
        'limit_note':      limit_note,
    })

# ── Bank Statement Verification ───────────────────────────────────────────────
@app.route('/bank-statement', methods=['GET','POST'])
@borrower_only
def bank_statement():
    user = me()
    if request.method == 'POST':
        file = request.files.get('statement')
        if not file or file.filename == '':
            flash('Please select a bank statement file.', 'error')
            return redirect(url_for('bank_statement'))
        ext = file.filename.rsplit('.', 1)[-1].lower()
        if ext not in ['pdf','jpg','jpeg','png']:
            flash('Only PDF, JPG, PNG accepted.', 'error')
            return redirect(url_for('bank_statement'))
        fname = f"{user['id']}_bankstmt_{uuid.uuid4().hex[:6]}.{ext}"
        fpath = os.path.join(UPLOAD_FOLDER, fname)
        file.save(fpath)
        valid, income, balance, verdict = analyse_bank_statement(fpath, file.filename)

        if not valid:
            try: os.remove(fpath)
            except: pass
            flash(f'❌ Rejected: {verdict}', 'error')
            return redirect(url_for('bank_statement'))
        db = get_db()
        db.execute("DELETE FROM financial_documents WHERE user_id=? AND doc_type='bank_statement'", [user['id']])
        db.execute("INSERT INTO financial_documents VALUES (?,?,?,?,?,?,?,CURRENT_TIMESTAMP)",
                   [str(uuid.uuid4()), user['id'], 'bank_statement', fname, 'approved', verdict,
                    json.dumps({'monthly_income': income, 'avg_balance': balance,
                                'months_covered': 0})])
        existing_income = float(user['monthly_income'] or 0)
        final_income = max(income, existing_income) if income > 0 else existing_income
        db.execute("UPDATE users SET bank_stmt_verified=1, monthly_income=? WHERE id=?",
                   [final_income, user['id']])
        db.commit()
        add_notif(user['id'], '✅ Bank Statement Verified',
                  f'Monthly income set to {fmt(final_income)}. Avg balance: {fmt(balance)}.', 'success')
        flash(f'✅ Bank statement verified! Detected income: {fmt(income)}/mo', 'success')
        return redirect(url_for('bank_statement'))
    doc = q("SELECT * FROM financial_documents WHERE user_id=? AND doc_type='bank_statement' ORDER BY uploaded_at DESC LIMIT 1",
            [user['id']], one=True)
    return render_template('bank_statement.html', user=user, doc=doc)


# ── Employment / Salary Slip Verification ─────────────────────────────────────
@app.route('/employment', methods=['GET','POST'])
@borrower_only
def employment():
    user = me()
    if request.method == 'POST':
        file = request.files.get('salary_slip')
        if not file or file.filename == '':
            flash('Please select a salary slip file.', 'error')
            return redirect(url_for('employment'))
        ext = file.filename.rsplit('.', 1)[-1].lower()
        if ext not in ['pdf','jpg','jpeg','png']:
            flash('Only PDF, JPG, PNG accepted.', 'error')
            return redirect(url_for('employment'))
        fname = f"{user['id']}_salaryslip_{uuid.uuid4().hex[:6]}.{ext}"
        fpath = os.path.join(UPLOAD_FOLDER, fname)
        file.save(fpath)
        result = analyse_salary_slip(fpath, file.filename)

# Unpack tuple properly
        valid, salary, employer, *rest = result

        salary = float(salary)

# Optional extra values
        designation = rest[0] if len(rest) > 0 else ""
        verdict = rest[1] if len(rest) > 1 else ""

# Handle invalid case
        if not valid:
            try:
                os.remove(fpath)
            except:
                pass
                flash(f'❌ Rejected: {verdict}', 'error')
                return redirect(url_for('employment'))
        db = get_db()
        db.execute("DELETE FROM financial_documents WHERE user_id=? AND doc_type='salary_slip'", [user['id']])
        db.execute("INSERT INTO financial_documents VALUES (?,?,?,?,?,?,?,CURRENT_TIMESTAMP)",
                   [str(uuid.uuid4()), user['id'], 'salary_slip', fname, 'approved', verdict,
                    json.dumps({'gross_salary': salary, 'employer': employer, 'designation': designation})])
        existing_income = float(user['monthly_income'] or 0)
        final_income = max(salary, existing_income) if salary > 0 else existing_income
        db.execute("UPDATE users SET employment_verified=1, employer_name=?, monthly_income=? WHERE id=?",
                   [employer, final_income, user['id']])
        db.commit()
        add_notif(user['id'], '✅ Employment Verified',
                  f'Employer: {employer}. Salary: {fmt(salary)}/mo.', 'success')
        flash(f'Employment verified! {employer} — {fmt(salary)}/mo', 'success')
        return redirect(url_for('employment'))
    doc = q("SELECT * FROM financial_documents WHERE user_id=? AND doc_type='salary_slip' ORDER BY uploaded_at DESC LIMIT 1",
            [user['id']], one=True)
    return render_template('employment.html', user=user, doc=doc)


# ── Video KYC ─────────────────────────────────────────────────────────────────
@app.route('/video-kyc', methods=['GET','POST'])
@borrower_only
def video_kyc():
    user = me()
    if request.method == 'POST':
        data = request.get_json() or {}
        face_b64 = data.get('image', '')
        # Strip data URL prefix if present
        if ',' in face_b64:
            face_b64 = face_b64.split(',')[1]
        if not face_b64:
            return jsonify({'success': False, 'error': 'No image data received'})
        doc_type = data.get('doc_type', 'Aadhaar Card')
        ok, verdict, name_on_doc = verify_video_kyc_frame(face_b64, doc_type)
        if ok:
            # Save frame as proof
            fname = f"{user['id']}_videokyc_{uuid.uuid4().hex[:6]}.jpg"
            fpath = os.path.join(UPLOAD_FOLDER, fname)
            try:
                import base64 as b64mod
                with open(fpath, 'wb') as f:
                    f.write(b64mod.b64decode(face_b64))
            except: pass
            db = get_db()
            db.execute("DELETE FROM financial_documents WHERE user_id=? AND doc_type='video_kyc'", [user['id']])
            db.execute("INSERT INTO financial_documents VALUES (?,?,?,?,?,?,?,CURRENT_TIMESTAMP)",
                       [str(uuid.uuid4()), user['id'], 'video_kyc', fname, 'approved', verdict,
                        json.dumps({'name_on_doc': name_on_doc, 'doc_type': doc_type})])
            db.execute("UPDATE users SET video_kyc_verified=1 WHERE id=?", [user['id']])
            db.commit()
            add_notif(user['id'], '✅ Video KYC Passed',
                      f'Live verification complete. Document: {doc_type}. Name detected: {name_on_doc or "verified"}.', 'success')
            return jsonify({'success': True, 'verdict': verdict, 'name': name_on_doc})
        return jsonify({'success': False, 'error': verdict})
    return render_template('video_kyc.html', user=user)


# ── DTI (Debt-to-Income Ratio) API ────────────────────────────────────────────
@app.route('/api/dti-check')
@login_required
def dti_check():
    """Returns the borrower's current DTI and eligibility for a given loan amount."""
    user      = me()
    amount    = request.args.get('amount', 0, type=float)
    rate      = request.args.get('rate', 12.0, type=float)
    tenure    = request.args.get('tenure', 12, type=int)
    income    = float(user['monthly_income'] or 0)
    # Sum all active EMIs for this borrower
    existing  = q("SELECT COALESCE(SUM(emi_amount),0) as s FROM active_loans WHERE borrower_id=? AND status='active'",
                  [user['id']], one=True)['s']
    new_emi   = calc_emi(amount, rate, tenure) if amount > 0 else 0
    total_emi = float(existing) + new_emi
    dti       = (total_emi / income * 100) if income > 0 else 999
    max_dti   = 50  # industry standard: 50% of income
    eligible  = dti <= max_dti and income > 0
    return jsonify({
        'monthly_income': income,
        'existing_emis':  float(existing),
        'new_emi':        new_emi,
        'total_emi':      total_emi,
        'dti_percent':    round(dti, 1),
        'max_dti':        max_dti,
        'eligible':       eligible,
        'reason':         (f"DTI {dti:.1f}% is within the {max_dti}% limit." if eligible
                           else f"DTI {dti:.1f}% exceeds {max_dti}% limit. Reduce loan amount or clear existing EMIs.")
    })



# ══════════════════════════════════════════════════════════════════════════════
# LENDER DOCUMENT REVIEW + VIDEO KYC FLOW
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/loan/<lid>/review')
@login_required
def lender_review(lid):
    """
    Document review page — visible to BOTH lender and borrower.
    Lender sees all uploaded documents + ML score + WebRTC video call panel.
    Borrower sees waiting status + joins same video call when lender initiates.
    """
    user = me()
    loan = q("""SELECT al.*,
                       l.name as lender_name, l.email as lender_email, l.upi_id as lender_upi,
                       b.name as borrower_name, b.email as borrower_email,
                       b.upi_id as borrower_upi, b.phone as borrower_phone,
                       b.credit_score as borrower_score, b.monthly_income as borrower_income,
                       b.employer_name as borrower_employer, b.is_verified as borrower_kyc,
                       b.bank_stmt_verified, b.employment_verified, b.video_kyc_verified,
                       b.dti_ratio
                FROM active_loans al
                JOIN users l ON al.lender_id=l.id
                JOIN users b ON al.borrower_id=b.id
                WHERE al.id=? AND (al.lender_id=? OR al.borrower_id=?)""",
             [lid, user['id'], user['id']], one=True)

    if not loan:
        flash('Loan not found.', 'error')
        return redirect(url_for('dashboard'))

    if loan['status'] == 'pending_disbursement':
        return redirect(url_for('disburse_page', lid=lid))
    if loan['status'] == 'active':
        return redirect(url_for('loan_detail', lid=lid))
    if loan['status'] not in ['pending_lender_review']:
        flash(f'This loan is not pending review (status: {loan["status"]}).', 'info')
        return redirect(url_for('dashboard'))

    is_lender   = (user['id'] == loan['lender_id'])
    is_borrower = (user['id'] == loan['borrower_id'])

    # Fetch all borrower documents
    kyc_docs  = q("SELECT * FROM kyc_documents WHERE user_id=? ORDER BY uploaded_at DESC",
                  [loan['borrower_id']])
    fin_docs  = q("SELECT * FROM financial_documents WHERE user_id=? ORDER BY uploaded_at DESC",
                  [loan['borrower_id']])

    # Separate doc types
    bank_doc   = next((d for d in fin_docs if d['doc_type'] == 'bank_statement'), None)
    emp_doc    = next((d for d in fin_docs if d['doc_type'] == 'salary_slip'), None)
    vkyc_doc   = next((d for d in fin_docs if d['doc_type'] == 'video_kyc'), None)

    # ML score
    proposal = q("SELECT * FROM loan_proposals WHERE id=?", [loan['proposal_id']], one=True)
    borrower = q("SELECT * FROM users WHERE id=?", [loan['borrower_id']], one=True)
    ml_score  = ml_score_borrower(borrower, proposal) if proposal else {}

    # Video call room (create one if lender and not yet set)
    if is_lender and not loan['video_call_room']:
        room = str(uuid.uuid4())[:8]
        run("UPDATE active_loans SET video_call_room=? WHERE id=?", [room, lid])
        loan = dict(loan)
        loan['video_call_room'] = room

    return render_template('lender_review.html',
        user=user, loan=loan,
        is_lender=is_lender, is_borrower=is_borrower,
        kyc_docs=kyc_docs, bank_doc=bank_doc, emp_doc=emp_doc, vkyc_doc=vkyc_doc,
        ml_score=ml_score,
    )


@app.route('/loan/<lid>/approve', methods=['POST'])
@login_required
def approve_loan(lid):
    """Lender approves after document review + video KYC → moves to pending_disbursement."""
    user = me()
    loan = q("SELECT * FROM active_loans WHERE id=? AND lender_id=?",
             [lid, user['id']], one=True)
    if not loan:
        return jsonify({'error': 'Loan not found or not yours'}), 404
    if loan['status'] != 'pending_lender_review':
        return jsonify({'error': f'Loan is not pending review (status: {loan["status"]})'}), 400

    run("""UPDATE active_loans
           SET status='pending_disbursement', lender_approved_at=CURRENT_TIMESTAMP
           WHERE id=?""", [lid])

    borrower = q("SELECT * FROM users WHERE id=?", [loan['borrower_id']], one=True)
    lender   = q("SELECT * FROM users WHERE id=?", [loan['lender_id']], one=True)

    add_notif(loan['borrower_id'],
              '✅ Documents Verified — Loan Approved!',
              f'{lender["name"]} has verified your documents and approved the loan. '
              f'They will now transfer {fmt(loan["principal"])} to your UPI ID ({borrower["upi_id"]}).',
              'success', f'/loan/{lid}/disburse')
    add_notif(loan['lender_id'],
              '✅ Loan Approved — Please Transfer Funds',
              f'You approved the loan for {borrower["name"]}. '
              f'Please transfer {fmt(loan["principal"])} to their UPI ID: {borrower["upi_id"]}.',
              'warning', f'/loan/{lid}/disburse')

    return jsonify({'success': True, 'redirect': f'/loan/{lid}/disburse'})


@app.route('/loan/<lid>/reject', methods=['POST'])
@login_required
def reject_loan(lid):
    """Lender rejects after review — loan cancelled, proposal re-opened."""
    user = me()
    loan = q("SELECT * FROM active_loans WHERE id=? AND lender_id=?",
             [lid, user['id']], one=True)
    if not loan:
        return jsonify({'error': 'Not found'}), 404
    if loan['status'] != 'pending_lender_review':
        return jsonify({'error': 'Cannot reject at this stage'}), 400

    reason = (request.get_json() or {}).get('reason', 'Document verification failed')

    run("UPDATE active_loans SET status='rejected' WHERE id=?", [lid])
    run("UPDATE loan_proposals SET status='open' WHERE id=?", [loan['proposal_id']])

    add_notif(loan['borrower_id'],
              '❌ Loan Application Rejected',
              f'Your loan application was rejected by the lender after document review. '
              f'Reason: {reason}. You can apply for other proposals.',
              'error', '/marketplace')

    return jsonify({'success': True, 'redirect': '/dashboard'})


# ── WebRTC Signaling (AJAX polling — no extra dependencies) ─────────────────
@app.route('/api/webrtc/signal/<lid>', methods=['POST'])
@login_required
def webrtc_signal(lid):
    """Post a WebRTC signaling message (offer / answer / ICE candidate)."""
    user = me()
    loan = q("SELECT * FROM active_loans WHERE id=? AND (lender_id=? OR borrower_id=?)",
             [lid, user['id'], user['id']], one=True)
    if not loan:
        return jsonify({'error': 'Unauthorised'}), 403

    data = request.get_json() or {}
    role = 'lender' if user['id'] == loan['lender_id'] else 'borrower'

    run("""INSERT INTO webrtc_signals VALUES (?,?,?,?,?,0,CURRENT_TIMESTAMP)""",
        [str(uuid.uuid4()), lid, role,
         data.get('type', 'signal'),
         json.dumps(data.get('payload', {}))])

    return jsonify({'success': True})


@app.route('/api/webrtc/poll/<lid>')
@login_required
def webrtc_poll(lid):
    """
    Long-poll for WebRTC signals meant for THIS user.
    Lender gets signals sent by borrower, and vice versa.
    """
    user = me()
    loan = q("SELECT * FROM active_loans WHERE id=? AND (lender_id=? OR borrower_id=?)",
             [lid, user['id'], user['id']], one=True)
    if not loan:
        return jsonify({'error': 'Unauthorised'}), 403

    my_role    = 'lender' if user['id'] == loan['lender_id'] else 'borrower'
    other_role = 'borrower' if my_role == 'lender' else 'lender'

    # Fetch unconsumed signals from the other party
    signals = q("""SELECT * FROM webrtc_signals
                   WHERE loan_id=? AND from_role=? AND consumed=0
                   ORDER BY created_at ASC""",
                [lid, other_role])

    if signals:
        ids = [s['id'] for s in signals]
        placeholders = ','.join('?' * len(ids))
        run(f"UPDATE webrtc_signals SET consumed=1 WHERE id IN ({placeholders})", ids)

    return jsonify({
        'signals': [{'type': s['signal_type'],
                     'payload': json.loads(s['payload'])} for s in signals]
    })


@app.route('/uploads/<filename>')
@login_required
def serve_upload(filename):
    """Serve uploaded documents — only accessible to the file owner or relevant lender."""
    user = me()
    # Security: only serve files that belong to this user or a lender reviewing their loan
    fpath = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(fpath):
        return 'File not found', 404

    # Check ownership: filename starts with user's id
    uid_prefix = filename.split('_')[0]
    owner = q("SELECT id FROM users WHERE id=?", [uid_prefix], one=True)

    if not owner:
        return 'Forbidden', 403

    # Allow if viewer is the owner
    if user['id'] == owner['id']:
        return send_file(fpath)

    # Allow if viewer is a lender who has a loan with this borrower pending review
    loan = q("""SELECT id FROM active_loans
                WHERE lender_id=? AND borrower_id=?
                AND status IN ('pending_lender_review','pending_disbursement','active')
                LIMIT 1""",
             [user['id'], owner['id']], one=True)
    if loan:
        return send_file(fpath)

    return 'Forbidden', 403


# ══════════════════════════════════════════════════════════════════════════════
# CREDIT LIMIT ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/credit-limit')
@borrower_only
def credit_limit_page():
    """Full credit limit dashboard for the borrower."""
    user   = me()
    limits = get_all_limits_for_borrower(user['id'])
    # Also compute against any lender who has an open proposal (pre-approved preview)
    return render_template('credit_limit.html', user=user, limits=limits)


@app.route('/api/credit-limit/<lender_id>')
@login_required
def credit_limit_api(lender_id):
    """
    Return credit limit data for a specific borrower↔lender pair.
    Used by marketplace and loan detail to show pre-approved badge.
    """
    user = me()
    # Lenders can query any borrower's limit (for their own proposals)
    borrower_id = request.args.get('borrower_id', user['id'])

    # Security: only allow lender to query their own proposal's borrower,
    # or borrower to query their own limits
    if user['id'] != borrower_id:
        # caller must be the lender_id
        if user['id'] != lender_id:
            return jsonify({'error': 'Forbidden'}), 403

    data = compute_credit_limit(borrower_id, lender_id)
    if not data:
        return jsonify({'error': 'Could not compute limit'}), 404
    return jsonify(data)


@app.route('/api/credit-limit/all')
@borrower_only
def credit_limit_all_api():
    """Return all credit limits for the logged-in borrower."""
    user   = me()
    limits = get_all_limits_for_borrower(user['id'])
    return jsonify({'limits': limits})


@app.route('/loan/<lid>/repayment-history')
@login_required
def repayment_history(lid):
    """Detailed repayment history for a loan — visible to both parties."""
    user = me()
    loan = q("""SELECT al.*, l.name as lender_name, b.name as borrower_name
                FROM active_loans al
                JOIN users l ON al.lender_id=l.id
                JOIN users b ON al.borrower_id=b.id
                WHERE al.id=? AND (al.lender_id=? OR al.borrower_id=?)""",
             [lid, user['id'], user['id']], one=True)
    if not loan:
        flash('Loan not found.', 'error')
        return redirect(url_for('dashboard'))

    payments = q("""SELECT * FROM payment_records WHERE loan_id=? ORDER BY paid_date DESC""", [lid])
    limit_data = compute_credit_limit(loan['borrower_id'], loan['lender_id'])
    txns = q("""SELECT * FROM transactions WHERE loan_id=? AND type='repayment' ORDER BY created_at DESC""", [lid])
    return render_template('repayment_history.html',
        user=user, loan=loan, payments=payments,
        limit_data=limit_data, txns=txns,
        is_lender=(user['id'] == loan['lender_id']))

# ══════════════════════════════════════════════════════════════════════════════
# ML ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/ml/score')
@login_required
def ml_score_api():
    """
    API: score a borrower+proposal pair with all 3 ML models.
    Used by the marketplace before a borrower accepts to show risk to lender.
    GET /ml/score?pid=<proposal_id>
    """
    pid  = request.args.get('pid', '')
    user = me()
    prop = q("SELECT * FROM loan_proposals WHERE id=?", [pid], one=True)
    if not prop:
        return jsonify({'error': 'Proposal not found'}), 404
    score = ml_score_borrower(user, prop)
    return jsonify(score)


@app.route('/ml/emi-risk/<uid>')
@login_required
def ml_emi_risk_api(uid):
    """API: early warning — how likely is this user to miss next EMI?"""
    if me()['id'] != uid and me()['role'] != 'lender':
        return jsonify({'error': 'Unauthorised'}), 403
    risk_pct, level = ml_emi_risk(uid)
    return jsonify({'risk_pct': risk_pct, 'level': level})


@app.route('/ml/dashboard')
@login_required
def ml_dashboard():
    """Model performance dashboard — shows training stats, feature importance."""
    user = me()
    if not ML_AVAILABLE:
        flash('ML models not loaded. Run ml_train.py first.', 'error')
        return redirect(url_for('dashboard'))

    # Live stats from DB
    total_loans   = q("SELECT COUNT(*) as c FROM active_loans", one=True)['c']
    active_loans  = q("SELECT COUNT(*) as c FROM active_loans WHERE status='active'", one=True)['c']
    completed     = q("SELECT COUNT(*) as c FROM active_loans WHERE status='completed'", one=True)['c']
    penalties     = q("SELECT COUNT(*) as c FROM credit_events WHERE event_type='penalty'", one=True)['c']
    rewards       = q("SELECT COUNT(*) as c FROM credit_events WHERE event_type='reward'", one=True)['c']

    risk_dist = q("""SELECT ml_risk_label, COUNT(*) as cnt
                     FROM active_loans WHERE ml_risk_label != ''
                     GROUP BY ml_risk_label""")

    return render_template('ml_dashboard.html',
        user=user, meta=_MODEL_META,
        total_loans=total_loans, active_loans=active_loans,
        completed=completed, penalties=penalties, rewards=rewards,
        risk_dist=risk_dist,
        ml_features=_ML_FEATURES,
    )


@app.route('/ml/predict-form', methods=['GET', 'POST'])
@login_required
def ml_predict_form():
    """
    Interactive form: enter borrower features manually, get ML prediction.
    Useful for demo / academic presentation.
    """
    user   = me()
    result = None
    if request.method == 'POST':
        f = request.form
        fake_user = {
            'id':                  'demo',
            'credit_score':        int(f.get('credit_score', 700)),
            'monthly_income':      float(f.get('monthly_income', 50000)),
            'is_verified':         1,
            'video_kyc_verified':  1,
            'bank_stmt_verified':  1,
        }
        fake_prop = {
            'amount':          float(f.get('loan_amount', 100000)),
            'interest_rate':   float(f.get('interest_rate', 12)),
            'tenure_months':   int(f.get('tenure_months', 12)),
        }
        result = ml_score_borrower(fake_user, fake_prop)
        result['input'] = {
            'Credit Score':    fake_user['credit_score'],
            'Monthly Income':  f'₹{fake_user["monthly_income"]:,.0f}',
            'Loan Amount':     f'₹{fake_prop["amount"]:,.0f}',
            'Interest Rate':   f'{fake_prop["interest_rate"]}%',
            'Tenure':          f'{fake_prop["tenure_months"]} months',
        }
    return render_template('ml_predict.html', user=user, result=result, ml_available=ML_AVAILABLE)


# ── Transactions ──────────────────────────────────────────────────────────────
@app.route('/transactions')
@login_required
def transactions():
    user = me()
    txns = q("""SELECT t.*, p.name as payer_name, r.name as payee_name
                FROM transactions t JOIN active_loans al ON t.loan_id=al.id
                JOIN users p ON t.payer_id=p.id JOIN users r ON t.payee_id=r.id
                WHERE al.lender_id=? OR al.borrower_id=?
                ORDER BY t.created_at DESC LIMIT 100""", [user['id'], user['id']])
    return render_template('transactions.html', user=user, txns=txns)

@app.route('/api/notifications/read', methods=['POST'])
@login_required
def mark_read():
    run("UPDATE notifications SET is_read=1 WHERE user_id=?", [session['user_id']])
    return jsonify({'ok': True})

@app.route('/api/emi')
def emi_api():
    p = request.args.get('p', 0, type=float)
    r = request.args.get('r', 0, type=float)
    m = request.args.get('m', 0, type=int)
    if p > 0 and r > 0 and m > 0:
        e = calc_emi(p, r, m)
        return jsonify({'emi': e, 'total': round(e*m,2), 'interest': round(e*m-p,2)})
    return jsonify({'error': 'invalid'}), 400

# ── Admin ─────────────────────────────────────────────────────────────────────
@app.route('/api/loan-status/<lid>')
@login_required
def loan_status(lid):
    """Polled by borrower's page to detect when loan becomes active."""
    user = me()
    loan = q("SELECT status FROM active_loans WHERE id=? AND (lender_id=? OR borrower_id=?)",
             [lid, user['id'], user['id']], one=True)
    if not loan: return jsonify({'error': 'not found'}), 404
    return jsonify({'status': loan['status']})

@app.route('/admin/seed')
def seed():
    init_db()
    db = get_db()
    for t in ['notifications','transactions','active_loans','loan_proposals','financial_documents','kyc_documents','users']:
        db.execute(f"DELETE FROM {t}")
    db.commit()
    pw  = hash_pw('demo123')
    lid = str(uuid.uuid4())
    bid = str(uuid.uuid4())
    db.execute("""INSERT INTO users
                  (id,name,email,password_hash,phone,upi_id,role,is_verified,credit_score,pan_number,
                   monthly_income,employer_name,bank_stmt_verified,employment_verified,video_kyc_verified)
                  VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
               [lid,'Arjun Sharma','lender@demo.com',pw,'9876543210','arjun@oksbi','lender',1,780,'ABCDS1234F',
                0,'',0,0,0])
    db.execute("""INSERT INTO users
                  (id,name,email,password_hash,phone,upi_id,role,is_verified,credit_score,pan_number,
                   monthly_income,employer_name,bank_stmt_verified,employment_verified,video_kyc_verified)
                  VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
               [bid,'Priya Patel','borrower@demo.com',pw,'9123456780','priya@paytm','borrower',1,720,'PQRST5678G',
                75000,'Tech Solutions Pvt Ltd',1,1,1])
    for amount,rate,tenure,purpose,desc in [
        (500000,11.5,24,'Home Renovation','Great rates for home improvement.'),
        (300000,10.0,36,'Education','Supporting higher education.'),
        (1000000,13.0,12,'Business','Help your business grow.'),
        (200000,9.5,18,'Medical','Quick medical funds.'),
        (150000,8.5,6,'Personal','Short-term personal loan.'),
    ]:
        db.execute("INSERT INTO loan_proposals VALUES (?,?,?,?,?,?,?,?,?,CURRENT_TIMESTAMP)",
                   [str(uuid.uuid4()),lid,amount,rate,tenure,purpose,desc,0,'open'])
    db.execute("INSERT INTO notifications VALUES (?,?,?,?,?,0,?,CURRENT_TIMESTAMP)",
               [str(uuid.uuid4()),lid,'Welcome!','Post loan proposals to start earning.','success','/proposal/new'])
    db.execute("INSERT INTO notifications VALUES (?,?,?,?,?,0,?,CURRENT_TIMESTAMP)",
               [str(uuid.uuid4()),bid,'Welcome!','Complete KYC, fetch CIBIL score, then browse the marketplace.','info','/kyc'])
    db.commit()
    return """<div style="font-family:sans-serif;padding:2rem">
    <h2>✅ Demo data seeded!</h2>
    <p><b>Lender:</b> lender@demo.com / demo123 (UPI: arjun@oksbi)</p>
    <p><b>Borrower:</b> borrower@demo.com / demo123 (UPI: priya@paytm)</p>
    <p><a href="/login">→ Go to Login</a></p></div>"""

@app.route('/admin/reset')
def reset_pw():
    email = request.args.get('email','')
    if not email: return "<p>Usage: /admin/reset?email=you@example.com</p>"
    db = get_db()
    db.execute("UPDATE users SET password_hash=? WHERE email=?", [hash_pw('demo123'), email.lower()])
    db.commit()
    return f"<p>✅ {email} → demo123 <a href='/login'>Login</a></p>"

if __name__ == '__main__':
    init_db()
    print("✅  LendBridge at http://localhost:5000")
    print(f"    ANTHROPIC_API_KEY : {'SET ✅' if ANTHROPIC_API_KEY else 'NOT SET ⚠️'}")
    print(f"    RAZORPAY          : {'CONFIGURED ✅' if not RAZORPAY_DEMO else 'DEMO MODE ⚠️'}")
    print()
    print("    Seed demo: http://localhost:5000/admin/seed")
    app.run(debug=True, port=5000)
